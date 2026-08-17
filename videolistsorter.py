#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Termux MP3 Playlist Renamer + ID3 Tagger (Batch/Hybrid Edition)
==============================================================

Designed for large collections (e.g. 200-1000+ MP3 files).

Pipeline:
1) Fetch YouTube playlist order/titles with yt-dlp.
2) Strong local fuzzy/exact matching in Python (no API cost).
3) Resolve remaining items with Gemini in small batches.
4) Run reconciliation passes for unresolved/ambiguous items.
5) Refuse --apply if matching is incomplete unless --allow-partial is supplied.
6) Rename files to 001 - Title.mp3, 002 - Title.mp3, ...
7) Write ID3v2.3 tags:
   - TIT2 (Title) = playlist title
   - TALB (Album) = same album for all files
   - TRCK (Track) = 1/N, 2/N, ...
   - TPOS (Disc) = removed by default, or unified via --disc-number
8) Save an undo manifest that restores filenames and the affected ID3 frames.

Termux dependencies:
    pkg install python-yt-dlp -y
    python -m pip install -U mutagen

Preview (recommended first):
    python videolistsorter.py \
      --playlist "https://youtube.com/playlist?list=..." \
      --directory .

Apply:
    python videolistsorter.py \
      --playlist "https://youtube.com/playlist?list=..." \
      --directory . \
      --apply

Use Gemini 3.6 Flash explicitly:
    python videolistsorter.py \
      --playlist "https://youtube.com/playlist?list=..." \
      --directory . \
      --model gemini-3.6-flash

Undo:
    python videolistsorter.py \
      --undo rename_manifest_YYYYMMDD_HHMMSS.json \
      --apply
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import getpass
import html
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import yt_dlp
except ImportError:
    yt_dlp = None

try:
    from mutagen.id3 import ID3, ID3NoHeaderError, TALB, TIT2, TPOS, TRCK
except ImportError:
    ID3 = None
    ID3NoHeaderError = Exception
    TALB = TIT2 = TPOS = TRCK = None


MP3_EXTENSION = ".mp3"
NUMBER_PREFIX_RE = re.compile(
    r"""^\s*
    (?:
        [\[\(\{]?\s*\d{1,5}\s*[\]\)\}]?
        \s*[-–—._:|]+\s*
        |
        (?:part|episode|ep|lesson|lecture|video|track|chapter)\s*\d{1,5}
        \s*[-–—._:|]*\s*
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)
YOUTUBE_ID_SUFFIX_RE = re.compile(r"\s*[\[\(][A-Za-z0-9_-]{11}[\]\)]\s*$")
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
FORBIDDEN_FILENAME_RE = re.compile(r'[\x00-\x1f/\\:*?"<>|]')
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class LocalAudio:
    file_id: int
    path: Path
    name: str
    stem: str
    tag_title: str = ""

    @property
    def display_label(self) -> str:
        if self.tag_title and normalize_text(self.tag_title) != normalize_text(self.stem):
            return f"{self.name} | ID3 Title: {self.tag_title}"
        return self.name


@dataclass(frozen=True)
class PlaylistItem:
    index: int
    title: str
    video_id: str


@dataclass
class Match:
    playlist_index: int
    file_id: int
    source: str
    ai_confidence: float
    local_score: float
    final_confidence: float


@dataclass
class PlanItem:
    source: Path
    target: Path
    playlist_index: int
    playlist_title: str
    album: str
    track_text: str
    disc_text: str | None
    confidence: float
    match_source: str


FRAME_CLASSES = {
    "TIT2": TIT2,
    "TALB": TALB,
    "TRCK": TRCK,
    "TPOS": TPOS,
}


def eprint(*args: Any, **kwargs: Any) -> None:
    print(*args, file=sys.stderr, **kwargs)


def require_dependencies() -> None:
    missing: list[str] = []
    if yt_dlp is None:
        missing.append("yt-dlp")
    if ID3 is None:
        missing.append("mutagen")
    if missing:
        eprint("Missing dependencies:", ", ".join(missing))
        eprint("Install them in Termux with:")
        eprint("pkg install python-yt-dlp -y")
        eprint("python -m pip install -U mutagen")
        raise SystemExit(2)


def normalize_text(value: str) -> str:
    value = html.unescape(value or "")
    value = unicodedata.normalize("NFKC", value)
    value = ARABIC_DIACRITICS_RE.sub("", value)
    value = value.replace("ـ", "")
    value = YOUTUBE_ID_SUFFIX_RE.sub("", value)

    # Strip a few old numeric prefixes, e.g. 001 - 002 - ...
    for _ in range(4):
        new_value = NUMBER_PREFIX_RE.sub("", value)
        if new_value == value:
            break
        value = new_value

    translations = str.maketrans({
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "ى": "ي", "ؤ": "و", "ئ": "ي",
    })
    value = value.translate(translations).casefold()
    value = re.sub(r"[^\w\u0600-\u06FF]+", " ", value)
    return WHITESPACE_RE.sub(" ", value).strip()


def text_similarity(a: str, b: str) -> float:
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    sequence = difflib.SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jaccard = len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0

    containment = 0.0
    shorter, longer = sorted((na, nb), key=len)
    if len(shorter) >= 5 and shorter in longer:
        containment = len(shorter) / max(1, len(longer))

    # Token coverage: useful for titles with prefixes/suffixes added.
    coverage = 0.0
    if ta and tb:
        coverage = len(ta & tb) / min(len(ta), len(tb))

    return max(sequence, jaccard, containment, coverage * 0.96)


def local_similarity(item: PlaylistItem, local: LocalAudio) -> float:
    score = text_similarity(item.title, local.stem)
    if local.tag_title:
        score = max(score, text_similarity(item.title, local.tag_title))
    return score


def sanitize_filename_component(title: str, max_chars: int = 170) -> str:
    title = html.unescape(title)
    title = unicodedata.normalize("NFKC", title)
    title = FORBIDDEN_FILENAME_RE.sub(" - ", title)
    title = WHITESPACE_RE.sub(" ", title).strip(" .")
    if not title:
        title = "Untitled"
    if len(title) > max_chars:
        title = title[:max_chars].rstrip(" .")
    return title


def read_tag_title(path: Path) -> str:
    if ID3 is None:
        return ""
    try:
        tags = ID3(path)
        frame = tags.get("TIT2")
        if frame is not None and getattr(frame, "text", None):
            return str(frame.text[0]).strip()
    except Exception:
        pass
    return ""


def scan_mp3_files(directory: Path) -> list[LocalAudio]:
    files = [
        p for p in directory.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.casefold() == MP3_EXTENSION
    ]
    files.sort(key=lambda p: p.name.casefold())
    return [
        LocalAudio(
            file_id=i + 1,
            path=p,
            name=p.name,
            stem=p.stem,
            tag_title=read_tag_title(p),
        )
        for i, p in enumerate(files)
    ]


def fetch_playlist(url: str) -> tuple[str, list[PlaylistItem]]:
    assert yt_dlp is not None
    options = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": "in_playlist",
        "ignoreerrors": True,
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to read the YouTube playlist: {exc}") from exc

    if not info:
        raise RuntimeError("No playlist data was returned.")

    playlist: list[PlaylistItem] = []
    for raw in info.get("entries") or []:
        if not raw:
            continue
        title = str(raw.get("title") or "").strip()
        if not title or title in {"[Private video]", "[Deleted video]"}:
            continue
        playlist.append(PlaylistItem(
            index=len(playlist) + 1,
            title=title,
            video_id=str(raw.get("id") or ""),
        ))

    if not playlist:
        raise RuntimeError("The playlist contains no readable items.")
    return str(info.get("title") or "YouTube Playlist"), playlist


def build_score_lookup(
    playlist: list[PlaylistItem],
    local_files: list[LocalAudio],
) -> dict[tuple[int, int], float]:
    lookup: dict[tuple[int, int], float] = {}
    for p in playlist:
        for f in local_files:
            lookup[(p.index, f.file_id)] = local_similarity(p, f)
    return lookup


def auto_match_strong(
    playlist: list[PlaylistItem],
    local_files: list[LocalAudio],
    score_lookup: dict[tuple[int, int], float],
    threshold: float,
    margin: float,
) -> list[Match]:
    """Conservative one-to-one local matching.

    Accepts exact normalized unique matches immediately. For fuzzy matches, requires:
    - score >= threshold
    - enough separation from the second-best candidate
    - mutual-best relationship between playlist item and local file
    """
    p_by_idx = {p.index: p for p in playlist}
    f_by_id = {f.file_id: f for f in local_files}
    remaining_p = set(p_by_idx)
    remaining_f = set(f_by_id)
    matches: list[Match] = []

    # Unique exact normalized matches first.
    normalized_files: dict[str, list[int]] = {}
    normalized_playlist_counts: dict[str, int] = {}
    for p in playlist:
        key = normalize_text(p.title)
        if key:
            normalized_playlist_counts[key] = normalized_playlist_counts.get(key, 0) + 1

    for f in local_files:
        labels = {normalize_text(f.stem)}
        if f.tag_title:
            labels.add(normalize_text(f.tag_title))
        for label in labels:
            if label:
                normalized_files.setdefault(label, []).append(f.file_id)

    for p in playlist:
        key = normalize_text(p.title)
        candidates = [fid for fid in normalized_files.get(key, []) if fid in remaining_f]
        if (
            key
            and normalized_playlist_counts.get(key, 0) == 1
            and len(candidates) == 1
            and p.index in remaining_p
        ):
            fid = candidates[0]
            matches.append(Match(
                playlist_index=p.index,
                file_id=fid,
                source="local-exact",
                ai_confidence=1.0,
                local_score=1.0,
                final_confidence=1.0,
            ))
            remaining_p.remove(p.index)
            remaining_f.remove(fid)

    # Iterate because removing very clear pairs can make later pairs unambiguous.
    changed = True
    while changed and remaining_p and remaining_f:
        changed = False
        proposals: list[tuple[float, float, int, int]] = []

        for pidx in remaining_p:
            scores = sorted(
                ((score_lookup[(pidx, fid)], fid) for fid in remaining_f),
                reverse=True,
            )
            if not scores:
                continue
            best_score, best_fid = scores[0]
            second_score = scores[1][0] if len(scores) > 1 else 0.0
            separation = best_score - second_score

            # Mutual best: this file must also prefer this playlist item.
            reverse_best = max(
                ((score_lookup[(other_pidx, best_fid)], other_pidx) for other_pidx in remaining_p),
                default=(0.0, -1),
            )
            mutual = reverse_best[1] == pidx

            if best_score >= threshold and separation >= margin and mutual:
                proposals.append((best_score, separation, pidx, best_fid))

        proposals.sort(reverse=True)
        used_p: set[int] = set()
        used_f: set[int] = set()
        for best_score, _sep, pidx, fid in proposals:
            if pidx in used_p or fid in used_f:
                continue
            if pidx not in remaining_p or fid not in remaining_f:
                continue
            matches.append(Match(
                playlist_index=pidx,
                file_id=fid,
                source="local-fuzzy",
                ai_confidence=best_score,
                local_score=best_score,
                final_confidence=round(best_score, 4),
            ))
            used_p.add(pidx)
            used_f.add(fid)
            changed = True

        remaining_p -= used_p
        remaining_f -= used_f

    matches.sort(key=lambda m: m.playlist_index)
    return matches


def chunks(values: list[int], size: int) -> Iterable[list[int]]:
    for i in range(0, len(values), size):
        yield values[i:i + size]


def gemini_generate_json(
    api_key: str,
    model: str,
    prompt: str,
    thinking_level: str,
    max_output_tokens: int = 16384,
    retries: int = 3,
) -> dict[str, Any]:
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + urllib.parse.quote(model, safe="-._")
        + ":generateContent"
    )
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "maxOutputTokens": max_output_tokens,
            "thinkingConfig": {"thinkingLevel": thinking_level},
        },
    }
    encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        request = urllib.request.Request(
            endpoint,
            data=encoded,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=240) as response:
                raw = response.read().decode("utf-8")

            envelope = json.loads(raw)
            candidates = envelope.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Gemini returned no valid candidate: {raw[:1000]}")

            candidate = candidates[0]
            finish_reason = str(candidate.get("finishReason") or "")
            if finish_reason == "MAX_TOKENS":
                raise RuntimeError(
                    "Gemini reached maxOutputTokens before completing the response. "
                    "Reduce --batch-size or increase maxOutputTokens in the script."
                )

            parts = ((candidate.get("content") or {}).get("parts") or [])
            text_parts = [str(p.get("text")) for p in parts if p.get("text") and not p.get("thought")]
            if not text_parts:
                # Some responses do not annotate thought parts; use all text as fallback.
                text_parts = [str(p.get("text")) for p in parts if p.get("text")]
            text = "\n".join(text_parts).strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
                text = re.sub(r"\s*```$", "", text)
            result = json.loads(text)
            if not isinstance(result, dict):
                raise RuntimeError("Unexpected JSON format returned by Gemini.")
            return result

        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"Gemini API HTTP {exc.code}: {error_body}")
            if exc.code not in {429, 500, 502, 503, 504} or attempt == retries:
                raise last_error from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = RuntimeError(f"Failed to connect to the Gemini API: {exc}")
            if attempt == retries:
                raise last_error from exc
        except json.JSONDecodeError as exc:
            last_error = RuntimeError(f"Gemini returned invalid JSON: {exc}")
            if attempt == retries:
                raise last_error from exc
        except RuntimeError:
            raise

        wait_seconds = 2 ** (attempt - 1)
        print(f"  Retrying Gemini in {wait_seconds}s ...")
        time.sleep(wait_seconds)

    raise last_error or RuntimeError("Unknown Gemini API failure.")


def shortlist_candidates(
    playlist_indices: list[int],
    available_file_ids: set[int],
    playlist_by_index: dict[int, PlaylistItem],
    files_by_id: dict[int, LocalAudio],
    score_lookup: dict[tuple[int, int], float],
    candidates_per_item: int,
) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for pidx in playlist_indices:
        p = playlist_by_index[pidx]
        scored = sorted(
            ((score_lookup[(pidx, fid)], fid) for fid in available_file_ids),
            reverse=True,
        )[:max(1, candidates_per_item)]
        payload.append({
            "playlist_index": pidx,
            "playlist_title": p.title,
            "candidates": [
                {
                    "file_id": fid,
                    "filename": files_by_id[fid].name,
                    "id3_title": files_by_id[fid].tag_title or None,
                    "local_similarity": round(score, 4),
                }
                for score, fid in scored
            ],
        })
    return payload


def parse_gemini_matches(
    data: dict[str, Any],
    allowed_playlist: set[int],
    allowed_files: set[int],
    score_lookup: dict[tuple[int, int], float],
    source: str,
) -> list[Match]:
    provisional: list[Match] = []
    for item in data.get("matches") or []:
        if not isinstance(item, dict):
            continue
        try:
            pidx = int(item["playlist_index"])
            fid = int(item["file_id"])
            ai = float(item.get("confidence", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if pidx not in allowed_playlist or fid not in allowed_files:
            continue
        ai = max(0.0, min(1.0, ai))
        local = score_lookup.get((pidx, fid), 0.0)
        # Gemini should dominate because local text similarity can be weak for semantically equivalent titles.
        final = round(0.88 * ai + 0.12 * local, 4)
        provisional.append(Match(
            playlist_index=pidx,
            file_id=fid,
            source=source,
            ai_confidence=ai,
            local_score=local,
            final_confidence=final,
        ))

    # Enforce one-to-one inside this response, keeping highest confidence first.
    provisional.sort(key=lambda m: (m.final_confidence, m.ai_confidence, m.local_score), reverse=True)
    used_p: set[int] = set()
    used_f: set[int] = set()
    clean: list[Match] = []
    for m in provisional:
        if m.playlist_index in used_p or m.file_id in used_f:
            continue
        used_p.add(m.playlist_index)
        used_f.add(m.file_id)
        clean.append(m)
    clean.sort(key=lambda m: m.playlist_index)
    return clean


def gemini_batch_prompt(payload: list[dict[str, Any]]) -> str:
    return f"""
You are a precise matching engine for local MP3 files and YouTube playlist items.

You are given a set of playlist items. Each item has a shortlist of possible local candidate files.
Choose the local file that actually represents the same lesson, chapter, or recording.

Strict rules:
1. Each playlist_index may be matched to at most one file_id.
2. Each file_id may be used at most once in this request.
3. Do not rely on the current local file order.
4. Numeric prefixes in filenames may be stale or incorrect from an older ordering; ignore them when judging identity.
5. Use the semantic meaning of the filename and the ID3 Title when available, not literal string equality alone.
6. local_similarity is only a supporting signal, not the final decision.
7. If no candidate is reasonably likely to be correct, do not guess; leave that playlist item unmatched.
8. confidence must reflect actual confidence from 0 to 1.
9. Return JSON only, with no Markdown or surrounding explanation.

Required format:
{{
  "matches": [
    {{"playlist_index": 1, "file_id": 10, "confidence": 0.97}}
  ]
}}

Data:
{json.dumps(payload, ensure_ascii=False)}
""".strip()


def gemini_reconciliation_prompt(
    playlist_indices: list[int],
    file_ids: list[int],
    playlist_by_index: dict[int, PlaylistItem],
    files_by_id: dict[int, LocalAudio],
    score_lookup: dict[tuple[int, int], float],
    candidates_per_item: int,
) -> str:
    items = []
    for pidx in playlist_indices:
        scored = sorted(
            ((score_lookup[(pidx, fid)], fid) for fid in file_ids),
            reverse=True,
        )[:max(candidates_per_item, min(len(file_ids), 20))]
        items.append({
            "playlist_index": pidx,
            "playlist_title": playlist_by_index[pidx].title,
            "candidates": [
                {
                    "file_id": fid,
                    "filename": files_by_id[fid].name,
                    "id3_title": files_by_id[fid].tag_title or None,
                    "local_similarity": round(score, 4),
                }
                for score, fid in scored
            ],
        })

    return f"""
This is the final reconciliation stage for matching the remaining MP3 files to the remaining playlist items.
The easy matches have already been resolved, so analyze these ambiguous cases carefully.

Rules:
- Enforce one-to-one matching: never reuse a file_id or playlist_index.
- Ignore stale numeric prefixes in filenames.
- Compare the full semantic meaning, including the ID3 Title when available.
- Do not assume playlist item 150 should match a file currently numbered 150.
- If the number of remaining items and files is equal, attempt a complete bijection only when it is logically supported.
- For uncertain cases, return lower confidence instead of inventing high confidence.
- Return JSON only.

Required format:
{{"matches":[{{"playlist_index":1,"file_id":2,"confidence":0.90}}]}}

Remaining data:
{json.dumps(items, ensure_ascii=False)}
""".strip()


def match_pipeline(
    api_key: str,
    model: str,
    playlist: list[PlaylistItem],
    local_files: list[LocalAudio],
    batch_size: int,
    candidates_per_item: int,
    auto_threshold: float,
    auto_margin: float,
    accept_confidence: float,
    reconcile_passes: int,
    thinking_level: str,
    reconcile_thinking_level: str,
) -> tuple[list[Match], list[int], list[int], dict[tuple[int, int], float]]:
    playlist_by_index = {p.index: p for p in playlist}
    files_by_id = {f.file_id: f for f in local_files}
    score_lookup = build_score_lookup(playlist, local_files)

    print("\n[1/3] High-confidence local matching without API ...")
    accepted = auto_match_strong(
        playlist, local_files, score_lookup,
        threshold=auto_threshold,
        margin=auto_margin,
    )
    used_p = {m.playlist_index for m in accepted}
    used_f = {m.file_id for m in accepted}
    print(f"  Resolved {len(accepted)} matches locally with high confidence.")

    remaining_p = sorted(set(playlist_by_index) - used_p)
    remaining_f = set(files_by_id) - used_f

    if remaining_p:
        print(f"\n[2/3] Gemini batch matching: {len(remaining_p)} playlist items remaining ...")
        batch_list = list(chunks(remaining_p, batch_size))
        for n, p_batch in enumerate(batch_list, start=1):
            if not remaining_f:
                break
            # Skip already accepted playlist indices (can happen as batches progress).
            p_batch = [pidx for pidx in p_batch if pidx not in used_p]
            if not p_batch:
                continue

            payload = shortlist_candidates(
                p_batch,
                remaining_f,
                playlist_by_index,
                files_by_id,
                score_lookup,
                candidates_per_item,
            )
            print(f"  Batch {n}/{len(batch_list)}: {len(p_batch)} playlist items ...", flush=True)
            data = gemini_generate_json(
                api_key=api_key,
                model=model,
                prompt=gemini_batch_prompt(payload),
                thinking_level=thinking_level,
                max_output_tokens=16384,
            )
            proposed = parse_gemini_matches(
                data,
                allowed_playlist=set(p_batch),
                allowed_files=set(remaining_f),
                score_lookup=score_lookup,
                source=f"gemini-batch-{n}",
            )

            newly_accepted = [m for m in proposed if m.final_confidence >= accept_confidence]
            newly_accepted.sort(key=lambda m: m.final_confidence, reverse=True)
            for m in newly_accepted:
                if m.playlist_index in used_p or m.file_id in used_f:
                    continue
                accepted.append(m)
                used_p.add(m.playlist_index)
                used_f.add(m.file_id)
                remaining_f.discard(m.file_id)
            print(f"    Accepted {len(newly_accepted)}; total matched: {len(accepted)}/{len(playlist)}")

    # Reconciliation passes over whatever remains.
    for pass_no in range(1, reconcile_passes + 1):
        remaining_p = sorted(set(playlist_by_index) - used_p)
        remaining_f = set(files_by_id) - used_f
        if not remaining_p or not remaining_f:
            break

        print(
            f"\n[3/3] Reconciliation pass {pass_no}/{reconcile_passes}: "
            f"{len(remaining_p)} playlist items and {len(remaining_f)} local files ..."
        )

        # For small residual sets, reconcile them globally in one request.
        # For larger residuals, use smaller batches but a wider shortlist.
        if len(remaining_p) <= 60:
            reconcile_batches = [remaining_p]
        else:
            reconcile_batches = list(chunks(remaining_p, max(10, min(batch_size, 20))))

        progress_this_pass = 0
        for rb_no, p_batch in enumerate(reconcile_batches, start=1):
            p_batch = [pidx for pidx in p_batch if pidx not in used_p]
            if not p_batch:
                continue
            current_remaining_f = sorted(set(files_by_id) - used_f)
            if not current_remaining_f:
                break

            prompt = gemini_reconciliation_prompt(
                p_batch,
                current_remaining_f,
                playlist_by_index,
                files_by_id,
                score_lookup,
                candidates_per_item=max(candidates_per_item, 18),
            )
            print(f"  Reconcile batch {rb_no}/{len(reconcile_batches)} ...", flush=True)
            data = gemini_generate_json(
                api_key=api_key,
                model=model,
                prompt=prompt,
                thinking_level=reconcile_thinking_level,
                max_output_tokens=24576,
            )
            proposed = parse_gemini_matches(
                data,
                allowed_playlist=set(p_batch),
                allowed_files=set(current_remaining_f),
                score_lookup=score_lookup,
                source=f"gemini-reconcile-{pass_no}-{rb_no}",
            )

            # Slightly lower acceptance during reconciliation, but still conservative.
            reconcile_accept = max(0.60, accept_confidence - 0.08 * pass_no)
            proposed.sort(key=lambda m: m.final_confidence, reverse=True)
            for m in proposed:
                if m.final_confidence < reconcile_accept:
                    continue
                if m.playlist_index in used_p or m.file_id in used_f:
                    continue
                accepted.append(m)
                used_p.add(m.playlist_index)
                used_f.add(m.file_id)
                progress_this_pass += 1

        print(f"  Added {progress_this_pass} matches in this pass.")
        if progress_this_pass == 0:
            break

    # Safe final forced step: if exactly one item and one file remain, pair them.
    remaining_p = sorted(set(playlist_by_index) - used_p)
    remaining_f = sorted(set(files_by_id) - used_f)
    if len(remaining_p) == 1 and len(remaining_f) == 1:
        pidx, fid = remaining_p[0], remaining_f[0]
        score = score_lookup[(pidx, fid)]
        accepted.append(Match(
            playlist_index=pidx,
            file_id=fid,
            source="forced-final-one-to-one",
            ai_confidence=0.60,
            local_score=score,
            final_confidence=round(max(0.60, score), 4),
        ))
        used_p.add(pidx)
        used_f.add(fid)

    accepted.sort(key=lambda m: m.playlist_index)
    unmatched_p = sorted(set(playlist_by_index) - used_p)
    unmatched_f = sorted(set(files_by_id) - used_f)
    return accepted, unmatched_p, unmatched_f, score_lookup


def create_plan(
    directory: Path,
    playlist: list[PlaylistItem],
    local_files: list[LocalAudio],
    matches: list[Match],
    album: str,
    disc_number: int | None,
) -> list[PlanItem]:
    playlist_by_index = {p.index: p for p in playlist}
    files_by_id = {f.file_id: f for f in local_files}
    total = len(playlist)
    width = max(3, len(str(total)))
    disc_text = f"{disc_number}/1" if disc_number is not None else None

    plan: list[PlanItem] = []
    for m in matches:
        p = playlist_by_index[m.playlist_index]
        f = files_by_id[m.file_id]
        target_name = f"{p.index:0{width}d} - {sanitize_filename_component(p.title)}.mp3"
        plan.append(PlanItem(
            source=f.path,
            target=directory / target_name,
            playlist_index=p.index,
            playlist_title=p.title,
            album=album,
            track_text=f"{p.index}/{total}",
            disc_text=disc_text,
            confidence=m.final_confidence,
            match_source=m.source,
        ))
    validate_plan(plan)
    return plan


def validate_plan(plan: list[PlanItem]) -> None:
    source_keys = {x.source.name.casefold() for x in plan}
    target_keys: set[str] = set()
    for item in plan:
        key = item.target.name.casefold()
        if key in target_keys:
            raise RuntimeError(f"Duplicate target filename: {item.target.name}")
        target_keys.add(key)
        if item.target.exists() and key not in source_keys:
            raise RuntimeError(
                "A file already exists at the target path and will not be overwritten:\n" + str(item.target)
            )


def load_id3(path: Path):
    assert ID3 is not None
    try:
        return ID3(path)
    except ID3NoHeaderError:
        return ID3()


def frame_text(tags: Any, frame_id: str) -> list[str]:
    frame = tags.get(frame_id)
    if frame is None or not hasattr(frame, "text"):
        return []
    return [str(x) for x in frame.text]


def snapshot_id3(path: Path) -> dict[str, list[str]]:
    tags = load_id3(path)
    return {
        "TIT2": frame_text(tags, "TIT2"),
        "TALB": frame_text(tags, "TALB"),
        "TRCK": frame_text(tags, "TRCK"),
        "TPOS": frame_text(tags, "TPOS"),
    }


def set_text_frame(tags: Any, frame_id: str, values: list[str]) -> None:
    tags.delall(frame_id)
    if not values:
        return
    frame_cls = FRAME_CLASSES[frame_id]
    if frame_cls is None:
        raise RuntimeError("Mutagen was not loaded correctly.")
    # UTF-16 is highly compatible with ID3v2.3 and safely supports Arabic.
    tags.add(frame_cls(encoding=1, text=values))


def write_ordering_tags(path: Path, item: PlanItem) -> None:
    tags = load_id3(path)
    set_text_frame(tags, "TIT2", [item.playlist_title])
    set_text_frame(tags, "TALB", [item.album])
    set_text_frame(tags, "TRCK", [item.track_text])
    set_text_frame(tags, "TPOS", [] if item.disc_text is None else [item.disc_text])
    tags.save(path, v2_version=3)


def restore_ordering_tags(path: Path, snapshot: dict[str, list[str]]) -> None:
    tags = load_id3(path)
    for frame_id in ("TIT2", "TALB", "TRCK", "TPOS"):
        set_text_frame(tags, frame_id, [str(x) for x in (snapshot.get(frame_id) or [])])
    tags.save(path, v2_version=3)


def execute_two_phase_rename(pairs: list[tuple[Path, Path]]) -> None:
    pairs = [(src, dst) for src, dst in pairs if src != dst]
    if not pairs:
        return

    records: list[dict[str, Path]] = []
    try:
        for source, target in pairs:
            if not source.exists():
                raise FileNotFoundError(f"Source file does not exist: {source}")
            temp = source.with_name(f".playlist_tmp_{uuid.uuid4().hex}{source.suffix}")
            source.rename(temp)
            records.append({"source": source, "target": target, "temp": temp})
        for r in records:
            r["temp"].rename(r["target"])
    except Exception:
        rollback: list[tuple[Path, Path]] = []
        for r in records:
            current = r["target"] if r["target"].exists() else (r["temp"] if r["temp"].exists() else None)
            if current is not None:
                tmp = current.with_name(f".playlist_rollback_{uuid.uuid4().hex}{current.suffix}")
                try:
                    current.rename(tmp)
                    rollback.append((tmp, r["source"]))
                except Exception as exc:
                    eprint("Failed to prepare file for rollback:", exc)
        for tmp, original in rollback:
            try:
                tmp.rename(original)
            except Exception as exc:
                eprint("Failed to restore file:", exc)
        raise


def print_summary(
    plan: list[PlanItem],
    unmatched_playlist: list[int],
    unmatched_files: list[int],
    playlist: list[PlaylistItem],
    local_files: list[LocalAudio],
) -> None:
    p_by_idx = {p.index: p for p in playlist}
    f_by_id = {f.file_id: f for f in local_files}

    print("\n================ MATCH SUMMARY ================")
    print(f"Matched: {len(plan)}/{len(playlist)} playlist items")
    print(f"Local files: {len(local_files)}")
    sources: dict[str, int] = {}
    for x in plan:
        sources[x.match_source] = sources.get(x.match_source, 0) + 1
    if sources:
        print("Match sources:")
        for source, count in sorted(sources.items()):
            print(f"  - {source}: {count}")

    if unmatched_playlist:
        print(f"\nUnmatched playlist items ({len(unmatched_playlist)}):")
        for idx in unmatched_playlist[:50]:
            print(f"  {idx:03d}. {p_by_idx[idx].title}")
        if len(unmatched_playlist) > 50:
            print(f"  ... +{len(unmatched_playlist) - 50} more")

    if unmatched_files:
        print(f"\nUnused local files ({len(unmatched_files)}):")
        for fid in unmatched_files[:50]:
            print(f"  - {f_by_id[fid].name}")
        if len(unmatched_files) > 50:
            print(f"  ... +{len(unmatched_files) - 50} more")


def print_preview(plan: list[PlanItem], limit: int = 40) -> None:
    print("\n================ PREVIEW ================")
    if not plan:
        print("No operations are ready.")
        return

    to_show = plan if len(plan) <= limit else plan[:limit]
    for item in to_show:
        disc = item.disc_text if item.disc_text is not None else "empty / removed"
        print(
            f"\n[{item.confidence:.2f} | {item.match_source}]\n"
            f"{item.source.name}\n"
            f"   -> {item.target.name}\n"
            f"   Album: {item.album}\n"
            f"   Track: {item.track_text}\n"
            f"   Disc : {disc}"
        )
    if len(plan) > limit:
        print(f"\n... {len(plan) - limit} operations hidden from preview only. They remain in the execution plan.")


def make_manifest_payload(
    directory: Path,
    playlist_url: str,
    playlist_title: str,
    model: str,
    plan: list[PlanItem],
    snapshots: dict[str, dict[str, list[str]]],
    status: str,
) -> dict[str, Any]:
    return {
        "version": 3,
        "status": status,
        "created_at": dt.datetime.now().astimezone().isoformat(),
        "directory": str(directory),
        "playlist_url": playlist_url,
        "playlist_title": playlist_title,
        "gemini_model": model,
        "operations": [
            {
                "old_name": item.source.name,
                "new_name": item.target.name,
                "playlist_index": item.playlist_index,
                "playlist_title": item.playlist_title,
                "album": item.album,
                "track": item.track_text,
                "disc": item.disc_text,
                "confidence": item.confidence,
                "match_source": item.match_source,
                "original_tags": snapshots.get(item.source.name, {}),
            }
            for item in plan
        ],
    }


def save_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_plan(
    directory: Path,
    playlist_url: str,
    playlist_title: str,
    model: str,
    plan: list[PlanItem],
) -> Path:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = directory / f"rename_manifest_{timestamp}.json"
    snapshots = {item.source.name: snapshot_id3(item.source) for item in plan}
    payload = make_manifest_payload(
        directory, playlist_url, playlist_title, model, plan, snapshots, "started"
    )
    save_manifest(manifest_path, payload)

    rename_pairs = [(x.source, x.target) for x in plan if x.source != x.target]
    tags_written: list[PlanItem] = []
    try:
        execute_two_phase_rename(rename_pairs)
        for item in plan:
            current = item.target if item.source != item.target else item.source
            write_ordering_tags(current, item)
            tags_written.append(item)
        payload["status"] = "completed"
        payload["completed_at"] = dt.datetime.now().astimezone().isoformat()
        save_manifest(manifest_path, payload)
        return manifest_path
    except Exception:
        for item in reversed(tags_written):
            current = item.target if item.target.exists() else item.source
            try:
                restore_ordering_tags(current, snapshots[item.source.name])
            except Exception as exc:
                eprint("Warning while restoring ID3 tags:", exc)
        reverse_pairs = [
            (item.target, item.source)
            for item in plan
            if item.target != item.source and item.target.exists()
        ]
        try:
            execute_two_phase_rename(reverse_pairs)
        except Exception as exc:
            eprint("Warning: some filenames could not be restored automatically:", exc)
        payload["status"] = "failed_rolled_back"
        payload["failed_at"] = dt.datetime.now().astimezone().isoformat()
        save_manifest(manifest_path, payload)
        raise


def undo_manifest(manifest_path: Path, apply: bool) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    directory = Path(data.get("directory") or manifest_path.parent).expanduser().resolve()
    operations = data.get("operations") or []

    print("\n=== Undo Preview ===")
    for op in reversed(operations):
        print(f"{op['new_name']}\n   -> {op['old_name']}")
    if not apply:
        print("\nNothing was changed. Add --apply to execute the undo operation.")
        return

    for op in reversed(operations):
        current = directory / str(op["new_name"])
        if not current.exists():
            raise RuntimeError(f"Cannot undo because the file does not exist: {current}")
        restore_ordering_tags(current, op.get("original_tags") or {})

    pairs = []
    for op in reversed(operations):
        current = directory / str(op["new_name"])
        original = directory / str(op["old_name"])
        if current != original:
            pairs.append((current, original))
    execute_two_phase_rename(pairs)
    print(f"\nSuccessfully restored {len(operations)} files.")


def get_api_key(args: argparse.Namespace) -> str:
    key = (
        args.api_key
        or os.environ.get("GEMINI_API_KEY")
        or getpass.getpass("Gemini API key (input hidden): ").strip()
    )
    if not key:
        raise RuntimeError("No Gemini API key was provided.")
    return key


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sort large MP3 collections according to a YouTube playlist using hybrid local + "
            "Gemini batch matching, then update filenames and ID3 tags."
        )
    )
    parser.add_argument("--playlist", help="YouTube playlist URL.")
    parser.add_argument("--directory", default=".", help="Directory containing MP3 files. Default: current directory.")
    parser.add_argument("--api-key", help="Gemini API key. Prefer GEMINI_API_KEY or hidden interactive input.")
    parser.add_argument(
        "--model",
        default="gemini-3.6-flash",
        help="Gemini model. Default: gemini-3.6-flash",
    )
    parser.add_argument("--album", help="Album name applied to every file. Default: playlist title.")
    parser.add_argument(
        "--disc-number", type=int, default=None,
        help="Unified disc number, e.g. 1 -> 1/1. If omitted, the Disc Number tag is removed.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=25,
        help="Playlist items per Gemini request. Default: 25.",
    )
    parser.add_argument(
        "--candidates", type=int, default=12,
        help="Candidate files considered per playlist item. Default: 12.",
    )
    parser.add_argument(
        "--auto-threshold", type=float, default=0.965,
        help="Threshold for high-confidence automatic local matching. Default: 0.965.",
    )
    parser.add_argument(
        "--auto-margin", type=float, default=0.08,
        help="Required score margin between the best and second-best local candidate. Default: 0.08.",
    )
    parser.add_argument(
        "--accept-confidence", type=float, default=0.78,
        help="Minimum confidence for accepting a Gemini batch match. Default: 0.78.",
    )
    parser.add_argument(
        "--reconcile-passes", type=int, default=2,
        help="Number of reconciliation passes. Default: 2.",
    )
    parser.add_argument(
        "--thinking-level", choices=["minimal", "low", "medium", "high"], default="medium",
        help="Thinking level for batch requests. Default: medium.",
    )
    parser.add_argument(
        "--reconcile-thinking-level", choices=["minimal", "low", "medium", "high"], default="high",
        help="Thinking level for reconciliation requests. Default: high.",
    )
    parser.add_argument(
        "--preview-limit", type=int, default=40,
        help="Maximum operations shown in preview. Does not affect execution.",
    )
    parser.add_argument(
        "--allow-partial", action="store_true",
        help="Allow --apply even when unmatched items remain. Not recommended.",
    )
    parser.add_argument("--apply", action="store_true", help="Apply filename and ID3 changes.")
    parser.add_argument("--undo", metavar="MANIFEST.json", help="Undo a previous operation using its manifest file.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    require_dependencies()

    if args.undo:
        undo_manifest(Path(args.undo).expanduser().resolve(), args.apply)
        return 0

    if args.batch_size < 5 or args.batch_size > 60:
        parser.error("--batch-size must be between 5 and 60.")
    if args.candidates < 3:
        parser.error("--candidates must be 3 or greater.")
    if not 0 <= args.auto_threshold <= 1:
        parser.error("--auto-threshold must be between 0 and 1.")
    if not 0 <= args.accept_confidence <= 1:
        parser.error("--accept-confidence must be between 0 and 1.")
    if args.reconcile_passes < 0 or args.reconcile_passes > 5:
        parser.error("--reconcile-passes must be between 0 and 5.")
    if args.disc_number is not None and args.disc_number < 1:
        parser.error("--disc-number must be 1 or greater.")

    directory = Path(args.directory).expanduser().resolve()
    if not directory.is_dir():
        raise RuntimeError(f"Directory does not exist: {directory}")

    playlist_url = (args.playlist or input("YouTube playlist URL: ")).strip()
    if not playlist_url:
        raise RuntimeError("No YouTube playlist URL was provided.")

    local_files = scan_mp3_files(directory)
    if not local_files:
        raise RuntimeError(f"No MP3 files were found in:\n{directory}")

    print("Fetching YouTube playlist ...")
    playlist_title, playlist = fetch_playlist(playlist_url)
    album = (args.album.strip() if args.album else playlist_title).strip() or "Audiobook / Course"

    print(f"Playlist: {playlist_title}")
    print(f"Playlist items: {len(playlist)}")
    print(f"Local MP3 files: {len(local_files)}")
    print(f"Album: {album}")
    print(f"Model: {args.model}")
    print(f"Batch size: {args.batch_size}")

    if len(playlist) != len(local_files):
        print(
            "\nWarning: the number of playlist items does not match the number of local MP3 files. "
            "--apply will remain blocked while unmatched items exist unless --allow-partial is used intentionally."
        )

    api_key = get_api_key(args)
    matches, unmatched_p, unmatched_f, _scores = match_pipeline(
        api_key=api_key,
        model=args.model,
        playlist=playlist,
        local_files=local_files,
        batch_size=args.batch_size,
        candidates_per_item=args.candidates,
        auto_threshold=args.auto_threshold,
        auto_margin=args.auto_margin,
        accept_confidence=args.accept_confidence,
        reconcile_passes=args.reconcile_passes,
        thinking_level=args.thinking_level,
        reconcile_thinking_level=args.reconcile_thinking_level,
    )

    plan = create_plan(
        directory=directory,
        playlist=playlist,
        local_files=local_files,
        matches=matches,
        album=album,
        disc_number=args.disc_number,
    )

    print_summary(plan, unmatched_p, unmatched_f, playlist, local_files)
    print_preview(plan, limit=max(1, args.preview_limit))

    complete = not unmatched_p and not unmatched_f and len(plan) == len(playlist) == len(local_files)
    if not complete:
        print(
            "\nWARNING: Matching is incomplete. No files will be changed by default.\n"
            "You can improve matching with settings such as:\n"
            "  --batch-size 20 --candidates 18 --reconcile-passes 3\n"
            "Or use --allow-partial only if you intentionally want to apply the resolved subset."
        )

    if not args.apply:
        print("\nPreview only: no filenames or ID3 tags were changed.")
        return 0

    if not complete and not args.allow_partial:
        raise RuntimeError(
            "--apply was refused because matching is incomplete. "
            "Run preview again after improving the matching settings, or add --allow-partial intentionally."
        )

    if not plan:
        raise RuntimeError("There are no operations to apply.")

    manifest = apply_plan(
        directory=directory,
        playlist_url=playlist_url,
        playlist_title=playlist_title,
        model=args.model,
        plan=plan,
    )

    print(f"\nSuccessfully processed {len(plan)} files.")
    print(f"Filename range: 001 - ... through {len(playlist):03d} - ...")
    print(f"Track Number: x/{len(playlist)}")
    print(f"Album: {album}")
    print("Disc Number: " + (f"{args.disc_number}/1" if args.disc_number else "empty / removed"))
    print("ID3: v2.3 with UTF-16 text for broad MP3-player compatibility.")
    print(f"Manifest/Undo: {manifest}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        eprint("\nCancelled by user.")
        raise SystemExit(130)
    except Exception as exc:
        eprint(f"\nError: {exc}")
        raise SystemExit(1)
