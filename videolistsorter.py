#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VideoListSorter: MP3 Playlist Renamer + ID3 Tagger (Multi-Provider Edition)
===========================================================================

Designed for large collections (e.g. 200-1000+ MP3 files).

Pipeline:
1) Fetch YouTube playlist order/titles with yt-dlp.
2) Strong local fuzzy/exact matching in Python (no API cost).
3) Resolve remaining items with an LLM in small batches.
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

Supported Providers:
- Gemini (Default)
- OpenAI-compatible APIs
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
from abc import ABC, abstractmethod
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
    """Conservative one-to-one local matching."""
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


def defensive_json_parse(text: str) -> Any:
    """Extract and parse JSON, handling markdown fences."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


class LLMProvider(ABC):
    @abstractmethod
    def generate_json(self, prompt: str, thinking_level: str, max_output_tokens: int = 16384) -> dict[str, Any]:
        pass

    def _http_request(self, url: str, body: dict[str, Any], headers: dict[str, str], retries: int = 3) -> str:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            request = urllib.request.Request(url, data=encoded, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=240) as response:
                    return response.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"API HTTP {exc.code}: {error_body}")
                if exc.code not in {429, 500, 502, 503, 504} or attempt == retries:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = RuntimeError(f"Connection failed: {exc}")
                if attempt == retries:
                    raise last_error from exc
            
            wait_seconds = 2 ** (attempt - 1)
            print(f"  Retrying in {wait_seconds}s ...")
            time.sleep(wait_seconds)
        raise last_error or RuntimeError("API failure after retries.")


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    def generate_json(self, prompt: str, thinking_level: str, max_output_tokens: int = 16384) -> dict[str, Any]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(self.model, safe='-._')}:generateContent"
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "maxOutputTokens": max_output_tokens,
                "thinkingConfig": {"thinkingLevel": thinking_level},
            },
        }
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        
        raw = self._http_request(url, body, headers)
        envelope = json.loads(raw)
        candidates = envelope.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no valid candidate: {raw[:1000]}")

        candidate = candidates[0]
        if str(candidate.get("finishReason") or "") == "MAX_TOKENS":
            raise RuntimeError("Gemini reached maxOutputTokens. Reduce --batch-size.")

        parts = ((candidate.get("content") or {}).get("parts") or [])
        text_parts = [str(p.get("text")) for p in parts if p.get("text") and not p.get("thought")]
        if not text_parts:
            text_parts = [str(p.get("text")) for p in parts if p.get("text")]
        
        text = "\n".join(text_parts).strip()
        result = defensive_json_parse(text)
        if not isinstance(result, dict):
            raise RuntimeError("Unexpected JSON format from Gemini.")
        return result


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, api_key: str, model: str, base_url: str):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate_json(self, prompt: str, thinking_level: str, max_output_tokens: int = 16384) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_output_tokens,
            "response_format": {"type": "json_object"}
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        raw = self._http_request(url, body, headers)
        envelope = json.loads(raw)
        choices = envelope.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI-compatible provider returned no choices: {raw[:1000]}")

        text = choices[0].get("message", {}).get("content", "").strip()
        result = defensive_json_parse(text)
        if not isinstance(result, dict):
            raise RuntimeError("Unexpected JSON format from provider.")
        return result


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


def parse_llm_matches(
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
        final = round(0.88 * ai + 0.12 * local, 4)
        provisional.append(Match(
            playlist_index=pidx,
            file_id=fid,
            source=source,
            ai_confidence=ai,
            local_score=local,
            final_confidence=final,
        ))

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


def batch_prompt(payload: list[dict[str, Any]]) -> str:
    return f"""
You are a precise matching engine for local MP3 files and YouTube playlist items.

You are given a set of playlist items. Each item has a shortlist of possible local candidate files.
Choose the local file that actually represents the same lesson, chapter, or recording.

Strict rules:
1. Each playlist_index may be matched to at most one file_id.
2. Each file_id may be used at most once in this request.
3. Numeric prefixes in filenames may be stale or incorrect; ignore them when judging identity.
4. Use the semantic meaning of the filename and the ID3 Title when available.
5. If no candidate is correct, do not guess; leave that playlist item unmatched.
6. Return JSON only.

Required format:
{{
  "matches": [
    {{"playlist_index": 1, "file_id": 10, "confidence": 0.97}}
  ]
}}

Data:
{json.dumps(payload, ensure_ascii=False)}
""".strip()


def reconciliation_prompt(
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
This is the final reconciliation stage for matching remaining MP3 files to playlist items.
Easy matches are resolved; analyze these ambiguous cases carefully.

Rules:
- Enforce one-to-one matching.
- Ignore stale numeric prefixes.
- Compare full semantic meaning.
- Return JSON only.

Required format:
{{"matches":[{{"playlist_index":1,"file_id":2,"confidence":0.90}}]}}

Remaining data:
{json.dumps(items, ensure_ascii=False)}
""".strip()


def match_pipeline(
    llm: LLMProvider,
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
        print(f"\n[2/3] LLM batch matching: {len(remaining_p)} playlist items remaining ...")
        batch_list = list(chunks(remaining_p, batch_size))
        for n, p_batch in enumerate(batch_list, start=1):
            if not remaining_f:
                break
            p_batch = [pidx for pidx in p_batch if pidx not in used_p]
            if not p_batch:
                continue

            payload = shortlist_candidates(
                p_batch, remaining_f, playlist_by_index, files_by_id, score_lookup, candidates_per_item
            )
            print(f"  Batch {n}/{len(batch_list)}: {len(p_batch)} playlist items ...", flush=True)
            data = llm.generate_json(prompt=batch_prompt(payload), thinking_level=thinking_level)
            proposed = parse_llm_matches(
                data, set(p_batch), set(remaining_f), score_lookup, f"llm-batch-{n}"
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

    for pass_no in range(1, reconcile_passes + 1):
        remaining_p = sorted(set(playlist_by_index) - used_p)
        remaining_f = set(files_by_id) - used_f
        if not remaining_p or not remaining_f:
            break

        print(f"\n[3/3] Reconciliation pass {pass_no}/{reconcile_passes}: {len(remaining_p)} playlist items ...")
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

            prompt = reconciliation_prompt(
                p_batch, current_remaining_f, playlist_by_index, files_by_id, score_lookup,
                candidates_per_item=max(candidates_per_item, 18)
            )
            print(f"  Reconcile batch {rb_no}/{len(reconcile_batches)} ...", flush=True)
            data = llm.generate_json(prompt=prompt, thinking_level=reconcile_thinking_level)
            proposed = parse_llm_matches(
                data, set(p_batch), set(current_remaining_f), score_lookup, f"llm-reconcile-{pass_no}-{rb_no}"
            )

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

    remaining_p = sorted(set(playlist_by_index) - used_p)
    remaining_f = sorted(set(files_by_id) - used_f)
    if len(remaining_p) == 1 and len(remaining_f) == 1:
        pidx, fid = remaining_p[0], remaining_f[0]
        score = score_lookup[(pidx, fid)]
        accepted.append(Match(
            playlist_index=pidx, file_id=fid, source="forced-final-one-to-one",
            ai_confidence=0.60, local_score=score, final_confidence=round(max(0.60, score), 4)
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
            raise RuntimeError(f"File exists at target: {item.target}")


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
        raise RuntimeError("Mutagen not loaded.")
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
    for fid in ("TIT2", "TALB", "TRCK", "TPOS"):
        set_text_frame(tags, fid, [str(x) for x in (snapshot.get(fid) or [])])
    tags.save(path, v2_version=3)


def execute_two_phase_rename(pairs: list[tuple[Path, Path]]) -> None:
    pairs = [(src, dst) for src, dst in pairs if src != dst]
    if not pairs:
        return
    records: list[dict[str, Path]] = []
    try:
        for source, target in pairs:
            temp = source.with_name(f".playlist_tmp_{uuid.uuid4().hex}{source.suffix}")
            source.rename(temp)
            records.append({"source": source, "target": target, "temp": temp})
        for r in records:
            r["temp"].rename(r["target"])
    except Exception:
        for r in records:
            curr = r["target"] if r["target"].exists() else (r["temp"] if r["temp"].exists() else None)
            if curr:
                try: curr.rename(r["source"])
                except: pass
        raise


def print_summary(plan: list[PlanItem], unmatched_p: list[int], unmatched_f: list[int], playlist: list[PlaylistItem], local_files: list[LocalAudio]) -> None:
    p_by_idx = {p.index: p for p in playlist}
    f_by_id = {f.file_id: f for f in local_files}
    print("\n================ MATCH SUMMARY ================")
    print(f"Matched: {len(plan)}/{len(playlist)} playlist items")
    print(f"Local files: {len(local_files)}")
    sources: dict[str, int] = {}
    for x in plan: sources[x.match_source] = sources.get(x.match_source, 0) + 1
    for s, c in sorted(sources.items()): print(f"  - {s}: {c}")
    if unmatched_p:
        print(f"\nUnmatched playlist items ({len(unmatched_p)}):")
        for idx in unmatched_p[:50]: print(f"  {idx:03d}. {p_by_idx[idx].title}")
    if unmatched_f:
        print(f"\nUnused local files ({len(unmatched_f)}):")
        for fid in unmatched_f[:50]: print(f"  - {f_by_id[fid].name}")


def print_preview(plan: list[PlanItem], limit: int = 40) -> None:
    print("\n================ PREVIEW ================")
    for item in plan[:limit]:
        print(f"\n[{item.confidence:.2f} | {item.match_source}]\n{item.source.name}\n   -> {item.target.name}")
    if len(plan) > limit: print(f"\n... {len(plan) - limit} more hidden.")


def apply_plan(directory: Path, playlist_url: str, playlist_title: str, model: str, plan: list[PlanItem], provider: str) -> Path:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = directory / f"rename_manifest_{timestamp}.json"
    snapshots = {item.source.name: snapshot_id3(item.source) for item in plan}
    payload = {
        "version": 3, "status": "started", "created_at": dt.datetime.now().astimezone().isoformat(),
        "directory": str(directory), "playlist_url": playlist_url, "playlist_title": playlist_title,
        "llm_provider": provider, "llm_model": model,
        "operations": [
            {
                "old_name": i.source.name, "new_name": i.target.name, "playlist_index": i.playlist_index,
                "playlist_title": i.playlist_title, "album": i.album, "track": i.track_text,
                "disc": i.disc_text, "confidence": i.confidence, "match_source": i.match_source,
                "original_tags": snapshots.get(i.source.name, {}),
            } for i in plan
        ],
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        execute_two_phase_rename([(x.source, x.target) for x in plan if x.source != x.target])
        for item in plan:
            write_ordering_tags(item.target if item.source != item.target else item.source, item)
        payload["status"] = "completed"
        payload["completed_at"] = dt.datetime.now().astimezone().isoformat()
        manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest_path
    except Exception:
        payload["status"] = "failed"
        manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        raise


def undo_manifest(manifest_path: Path, apply: bool) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    directory = Path(data.get("directory") or manifest_path.parent).expanduser().resolve()
    ops = data.get("operations") or []
    print("\n=== Undo Preview ===")
    for op in reversed(ops): print(f"{op['new_name']} -> {op['old_name']}")
    if not apply: return
    for op in reversed(ops):
        curr = directory / str(op["new_name"])
        restore_ordering_tags(curr, op.get("original_tags") or {})
    execute_two_phase_rename([(directory / str(op["new_name"]), directory / str(op["old_name"])) for op in reversed(ops) if op["new_name"] != op["old_name"]])


def get_api_key(args: argparse.Namespace) -> str:
    if args.provider == "gemini":
        key = args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY")
        prompt = "Gemini API key (input hidden): "
    else:
        key = args.api_key or os.environ.get("LLM_API_KEY")
        prompt = f"{args.provider.capitalize()} API key (input hidden): "
    
    if not key:
        key = getpass.getpass(prompt).strip()
    if not key:
        raise RuntimeError(f"No API key provided for {args.provider}.")
    return key


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sort MP3s by YouTube playlist order.")
    parser.add_argument("--playlist", help="YouTube playlist URL.")
    parser.add_argument("--directory", default=".", help="MP3 directory.")
    parser.add_argument("--provider", choices=["gemini", "openai-compatible"], default="gemini", help="LLM provider. Default: gemini")
    parser.add_argument("--base-url", help="Base URL for openai-compatible provider.")
    parser.add_argument("--model", help="LLM model ID. Default depends on provider.")
    parser.add_argument("--api-key", help="API key.")
    parser.add_argument("--album", help="Album tag.")
    parser.add_argument("--disc-number", type=int, help="Unified disc number.")
    parser.add_argument("--batch-size", type=int, default=25, help="Items per LLM batch. Default: 25.")
    parser.add_argument("--candidates", type=int, default=12, help="Candidates per item. Default: 12.")
    parser.add_argument("--auto-threshold", type=float, default=0.965, help="Local match threshold.")
    parser.add_argument("--auto-margin", type=float, default=0.08, help="Local match margin.")
    parser.add_argument("--accept-confidence", type=float, default=0.78, help="LLM match confidence.")
    parser.add_argument("--reconcile-passes", type=int, default=2, help="Reconciliation passes.")
    parser.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"], default="medium", help="Gemini thinking level.")
    parser.add_argument("--reconcile-thinking-level", choices=["minimal", "low", "medium", "high"], default="high", help="Gemini reconcile thinking level.")
    parser.add_argument("--preview-limit", type=int, default=40, help="Preview limit.")
    parser.add_argument("--allow-partial", action="store_true", help="Allow partial apply.")
    parser.add_argument("--apply", action="store_true", help="Apply changes.")
    parser.add_argument("--undo", metavar="MANIFEST.json", help="Undo manifest.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    require_dependencies()

    if args.undo:
        undo_manifest(Path(args.undo).expanduser().resolve(), args.apply)
        return 0

    if not args.playlist:
        parser.error("--playlist is required unless using --undo.")

    api_key = get_api_key(args)
    
    if args.provider == "gemini":
        model = args.model or os.environ.get("LLM_MODEL") or "gemini-3.6-flash"
        llm = GeminiProvider(api_key, model)
    else:
        base_url = args.base_url or os.environ.get("LLM_BASE_URL")
        if not base_url:
            parser.error("--base-url or LLM_BASE_URL is required for openai-compatible provider.")
        model = args.model or os.environ.get("LLM_MODEL")
        if not model:
            parser.error("--model or LLM_MODEL is required for openai-compatible provider.")
        llm = OpenAICompatibleProvider(api_key, model, base_url)

    directory = Path(args.directory).expanduser().resolve()
    if not directory.is_dir():
        eprint(f"Directory not found: {directory}")
        return 1

    print(f"Scanning {directory} ...")
    local_files = scan_mp3_files(directory)
    if not local_files:
        eprint("No MP3 files found.")
        return 1

    print(f"Fetching playlist {args.playlist} ...")
    playlist_title, playlist = fetch_playlist(args.playlist)
    print(f"Playlist: {playlist_title} ({len(playlist)} items)")

    matches, unmatched_p, unmatched_f, _ = match_pipeline(
        llm, playlist, local_files, args.batch_size, args.candidates,
        args.auto_threshold, args.auto_margin, args.accept_confidence,
        args.reconcile_passes, args.thinking_level, args.reconcile_thinking_level
    )

    plan = create_plan(directory, playlist, local_files, matches, args.album or playlist_title, args.disc_number)
    print_summary(plan, unmatched_p, unmatched_f, playlist, local_files)
    print_preview(plan, args.preview_limit)

    if unmatched_p or unmatched_f:
        if not args.allow_partial:
            print("\nMatching is incomplete. --apply is blocked. Use --allow-partial to override.")
            return 0

    if args.apply:
        manifest = apply_plan(directory, args.playlist, playlist_title, llm.model, plan, args.provider)
        print(f"\nApplied changes. Manifest: {manifest.name}")
    else:
        print("\nPreview only. Add --apply to execute.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
