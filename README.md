# VideoListSorter

**VideoListSorter** is a terminal-first Python utility for sorting large MP3 collections so they follow the exact order of a YouTube playlist.

It combines fast local filename/ID3 matching with **Gemini batch matching** for ambiguous files, then safely renames the files and updates their ID3 metadata for reliable playback order on MP3 players.

The default Gemini model is **`gemini-3.6-flash`**.

## What it does

For a YouTube playlist and a directory containing matching MP3 files, VideoListSorter can:

- Fetch the playlist order and titles with `yt-dlp`.
- Match obvious files locally without using the Gemini API.
- Send only unresolved items to Gemini in small batches.
- Run reconciliation passes for difficult or ambiguous matches.
- Enforce one-to-one matching so a local file is not assigned twice.
- Refuse to apply changes when matching is incomplete unless partial execution is explicitly requested.
- Rename files with zero-padded ordering:

  ```text
  001 - First Lesson.mp3
  002 - Second Lesson.mp3
  003 - Third Lesson.mp3
  ```

- Update ID3 tags:
  - **Title** = YouTube playlist item title
  - **Album** = one shared album name for the entire collection
  - **Track Number** = `1/N`, `2/N`, `3/N`, ...
  - **Disc Number** = removed by default or unified with `--disc-number`
- Write ID3v2.3 tags for broad MP3-player compatibility.
- Create a JSON undo manifest before applying changes.
- Restore both filenames and the affected ID3 tags with `--undo`.

## Why batch matching?

Sending hundreds of filenames to an LLM in one request is less reliable than splitting the work into controlled stages.

VideoListSorter uses this pipeline:

```text
YouTube playlist + local MP3 files
              |
              v
High-confidence local matching
              |
              v
Gemini batch matching
              |
              v
Reconciliation passes
              |
              v
Global validation
              |
              v
Preview
              |
              v
Rename + ID3 update
```

This design is intended for large collections, including playlists with hundreds of files.

---

## Requirements

- Python 3.10+
- Internet connection
- A Gemini API key
- `yt-dlp`
- `mutagen`

The tool is especially suited to **Termux on Android**, but the Python script can also run on normal desktop Linux/macOS environments with the required dependencies installed.

---

## Installation on Termux / Android

### 1. Update Termux

```bash
pkg update
pkg upgrade -y
```

### 2. Install Python, Git, and yt-dlp

```bash
pkg install python git python-yt-dlp -y
```

### 3. Install Mutagen

Use `python -m pip` rather than relying on a standalone `pip` command:

```bash
python -m pip install -U mutagen
```

### 4. Give Termux access to Android storage

```bash
termux-setup-storage
```

Approve the Android storage permission when prompted.

### 5. Clone the repository

```bash
git clone https://github.com/geekammar/videolistsorter.git
cd videolistsorter
```

### 6. Verify the tool

```bash
python videolistsorter.py --help
```

---

## Gemini API key

VideoListSorter supports three ways to provide your Gemini API key.

### Recommended: hidden interactive input

Simply do not pass a key in the command. The script will ask for it:

```text
Gemini API key (input hidden):
```

Your key will not be displayed while you type or paste it.

### Environment variable

```bash
export GEMINI_API_KEY='YOUR_API_KEY_HERE'
```

Then run VideoListSorter normally.

### Command-line argument

```bash
python videolistsorter.py --api-key 'YOUR_API_KEY_HERE' ...
```

This works, but is **not recommended** because the key may be stored in your shell history.

Never commit your API key to this repository.

---

# Usage

## Basic preview

Go to the directory containing the MP3 files:

```bash
cd /path/to/your/mp3/files
```

Run VideoListSorter from the cloned repository:

```bash
python ~/videolistsorter/videolistsorter.py \
  --playlist "https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID" \
  --directory .
```

The default mode is **preview only**.

No filename or ID3 tag is changed unless `--apply` is supplied.

---

## Recommended configuration for a large playlist

For a collection around 200-300 files, start with:

```bash
python ~/videolistsorter/videolistsorter.py \
  --playlist "https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID" \
  --directory . \
  --model gemini-3.6-flash \
  --batch-size 25 \
  --candidates 12 \
  --thinking-level medium \
  --reconcile-thinking-level high
```

You should see progress similar to:

```text
[1/3] High-confidence local matching without API ...
  Resolved 78 matches locally with high confidence.

[2/3] Gemini batch matching: 152 playlist items remaining ...
  Batch 1/7: 25 playlist items ...
    Accepted 24; total matched: 102/230

[3/3] Reconciliation pass 1/2: 8 playlist items and 8 local files ...
  Added 7 matches in this pass.
```

At the end, inspect the match summary.

For a complete 230-file collection, the ideal result is:

```text
================ MATCH SUMMARY ================
Matched: 230/230 playlist items
Local files: 230
```

---

## Apply the changes

Only after reviewing the preview and confirming the matching result, run the same command with `--apply`:

```bash
python ~/videolistsorter/videolistsorter.py \
  --playlist "https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID" \
  --directory . \
  --model gemini-3.6-flash \
  --batch-size 25 \
  --candidates 12 \
  --thinking-level medium \
  --reconcile-thinking-level high \
  --apply
```

The resulting filenames will look like:

```text
001 - First Lesson.mp3
002 - Second Lesson.mp3
003 - Third Lesson.mp3
...
230 - Final Lesson.mp3
```

For a 230-track collection, the ID3 Track Number values become:

```text
1/230
2/230
3/230
...
230/230
```

---

## Set a custom album name

By default, the YouTube playlist title is used as the shared Album tag.

To choose your own album name:

```bash
python ~/videolistsorter/videolistsorter.py \
  --playlist "PLAYLIST_URL" \
  --directory . \
  --album "My Audiobook" \
  --apply
```

---

## Disc Number behavior

By default, VideoListSorter removes the Disc Number (`TPOS`) tag from every processed file.

This avoids some MP3 players sorting tracks by disc before track number.

If you intentionally want a unified disc number, use:

```bash
--disc-number 1
```

This writes:

```text
1/1
```

to all processed files.

---

## If some files remain unmatched

Do **not** immediately use `--allow-partial`.

First retry with smaller batches and more candidates:

```bash
python ~/videolistsorter/videolistsorter.py \
  --playlist "PLAYLIST_URL" \
  --directory . \
  --model gemini-3.6-flash \
  --batch-size 20 \
  --candidates 18 \
  --reconcile-passes 3 \
  --thinking-level high \
  --reconcile-thinking-level high
```

By default, `--apply` is blocked when unresolved playlist items or unused local files remain.

### Partial execution

If you explicitly want to process only the resolved subset:

```bash
--allow-partial --apply
```

Use this carefully. It is intentionally not the default behavior.

---

## Preview more results

The script limits preview output so a large collection does not flood the terminal.

To display up to 300 planned operations:

```bash
--preview-limit 300
```

This changes only terminal output, not the number of files processed.

---

# Undo / rollback

Every successful apply operation creates a manifest similar to:

```text
rename_manifest_20260816_214500.json
```

The manifest stores the original filenames and the affected ID3 values.

### Preview an undo

```bash
python ~/videolistsorter/videolistsorter.py \
  --undo rename_manifest_20260816_214500.json
```

### Execute the undo

```bash
python ~/videolistsorter/videolistsorter.py \
  --undo rename_manifest_20260816_214500.json \
  --apply
```

---

# Command-line reference

```text
--playlist URL
    YouTube playlist URL.

--directory PATH
    Directory containing the MP3 files. Default: current directory.

--model MODEL
    Gemini model. Default: gemini-3.6-flash.

--album NAME
    Album tag applied to every processed file.

--disc-number N
    Set one unified Disc Number. If omitted, Disc Number is removed.

--batch-size N
    Number of playlist items sent in each Gemini batch. Default: 25.

--candidates N
    Candidate local files considered per playlist item. Default: 12.

--auto-threshold FLOAT
    Threshold for automatic local matches. Default: 0.965.

--auto-margin FLOAT
    Required score gap between the best and second-best local match.
    Default: 0.08.

--accept-confidence FLOAT
    Minimum confidence for accepting a Gemini batch match. Default: 0.78.

--reconcile-passes N
    Number of final reconciliation attempts. Default: 2.

--thinking-level LEVEL
    Gemini thinking level for normal batches:
    minimal | low | medium | high

--reconcile-thinking-level LEVEL
    Gemini thinking level for reconciliation batches.

--preview-limit N
    Maximum operations printed in the terminal preview.

--allow-partial
    Permit apply even when matching is incomplete.

--apply
    Actually rename files and update tags.

--undo MANIFEST.json
    Restore a previous operation from its manifest.
```

For the authoritative CLI reference on your installed version:

```bash
python videolistsorter.py --help
```

---

# How matching works

VideoListSorter does not blindly ask an LLM to reorder every file in one huge response.

It uses several safety and accuracy stages:

1. Normalize filenames while preserving the original file.
2. Compare playlist titles against filenames and existing ID3 Title tags.
3. Automatically accept only strong, unambiguous local matches.
4. Build a shortlist of candidate files for unresolved playlist items.
5. Send small batches to Gemini.
6. Remove already-used files from subsequent candidate pools.
7. Run additional reconciliation passes for the hardest remaining cases.
8. Validate one-to-one assignments globally.
9. Show a preview.
10. Apply filename and ID3 changes only when explicitly requested.

---

# MP3-player ordering

VideoListSorter intentionally writes several consistent ordering signals:

```text
Filename     -> 001 - Title.mp3
Track Number -> 1/N
Album        -> identical for every track
Disc Number  -> removed by default
```

This improves compatibility with MP3 players that do not sort files purely by filename.

---

# Troubleshooting

## `pip` points to an old Python version

Use:

```bash
python -m pip --version
```

Then install Python packages with:

```bash
python -m pip install -U mutagen
```

instead of calling `pip` directly.

## `yt_dlp` is missing on Termux

```bash
pkg install python-yt-dlp -y
```

Verify:

```bash
python -c "import yt_dlp; print('yt-dlp OK')"
```

## Gemini model error

Use the stable model explicitly:

```bash
--model gemini-3.6-flash
```

## Matching stops before all files are resolved

Try:

```text
--batch-size 20
--candidates 18
--reconcile-passes 3
--thinking-level high
--reconcile-thinking-level high
```

## Rate limit / HTTP 429

The script retries transient Gemini API errors automatically. If the quota remains exhausted, wait for your API quota window to recover and run the preview again.

---

# Safety notes

- Always run preview before `--apply`.
- Keep a backup of irreplaceable audio collections.
- Do not commit API keys.
- Do not commit personal audio files.
- Avoid `--allow-partial` unless partial processing is intentional.
- Keep the generated manifest until you have verified the files on your MP3 player.

---

# Project files

```text
videolistsorter/
├── videolistsorter.py
├── README.md
├── requirements.txt
└── .gitignore
```

No license file is included unless the repository owner explicitly chooses one.
