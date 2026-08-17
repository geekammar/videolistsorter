# VideoListSorter

**VideoListSorter** is a terminal-first Python utility for sorting large MP3 collections so they follow the exact order of a YouTube playlist.

It combines fast local filename/ID3 matching with **LLM batch matching** for ambiguous files, then safely renames the files and updates their ID3 metadata for reliable playback order on MP3 players.

## What it does

For a YouTube playlist and a directory containing matching MP3 files, VideoListSorter can:

- Fetch the playlist order and titles with `yt-dlp`.
- Match obvious files locally without using an LLM API.
- Send unresolved items to an LLM (Gemini or OpenAI-compatible) in small batches.
- Run reconciliation passes for difficult or ambiguous matches.
- Enforce one-to-one matching.
- Rename files with zero-padded ordering: `001 - Title.mp3`.
- Update ID3 tags (Title, Album, Track Number, Disc Number).
- Create a JSON undo manifest for easy rollback.

---

## Recommended Provider: Google Gemini

Gemini is the recommended default provider for most users. It offers a generous free tier (subject to Google's policy) and high-quality reasoning.

### How to get a Gemini API key:
1. Open [Google AI Studio](https://aistudio.google.com/).
2. Sign in with your Google account.
3. Go to the **API Keys** section.
4. Click **Create API key**.
5. Copy your key and use it with VideoListSorter.

---

## Installation

### Requirements
- Python 3.10+
- `yt-dlp`
- `mutagen`

### Install Dependencies
```bash
# In Termux (Android)
pkg install python-yt-dlp -y
python -m pip install -U mutagen

# In Linux/macOS
pip install yt-dlp mutagen
```

---

## Usage

### 1. Recommended (Gemini)
The default provider is Gemini. You will be prompted for your API key if it's not in your environment.

```bash
python videolistsorter.py \
  --playlist "https://www.youtube.com/playlist?list=..." \
  --directory .
```

### 2. OpenAI-Compatible Providers
You can use any provider that exposes an OpenAI-compatible Chat Completions endpoint (e.g., local LLMs, Groq, DeepSeek, etc.).

```bash
python videolistsorter.py \
  --playlist "https://www.youtube.com/playlist?list=..." \
  --directory . \
  --provider openai-compatible \
  --base-url "https://api.example.com/v1" \
  --model "model-id"
```

### Environment Variables
To avoid entering keys repeatedly:
```bash
export LLM_API_KEY='your-api-key'
export LLM_BASE_URL='https://api.example.com/v1' # For OpenAI-compatible
export LLM_MODEL='model-id'
```

---

## Batch Matching & Large Playlists

VideoListSorter is designed for large collections (200-1000+ files). It uses a staged pipeline:
1. **Local Matching**: Resolves clear matches instantly.
2. **LLM Batch Matching**: Processes remaining items in small groups.
3. **Reconciliation**: Final attempts for the hardest cases.

For very large playlists, you can adjust the batch size:
```bash
python videolistsorter.py --playlist "URL" --batch-size 30 --candidates 15
```

---

## Applying Changes & Undo

By default, the tool runs in **preview mode**. No files are changed unless you add `--apply`.

```bash
python videolistsorter.py --playlist "URL" --apply
```

If you need to undo an operation:
```bash
python videolistsorter.py --undo rename_manifest_YYYYMMDD_HHMMSS.json --apply
```

---

## CLI Reference

- `--playlist URL`: YouTube playlist URL.
- `--directory PATH`: Directory with MP3s.
- `--provider [gemini|openai-compatible]`: LLM provider (default: gemini).
- `--base-url URL`: API base URL (required for openai-compatible).
- `--model MODEL`: Model ID.
- `--api-key KEY`: API key.
- `--album NAME`: Set a shared album name.
- `--apply`: Actually rename files and update tags.
- `--undo MANIFEST.json`: Rollback a previous operation.
- `--allow-partial`: Allow execution even if some files weren't matched.
