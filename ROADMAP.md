# Podcast Transcripts — Roadmap

> Automated podcast episode downloader, multi-provider/local transcription pipeline, and Obsidian Markdown exporter.

## Done
- [x] **Download, Diarisation & Obsidian Export Pipeline**: Built end-to-end podcast audio download, speaker-named transcription, and Obsidian Markdown formatting workflow (`README.md`).
- [x] **Public Release Cleanup (2026-12-29)**: Stripped personal references, added `.env.example`, `feeds.example.conf`, `com.example.podcast-sync.plist.example`, `requirements.txt`, `requirements-local.txt`, MIT `LICENSE`, and plain-English `README.md`.
- [x] **Bring-Your-Own-Key & Local Model Support (2026-12-29)**: Added `providers.py` (Gemini native fast path + two-stage pipeline for OpenAI, Groq, Anthropic Claude, OpenRouter, Ollama, LM Studio, and local `faster-whisper` with `ffmpeg` chunking), interactive `--setup` wizard (`setup_wizard.py`), and unit tests (`tests/test_providers.py`).
- [x] **Public GitHub Release (2026-12-29)**: Squashed into a clean single-commit history and published publicly to `github.com/tominniss-stack/podcast-transcripts`.

## In Progress
- *(None currently)*

## What's Left
- [ ] **Portfolio Link**: Add a brief footnote/link to `github.com/tominniss-stack/podcast-transcripts` on `tominniss.com/software/`.
