# Podcast Transcriber for Obsidian

A small Python script that checks a podcast RSS feed, downloads any new episodes, transcribes them with speaker names and timestamps, and saves them straight into your Obsidian vault as Markdown notes.

I built it because I wanted searchable transcripts of podcast episodes sitting alongside my regular notes without paying for a monthly transcription tool. You can run it with your own API key (Gemini, OpenAI, Groq, Claude, or OpenRouter) or completely offline on your own machine using local Whisper and Ollama.

## What you get

Each episode becomes a single Markdown file named `YY-MM-DD - Episode Title.md` inside your chosen vault folder. It includes:

- YAML frontmatter with the title, show name, date, audio link, `[[Host]]`, and `[[Guest]]` links (for interview titles)
- A short 2–3 sentence summary and a few bullet points covering the main topics
- A timestamped transcript

If a file already exists in your vault, the script skips it, so you can run it as often as you like without paying to transcribe the same episode twice. Temporary audio files are deleted automatically once an episode finishes.

## Getting started

### 1. Install the script

```bash
git clone https://github.com/tominniss-stack/podcast-transcripts.git
cd podcast-transcripts
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you want to transcribe offline with no cloud API key, install the optional local Whisper package too:

```bash
pip install -r requirements-local.txt
```

*(If you use OpenAI or Groq Whisper with long episodes over 24 MB, install `ffmpeg` — `brew install ffmpeg` on Mac or `sudo apt install ffmpeg` on Ubuntu — so the script can split large audio files automatically.)*

### 2. Run the setup wizard

```bash
python3 podcast_sync.py --setup
```

The wizard asks which AI provider or local model you want to use, hides your API key while you paste it, saves everything into a local `.env` file (`chmod 600`), and offers to test the connection straight away.

If you prefer editing files by hand, copy `.env.example` to `.env` and fill in your values.

### 3. Preview and run

Test your feed first without downloading or transcribing anything:

```bash
./run_sync.sh --dry-run
```

Then transcribe one episode, a small batch, or everything that's missing:

```bash
# Match a single episode by title
./run_sync.sh --episode "Guest Name"

# Do the next 3 episodes only
./run_sync.sh --limit 3

# Sync all pending episodes
./run_sync.sh
```

## Choosing an AI provider or local model

Most text models (Claude, Ollama, LM Studio, OpenRouter) can't take a raw 60-minute MP3 directly. To keep things simple, the script uses two paths:

- **Google Gemini (easiest):** Sends the audio straight to Gemini (`gemini-3.8-flash` by default) and gets back the speaker-labelled transcript and summary in one call.
- **Any other key or local model:** Transcribes the audio first (using OpenAI Whisper, Groq Whisper, or local `faster-whisper`), then hands the text to your chosen model to summarise and tidy up.

| Setting (`AI_PROVIDER`) | Transcription | Summary & tidy-up | Good to know |
| --- | --- | --- | --- |
| `gemini` *(default)* | Gemini | Gemini | One key, handles long audio directly. |
| `openai` | OpenAI Whisper | OpenAI (`gpt-4o-mini`) | Auto-splits files over 24 MB with `ffmpeg`. |
| `groq` | Groq Whisper | Groq (`llama-3.3-70b-versatile`) | Very fast; auto-splits files over 24 MB. |
| `ollama` / `local` | Local `faster-whisper` | Ollama (`llama3.2`) | Free and offline. Needs `requirements-local.txt`. |
| `lmstudio` | Local `faster-whisper` | LM Studio (`localhost:1234/v1`) | Free and offline. Needs `requirements-local.txt`. |
| `anthropic` | `local-whisper`, `openai`, or `groq` | Claude | Uses Claude for the summary and formatting. |
| `openrouter` / `custom` | `local-whisper`, `openai`, or `groq` | Any OpenAI-compatible URL | Works with OpenRouter, vLLM, Docker Model Runner, etc. |

You can also override your `.env` for a single run:

```bash
# Try a local Ollama model for one episode
./run_sync.sh --provider ollama --model llama3.2 --limit 1

# Raw local transcript only, skipping the summary step
./run_sync.sh --stt-provider local-whisper --no-summary --limit 1
```

## Syncing more than one podcast

If you follow several shows and want each one in its own Obsidian folder, copy `feeds.example.conf` to `feeds.conf` and add one line per podcast:

```text
My Podcast|https://feeds.example.com/my-podcast.rss|Podcasts/My Podcast
Interview Show|https://feeds.example.com/interviews.rss|Podcasts/Interviews/Transcripts
```

`run_sync.sh` picks up `feeds.conf` automatically and keeps it ignored by git.

## Running it automatically on a Mac

If you want your Mac to check for new episodes once a day in the background:

1. Copy `com.example.podcast-sync.plist.example` to `~/Library/LaunchAgents/com.example.podcast-sync.plist`.
2. Replace `/path/to/podcast_transcripts` in that file with the real path to this folder.
3. Load it with `launchctl`:

```bash
launchctl load ~/Library/LaunchAgents/com.example.podcast-sync.plist
```

## Running the tests

```bash
python3 -m unittest discover -s tests -v
```

## Licence

MIT — see [LICENSE](LICENSE).
