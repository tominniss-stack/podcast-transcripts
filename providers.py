from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import requests

logger = logging.getLogger("podcast_sync")

OPENAI_MAX_AUDIO_BYTES = 24 * 1024 * 1024  # 24 MB safety margin under 25 MB limit
CHUNK_SECONDS = 900  # 15 minutes per chunk

DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "openai_stt": "whisper-1",
    "openai_llm": "gpt-4o-mini",
    "groq_stt": "whisper-large-v3-turbo",
    "groq_llm": "llama-3.3-70b-versatile",
    "anthropic_llm": "claude-sonnet-4-20250514",
    "ollama_llm": "llama3.2",
    "lmstudio_llm": "local-model",
    "openrouter_llm": "openai/gpt-4o-mini",
    "local_whisper": "small",
}

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "anthropic": "https://api.anthropic.com/v1",
}


@dataclass
class ProviderConfig:
    """Resolved transcription and formatting configuration."""

    preset: str
    stt_provider: str
    stt_model: str
    stt_api_key: str
    stt_base_url: str
    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_base_url: str
    no_summary: bool = False

    @property
    def is_gemini_native(self) -> bool:
        return self.stt_provider == "gemini" and self.llm_provider in ("gemini", "none")


def format_timestamp(seconds: float) -> str:
    """Formats seconds into [MM:SS] or [HH:MM:SS]."""
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


def _first_non_empty(*values: Optional[str]) -> str:
    for v in values:
        if v and v.strip():
            return v.strip()
    return ""


def build_provider_config(args: Any = None, env: Optional[dict[str, str]] = None) -> ProviderConfig:
    """Builds ProviderConfig from CLI args, environment variables, and sensible defaults."""
    e = env if env is not None else os.environ

    cli_provider = getattr(args, "provider", None) if args else None
    cli_stt = getattr(args, "stt_provider", None) if args else None
    cli_llm = getattr(args, "llm_provider", None) if args else None
    cli_model = getattr(args, "model", None) if args else None
    cli_base_url = getattr(args, "base_url", None) if args else None
    cli_no_summary = bool(getattr(args, "no_summary", False)) if args else False

    preset = _first_non_empty(cli_provider, e.get("AI_PROVIDER")).lower()

    # Auto-detect preset if none explicitly set
    if not preset:
        if e.get("STT_PROVIDER") or e.get("LLM_PROVIDER"):
            preset = "custom"
        elif e.get("GEMINI_API_KEY"):
            preset = "gemini"
        elif e.get("OPENAI_API_KEY"):
            preset = "openai"
        elif e.get("GROQ_API_KEY"):
            preset = "groq"
        elif e.get("ANTHROPIC_API_KEY"):
            preset = "anthropic"
        elif e.get("OPENROUTER_API_KEY"):
            preset = "openrouter"
        elif e.get("LLM_BASE_URL"):
            preset = "custom"
        else:
            preset = "gemini"

    # Normalize aliases
    if preset == "local":
        preset = "ollama"

    # Preset defaults
    stt_provider = ""
    stt_model = ""
    stt_api_key = ""
    stt_base_url = ""
    llm_provider = ""
    llm_model = ""
    llm_api_key = ""
    llm_base_url = ""

    if preset == "gemini":
        stt_provider = "gemini"
        llm_provider = "gemini"
        stt_model = _first_non_empty(e.get("GEMINI_MODEL"), DEFAULT_MODELS["gemini"])
        llm_model = stt_model
        stt_api_key = _first_non_empty(e.get("GEMINI_API_KEY"))
        llm_api_key = stt_api_key
    elif preset == "openai":
        stt_provider = "openai"
        stt_model = DEFAULT_MODELS["openai_stt"]
        stt_base_url = DEFAULT_BASE_URLS["openai"]
        stt_api_key = _first_non_empty(e.get("OPENAI_API_KEY"))
        llm_provider = "openai-compatible"
        llm_model = DEFAULT_MODELS["openai_llm"]
        llm_base_url = DEFAULT_BASE_URLS["openai"]
        llm_api_key = stt_api_key
    elif preset == "groq":
        stt_provider = "groq"
        stt_model = DEFAULT_MODELS["groq_stt"]
        stt_base_url = DEFAULT_BASE_URLS["groq"]
        stt_api_key = _first_non_empty(e.get("GROQ_API_KEY"))
        llm_provider = "openai-compatible"
        llm_model = DEFAULT_MODELS["groq_llm"]
        llm_base_url = DEFAULT_BASE_URLS["groq"]
        llm_api_key = stt_api_key
    elif preset == "ollama":
        stt_provider = "local-whisper"
        stt_model = DEFAULT_MODELS["local_whisper"]
        llm_provider = "openai-compatible"
        llm_model = DEFAULT_MODELS["ollama_llm"]
        llm_base_url = DEFAULT_BASE_URLS["ollama"]
        llm_api_key = "ollama"
    elif preset == "lmstudio":
        stt_provider = "local-whisper"
        stt_model = DEFAULT_MODELS["local_whisper"]
        llm_provider = "openai-compatible"
        llm_model = DEFAULT_MODELS["lmstudio_llm"]
        llm_base_url = DEFAULT_BASE_URLS["lmstudio"]
        llm_api_key = "lm-studio"
    elif preset == "anthropic":
        # Prefer Groq/OpenAI Whisper if key is present, otherwise local-whisper
        if e.get("GROQ_API_KEY"):
            stt_provider = "groq"
            stt_model = DEFAULT_MODELS["groq_stt"]
            stt_base_url = DEFAULT_BASE_URLS["groq"]
            stt_api_key = e["GROQ_API_KEY"].strip()
        elif e.get("OPENAI_API_KEY"):
            stt_provider = "openai"
            stt_model = DEFAULT_MODELS["openai_stt"]
            stt_base_url = DEFAULT_BASE_URLS["openai"]
            stt_api_key = e["OPENAI_API_KEY"].strip()
        else:
            stt_provider = "local-whisper"
            stt_model = DEFAULT_MODELS["local_whisper"]
        llm_provider = "anthropic"
        llm_model = DEFAULT_MODELS["anthropic_llm"]
        llm_base_url = DEFAULT_BASE_URLS["anthropic"]
        llm_api_key = _first_non_empty(e.get("ANTHROPIC_API_KEY"))
    elif preset == "openrouter":
        stt_provider = "local-whisper"
        stt_model = DEFAULT_MODELS["local_whisper"]
        llm_provider = "openai-compatible"
        llm_model = DEFAULT_MODELS["openrouter_llm"]
        llm_base_url = DEFAULT_BASE_URLS["openrouter"]
        llm_api_key = _first_non_empty(e.get("OPENROUTER_API_KEY"))
    else:
        # Custom / openai-compatible
        stt_provider = _first_non_empty(e.get("STT_PROVIDER"), "local-whisper").lower()
        llm_provider = _first_non_empty(e.get("LLM_PROVIDER"), "openai-compatible").lower()
        stt_model = DEFAULT_MODELS["local_whisper"] if stt_provider == "local-whisper" else DEFAULT_MODELS["openai_stt"]
        llm_model = DEFAULT_MODELS["openai_llm"]
        llm_base_url = _first_non_empty(e.get("LLM_BASE_URL"), DEFAULT_BASE_URLS["openai"])
        llm_api_key = _first_non_empty(e.get("LLM_API_KEY"), e.get("OPENAI_API_KEY"), "local")

    # Apply explicit env & CLI overrides
    stt_provider = _first_non_empty(cli_stt, e.get("STT_PROVIDER"), stt_provider).lower()
    llm_provider = _first_non_empty(cli_llm, e.get("LLM_PROVIDER"), llm_provider).lower()

    if cli_no_summary:
        llm_provider = "none"

    stt_model = _first_non_empty(e.get("STT_MODEL"), stt_model)
    llm_model = _first_non_empty(cli_model, e.get("LLM_MODEL"), e.get("GEMINI_MODEL") if llm_provider == "gemini" else None, llm_model)

    # Resolve STT base URL & key by provider
    if stt_provider == "openai":
        stt_base_url = _first_non_empty(e.get("STT_BASE_URL"), stt_base_url, DEFAULT_BASE_URLS["openai"])
        stt_api_key = _first_non_empty(e.get("STT_API_KEY"), e.get("OPENAI_API_KEY"), stt_api_key)
        if stt_model == DEFAULT_MODELS["local_whisper"]:
            stt_model = DEFAULT_MODELS["openai_stt"]
    elif stt_provider == "groq":
        stt_base_url = _first_non_empty(e.get("STT_BASE_URL"), stt_base_url, DEFAULT_BASE_URLS["groq"])
        stt_api_key = _first_non_empty(e.get("STT_API_KEY"), e.get("GROQ_API_KEY"), stt_api_key)
        if stt_model in (DEFAULT_MODELS["local_whisper"], DEFAULT_MODELS["openai_stt"]):
            stt_model = DEFAULT_MODELS["groq_stt"]
    elif stt_provider == "openai-compatible":
        stt_base_url = _first_non_empty(e.get("STT_BASE_URL"), cli_base_url, e.get("LLM_BASE_URL"), stt_base_url)
        stt_api_key = _first_non_empty(e.get("STT_API_KEY"), e.get("LLM_API_KEY"), e.get("OPENAI_API_KEY"), "local")
    elif stt_provider == "gemini":
        stt_api_key = _first_non_empty(e.get("GEMINI_API_KEY"), stt_api_key)
        stt_model = _first_non_empty(cli_model, e.get("GEMINI_MODEL"), stt_model, DEFAULT_MODELS["gemini"])

    # Resolve LLM base URL & key by provider
    if llm_provider == "openai-compatible":
        llm_base_url = _first_non_empty(cli_base_url, e.get("LLM_BASE_URL"), llm_base_url, DEFAULT_BASE_URLS["openai"]).rstrip("/")
        llm_api_key = _first_non_empty(
            e.get("LLM_API_KEY"),
            e.get("OPENAI_API_KEY") if "openai.com" in llm_base_url else None,
            e.get("GROQ_API_KEY") if "groq.com" in llm_base_url else None,
            e.get("OPENROUTER_API_KEY") if "openrouter.ai" in llm_base_url else None,
            llm_api_key,
            "local",
        )
    elif llm_provider == "anthropic":
        llm_base_url = _first_non_empty(cli_base_url, e.get("LLM_BASE_URL"), DEFAULT_BASE_URLS["anthropic"]).rstrip("/")
        llm_api_key = _first_non_empty(e.get("ANTHROPIC_API_KEY"), e.get("LLM_API_KEY"), llm_api_key)
    elif llm_provider == "gemini":
        llm_api_key = _first_non_empty(e.get("GEMINI_API_KEY"), llm_api_key)
        llm_model = _first_non_empty(cli_model, e.get("LLM_MODEL"), e.get("GEMINI_MODEL"), DEFAULT_MODELS["gemini"])

    return ProviderConfig(
        preset=preset,
        stt_provider=stt_provider,
        stt_model=stt_model,
        stt_api_key=stt_api_key,
        stt_base_url=stt_base_url.rstrip("/"),
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url.rstrip("/"),
        no_summary=cli_no_summary or llm_provider == "none",
    )


def validate_config(config: ProviderConfig) -> None:
    """Validates that required API keys/URLs are present before starting downloads."""
    if config.stt_provider == "gemini" and not config.stt_api_key:
        raise ValueError("GEMINI_API_KEY is missing. Set it in .env or run: python3 podcast_sync.py --setup")
    if config.stt_provider == "openai" and not config.stt_api_key:
        raise ValueError("OPENAI_API_KEY (or STT_API_KEY) is missing. Run: python3 podcast_sync.py --setup")
    if config.stt_provider == "groq" and not config.stt_api_key:
        raise ValueError("GROQ_API_KEY (or STT_API_KEY) is missing. Run: python3 podcast_sync.py --setup")
    if config.stt_provider == "openai-compatible" and not config.stt_base_url:
        raise ValueError("STT_BASE_URL is required when STT_PROVIDER=openai-compatible.")

    if config.llm_provider == "anthropic" and not config.llm_api_key:
        raise ValueError("ANTHROPIC_API_KEY is missing. Set it in .env or run: python3 podcast_sync.py --setup")
    if config.llm_provider == "gemini" and not config.llm_api_key:
        raise ValueError("GEMINI_API_KEY is missing. Set it in .env or run: python3 podcast_sync.py --setup")
    if config.llm_provider == "openai-compatible" and not config.llm_base_url:
        raise ValueError("LLM_BASE_URL is required when LLM_PROVIDER=openai-compatible.")


def _build_native_gemini_prompt(episode: dict[str, Any], host_name: str, no_summary: bool) -> str:
    guest_hint = (
        f"Guest: {episode['guest']}"
        if episode.get("guest")
        else "Guests: Determine from conversation and introductions"
    )
    if no_summary:
        return f"""You are an expert audio transcription system.
You are transcribing an episode of the podcast "{episode['podcast_title']}".

Episode Title: {episode['title']}
Episode Date: {episode['full_date']}
Host: {host_name}
{guest_hint}

Instructions:
1. Accurately transcribe all spoken dialogue verbatim.
2. Accurately identify and label speakers by their real names (e.g. "**{host_name}**" and "**[Guest Name]**").
3. Include timestamps in `[MM:SS]` or `[HH:MM:SS]` format at each speaker turn or shift in conversation.

Output Format strictly as Markdown:
## Transcript

**[Speaker Name]** [00:00]: <Dialogue>
"""

    return f"""You are an expert audio transcription system.
You are transcribing an episode of the podcast "{episode['podcast_title']}".

Episode Title: {episode['title']}
Episode Date: {episode['full_date']}
Host: {host_name}
{guest_hint}

Episode Description / Show Notes:
{episode['description']}

Instructions:
1. Accurately transcribe all spoken dialogue verbatim.
2. Accurately identify and label speakers by their real names (e.g. "**{host_name}**" and "**[Guest Name]**").
   - Use introductions, voice cues, and context to identify who is speaking.
   - Do NOT use generic tags like "Speaker 1" or "Host" when the name is known.
3. Include timestamps in `[MM:SS]` or `[HH:MM:SS]` format at each speaker turn or shift in conversation.
4. Produce a concise 2-3 sentence episode summary.
5. List 3-5 bulleted key topics or takeaways.

Output Format strictly as Markdown:
## Summary
<2-3 sentences summarizing the episode>

## Key Topics
- <Key topic 1>
- <Key topic 2>
- <Key topic 3>

---

## Transcript

**[Speaker Name]** [00:00]: <Dialogue>
**[Speaker Name]** [00:15]: <Dialogue>
"""


def _build_stage2_prompt(raw_transcript: str, episode: dict[str, Any], host_name: str) -> str:
    guest_hint = (
        f"Guest: {episode['guest']}"
        if episode.get("guest")
        else "Guests: Determine from conversation and introductions if mentioned"
    )
    return f"""You are an expert podcast editor.
Below is a raw timestamped transcript for an episode of "{episode['podcast_title']}".

Episode Title: {episode['title']}
Episode Date: {episode['full_date']}
Host: {host_name}
{guest_hint}

Episode Description / Show Notes:
{episode['description']}

Instructions:
1. Write a concise 2-3 sentence summary of the episode.
2. List 3-5 bulleted key topics or takeaways.
3. Clean up obvious transcription punctuation errors in the transcript while keeping the spoken words faithful, preserving timestamps, and labelling speaker turns with real names (`**{host_name}**`, `**[Guest Name]**`) where clear from context.

Output Format strictly as Markdown:
## Summary
<2-3 sentences summarizing the episode>

## Key Topics
- <Key topic 1>
- <Key topic 2>
- <Key topic 3>

---

## Transcript

{raw_transcript}
"""


def transcribe_gemini_native(
    config: ProviderConfig, audio_path: Path, episode: dict[str, Any], host_name: str
) -> str:
    """Single-stage transcription + speaker labelling + summary via Gemini File API."""
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed. Run: pip install google-genai") from exc

    client = genai.Client(api_key=config.stt_api_key)
    logger.info(f"Uploading {audio_path.name} to Gemini File API...")
    uploaded_file = client.files.upload(file=str(audio_path))
    logger.info(f"Uploaded file ID: {uploaded_file.name}, initial state: {uploaded_file.state}")

    while uploaded_file.state.name == "PROCESSING":
        logger.info("Waiting for audio processing in Gemini...")
        time.sleep(3)
        uploaded_file = client.files.get(name=uploaded_file.name)

    if uploaded_file.state.name != "ACTIVE":
        raise RuntimeError(f"File upload failed with state: {uploaded_file.state.name}")

    prompt = _build_native_gemini_prompt(episode, host_name, config.no_summary)
    model_name = config.stt_model or DEFAULT_MODELS["gemini"]
    logger.info(f"Transcribing with {model_name} (native audio)...")

    try:
        response = None
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[uploaded_file, prompt],
                )
                break
            except Exception as e:
                if ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)) and attempt < max_retries:
                    wait_sec = 30 * attempt
                    logger.warning(f"Rate limited (429) on attempt {attempt}. Waiting {wait_sec}s before retry...")
                    time.sleep(wait_sec)
                    continue
                raise

        transcript_content = ""
        if response and response.text:
            transcript_content = response.text.strip()
        elif response and response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
            parts = [p.text for p in response.candidates[0].content.parts if hasattr(p, "text") and p.text]
            transcript_content = "\n".join(parts).strip()

        if not transcript_content:
            raise RuntimeError(f"Gemini returned an empty transcript for {episode['title']}!")
    finally:
        try:
            client.files.delete(name=uploaded_file.name)
            logger.info("Cleaned up audio file from Gemini cloud storage.")
        except Exception as e:
            logger.warning(f"Could not delete remote file {uploaded_file.name}: {e}")

    return transcript_content


def _split_audio_with_ffmpeg(audio_path: Path, out_dir: Path, chunk_seconds: int = CHUNK_SECONDS) -> list[Path]:
    """Splits a large audio file into compressed MP3 chunks using ffmpeg."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            f"Audio file '{audio_path.name}' exceeds the 25 MB Whisper API limit and 'ffmpeg' is not installed. "
            "Install ffmpeg (e.g. 'brew install ffmpeg' on macOS or 'sudo apt install ffmpeg' on Linux), "
            "or switch to --provider gemini or --stt-provider local-whisper."
        )

    pattern = str(out_dir / "chunk_%03d.mp3")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        pattern,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg chunking failed: {res.stderr.strip()}")

    chunks = sorted(out_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise RuntimeError("ffmpeg produced no audio chunks.")
    return chunks


def _post_whisper_chunk(config: ProviderConfig, chunk_path: Path) -> dict[str, Any]:
    """Sends a single audio file to an OpenAI-compatible /audio/transcriptions endpoint."""
    url = f"{config.stt_base_url}/audio/transcriptions"
    headers = {}
    if config.stt_api_key:
        headers["Authorization"] = f"Bearer {config.stt_api_key}"

    data = {
        "model": config.stt_model,
        "response_format": "verbose_json",
    }

    for attempt in range(1, 4):
        with chunk_path.open("rb") as f:
            files = {"file": (chunk_path.name, f, "audio/mpeg")}
            resp = requests.post(url, headers=headers, data=data, files=files, timeout=300)

        if resp.status_code == 429 and attempt < 3:
            wait_sec = 20 * attempt
            logger.warning(f"STT rate limited (429) on attempt {attempt}. Waiting {wait_sec}s...")
            time.sleep(wait_sec)
            continue

        if resp.status_code >= 400:
            raise RuntimeError(f"STT API error ({resp.status_code}) at {url}: {resp.text[:500]}")

        return resp.json()

    raise RuntimeError(f"STT request to {url} failed after retries.")


def transcribe_openai_compatible(config: ProviderConfig, audio_path: Path) -> str:
    """Transcribes audio via OpenAI, Groq, or any OpenAI-compatible Whisper API."""
    logger.info(f"Transcribing with {config.stt_provider} ({config.stt_model})...")
    file_size = audio_path.stat().st_size
    lines: list[str] = []

    if file_size <= OPENAI_MAX_AUDIO_BYTES:
        payload = _post_whisper_chunk(config, audio_path)
        segments = payload.get("segments")
        if segments:
            for seg in segments:
                text = (seg.get("text") or "").strip()
                if text:
                    lines.append(f"{format_timestamp(float(seg.get('start', 0.0)))} {text}")
        else:
            text = (payload.get("text") or "").strip()
            if text:
                lines.append(text)
    else:
        logger.info(f"Audio is {file_size / (1024 * 1024):.1f} MB (>24 MB); splitting into chunks with ffmpeg...")
        with tempfile.TemporaryDirectory(prefix="podcast_chunks_") as tmp:
            chunks = _split_audio_with_ffmpeg(audio_path, Path(tmp))
            offset = 0.0
            for idx, chunk in enumerate(chunks, 1):
                logger.info(f"Transcribing chunk {idx}/{len(chunks)} ({chunk.name})...")
                payload = _post_whisper_chunk(config, chunk)
                segments = payload.get("segments")
                if segments:
                    for seg in segments:
                        text = (seg.get("text") or "").strip()
                        if text:
                            lines.append(f"{format_timestamp(offset + float(seg.get('start', 0.0)))} {text}")
                else:
                    text = (payload.get("text") or "").strip()
                    if text:
                        lines.append(f"{format_timestamp(offset)} {text}")
                duration = payload.get("duration")
                offset += float(duration) if duration else float(CHUNK_SECONDS)

    transcript = "\n".join(lines).strip()
    if not transcript:
        raise RuntimeError(f"STT provider '{config.stt_provider}' returned an empty transcript.")
    return transcript


def transcribe_local_whisper(config: ProviderConfig, audio_path: Path) -> str:
    """Runs 100% local transcription via faster-whisper (optional dependency)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. For local transcription, run:\n"
            "  pip install -r requirements-local.txt"
        ) from exc

    model_size = config.stt_model or DEFAULT_MODELS["local_whisper"]
    logger.info(f"Running local faster-whisper model '{model_size}' on {audio_path.name}...")
    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, _info = model.transcribe(str(audio_path), vad_filter=True)

    lines = []
    for seg in segments:
        text = (seg.text or "").strip()
        if text:
            lines.append(f"{format_timestamp(seg.start)} {text}")

    transcript = "\n".join(lines).strip()
    if not transcript:
        raise RuntimeError("Local faster-whisper returned an empty transcript.")
    return transcript


def format_with_openai_compatible(
    config: ProviderConfig, raw_transcript: str, episode: dict[str, Any], host_name: str
) -> str:
    """Formats summary, key topics, and transcript via any OpenAI-compatible chat endpoint."""
    url = f"{config.llm_base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.llm_api_key:
        headers["Authorization"] = f"Bearer {config.llm_api_key}"

    prompt = _build_stage2_prompt(raw_transcript, episode, host_name)
    body = {
        "model": config.llm_model,
        "messages": [
            {"role": "system", "content": "You are an expert podcast transcription editor and summariser."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }

    logger.info(f"Formatting transcript with {config.llm_model} ({config.llm_base_url})...")
    for attempt in range(1, 4):
        resp = requests.post(url, headers=headers, json=body, timeout=300)
        if resp.status_code == 429 and attempt < 3:
            wait_sec = 20 * attempt
            logger.warning(f"LLM rate limited (429) on attempt {attempt}. Waiting {wait_sec}s...")
            time.sleep(wait_sec)
            continue
        if resp.status_code >= 400:
            raise RuntimeError(f"LLM API error ({resp.status_code}) at {url}: {resp.text[:500]}")

        data = resp.json()
        choices = data.get("choices") or []
        content = (choices[0].get("message", {}).get("content") or "").strip() if choices else ""
        if not content:
            raise RuntimeError(f"LLM at {url} returned an empty response.")
        return content

    raise RuntimeError(f"LLM request to {url} failed after retries.")


def format_with_anthropic(
    config: ProviderConfig, raw_transcript: str, episode: dict[str, Any], host_name: str
) -> str:
    """Formats summary, key topics, and transcript via Anthropic Messages API."""
    url = f"{config.llm_base_url}/messages"
    headers = {
        "Content-Type": "application/json",
        "x-api-key": config.llm_api_key,
        "anthropic-version": "2023-06-01",
    }
    prompt = _build_stage2_prompt(raw_transcript, episode, host_name)
    body = {
        "model": config.llm_model,
        "max_tokens": 8192,
        "messages": [{"role": "user", "content": prompt}],
    }

    logger.info(f"Formatting transcript with Anthropic ({config.llm_model})...")
    for attempt in range(1, 4):
        resp = requests.post(url, headers=headers, json=body, timeout=300)
        if resp.status_code == 429 and attempt < 3:
            wait_sec = 20 * attempt
            logger.warning(f"Anthropic rate limited (429) on attempt {attempt}. Waiting {wait_sec}s...")
            time.sleep(wait_sec)
            continue
        if resp.status_code >= 400:
            raise RuntimeError(f"Anthropic API error ({resp.status_code}): {resp.text[:500]}")

        data = resp.json()
        blocks = data.get("content") or []
        parts = [b.get("text", "") for b in blocks if b.get("type") == "text" and b.get("text")]
        content = "\n".join(parts).strip()
        if not content:
            raise RuntimeError("Anthropic returned an empty response.")
        return content

    raise RuntimeError("Anthropic request failed after retries.")


def format_with_gemini_text(
    config: ProviderConfig, raw_transcript: str, episode: dict[str, Any], host_name: str
) -> str:
    """Formats a locally transcribed episode using Gemini text generation."""
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed. Run: pip install google-genai") from exc

    client = genai.Client(api_key=config.llm_api_key)
    prompt = _build_stage2_prompt(raw_transcript, episode, host_name)
    logger.info(f"Formatting transcript with Gemini ({config.llm_model})...")
    response = client.models.generate_content(model=config.llm_model, contents=prompt)
    text = (response.text or "").strip() if response else ""
    if not text:
        raise RuntimeError("Gemini text formatting returned an empty response.")
    return text


def process_episode(
    config: ProviderConfig, audio_path: Path, episode: dict[str, Any], host_name: str
) -> str:
    """Runs either the single-stage Gemini fast path or the two-stage STT -> LLM pipeline."""
    if config.is_gemini_native:
        return transcribe_gemini_native(config, audio_path, episode, host_name)

    # Stage 1: Speech-to-Text
    if config.stt_provider in ("openai", "groq", "openai-compatible"):
        raw_transcript = transcribe_openai_compatible(config, audio_path)
    elif config.stt_provider == "local-whisper":
        raw_transcript = transcribe_local_whisper(config, audio_path)
    else:
        raise ValueError(f"Unsupported STT provider: {config.stt_provider}")

    # Stage 2: Summary & formatting (or raw output)
    if config.no_summary or config.llm_provider == "none":
        return f"## Transcript\n\n{raw_transcript}"
    if config.llm_provider == "openai-compatible":
        return format_with_openai_compatible(config, raw_transcript, episode, host_name)
    if config.llm_provider == "anthropic":
        return format_with_anthropic(config, raw_transcript, episode, host_name)
    if config.llm_provider == "gemini":
        return format_with_gemini_text(config, raw_transcript, episode, host_name)

    raise ValueError(f"Unsupported LLM provider: {config.llm_provider}")


def test_provider_connection(config: ProviderConfig) -> tuple[bool, str]:
    """Performs a lightweight connectivity/auth check for --setup."""
    try:
        if config.stt_provider == "gemini" or config.llm_provider == "gemini":
            from google import genai

            client = genai.Client(api_key=config.stt_api_key or config.llm_api_key)
            # Lightweight list check
            next(iter(client.models.list()), None)
            return True, "Gemini API key verified."

        if config.llm_provider == "openai-compatible":
            headers = {"Authorization": f"Bearer {config.llm_api_key}"} if config.llm_api_key else {}
            resp = requests.get(f"{config.llm_base_url}/models", headers=headers, timeout=10)
            if resp.status_code < 400:
                return True, f"Connected to {config.llm_base_url} successfully."
            return False, f"Endpoint returned HTTP {resp.status_code}: {resp.text[:200]}"

        if config.llm_provider == "anthropic":
            headers = {
                "x-api-key": config.llm_api_key,
                "anthropic-version": "2023-06-01",
            }
            resp = requests.get(f"{config.llm_base_url}/models", headers=headers, timeout=10)
            if resp.status_code < 400:
                return True, "Anthropic API key verified."
            return False, f"Anthropic returned HTTP {resp.status_code}: {resp.text[:200]}"

        if config.stt_provider == "local-whisper" and config.llm_provider == "none":
            try:
                import faster_whisper  # noqa: F401
                return True, "Local faster-whisper is installed and ready."
            except ImportError:
                return False, "faster-whisper is not installed yet. Run: pip install -r requirements-local.txt"

        return True, "Configuration looks valid."
    except Exception as exc:
        return False, f"Connection check failed: {exc}"
