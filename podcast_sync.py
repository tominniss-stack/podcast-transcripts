#!/usr/bin/env python3
"""
Podcast Transcriber & Obsidian Sync
Automatically ingests podcast RSS feeds, downloads audio episodes,
transcribes and summarises them using your choice of AI provider or local model,
and writes structured Markdown notes directly to your Obsidian vault.
"""
from __future__ import annotations

import argparse
import html
import logging
import os
import re
import subprocess
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from providers import build_provider_config, process_episode, validate_config
from setup_wizard import run_setup_wizard

# Suppress noisy warnings
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("podcast_sync")


def clean_title(title: str) -> str:
    """Removes trailing audio extensions, unescapes HTML, and cleans whitespace."""
    if not title:
        return "Untitled Episode"
    t = html.unescape(title)
    cleaned = re.sub(r"\.(m4a|mp3|wav|ogg|aac)$", "", t, flags=re.IGNORECASE).strip()
    return cleaned


def extract_guest(title: str) -> Optional[str]:
    """Extracts guest name from interview titles."""
    # Matches "Host Interviews... Guest Name" or "Interview with Guest Name"
    m = re.search(r"(?:interviews\.{1,5}|interviews…|interview with)\s*(.+)", title, re.IGNORECASE)
    if not m:
        return None
    guest = m.group(1).lstrip(". ").strip()
    if guest.upper() in ["ANNOUNCEMENT!", "ANNOUNCEMENT"]:
        return None
    # Strip trailing ", again!"
    guest = re.sub(r",\s*again!?$", "", guest, flags=re.IGNORECASE).strip()
    # If "Name on Topic"
    m_topic = re.match(r"^(.+?)\s+on\s+.+$", guest, flags=re.IGNORECASE)
    if m_topic:
        guest = m_topic.group(1).strip()
    return guest if guest else None


def sanitize_filename(name: str) -> str:
    """Sanitizes strings for safe macOS, Linux, Windows, and Obsidian filenames."""
    s = name.replace("/", "-").replace(":", " -")
    s = re.sub(r'[\\\"<>|?*]', "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def parse_single_feed(feed_url: str, max_retries: int = 4):
    """Fetches and parses episodes from a single RSS feed with retries."""
    logger.info(f"Fetching RSS feed from: {feed_url}")
    root = None
    for attempt in range(1, max_retries + 1):
        cmd = ["curl", "-sL", "-A", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", feed_url]
        res = subprocess.run(cmd, capture_output=True, timeout=30)
        if res.returncode == 0 and res.stdout:
            try:
                root = ET.fromstring(res.stdout)
                break
            except ET.ParseError as pe:
                if attempt < max_retries:
                    logger.warning(f"Feed parse error on attempt {attempt} for {feed_url}: {pe}. Retrying in 2s...")
                    time.sleep(2)
                    continue
                raise RuntimeError(f"Failed to parse XML from {feed_url} after {max_retries} attempts: {pe}")
        else:
            if attempt < max_retries:
                logger.warning(f"Curl failed on attempt {attempt} for {feed_url}. Retrying in 2s...")
                time.sleep(2)
                continue
            raise RuntimeError(f"Failed to fetch RSS feed {feed_url}: {res.stderr.decode('utf-8', errors='ignore')}")

    channel = root.find("channel")
    if channel is None:
        raise ValueError("Invalid RSS feed: <channel> element not found.")

    podcast_title = channel.findtext("title", default="Podcast").strip()

    episodes = []
    for item in channel.findall("item"):
        raw_title = item.findtext("title", default="").strip()
        title = clean_title(raw_title)
        pub_date_raw = item.findtext("pubDate", default="")
        description = html.unescape(item.findtext("description", default="").strip())

        try:
            pub_dt = parsedate_to_datetime(pub_date_raw)
        except Exception:
            pub_dt = None

        enclosure = item.find("enclosure")
        audio_url = enclosure.get("url") if enclosure is not None else None
        audio_type = enclosure.get("type", "audio/mpeg") if enclosure is not None else "audio/mpeg"
        audio_length = enclosure.get("length", "0") if enclosure is not None else "0"

        if not audio_url:
            continue

        if pub_dt:
            date_prefix = pub_dt.strftime("%y-%m-%d")
            full_date = pub_dt.strftime("%Y-%m-%d")
        else:
            date_prefix = "00-00-00"
            full_date = "Unknown"

        filename = sanitize_filename(f"{date_prefix} - {title}.md")
        guest = extract_guest(title)

        episodes.append(
            {
                "title": title,
                "raw_title": raw_title,
                "podcast_title": podcast_title,
                "pub_dt": pub_dt,
                "date_prefix": date_prefix,
                "full_date": full_date,
                "description": description,
                "audio_url": audio_url,
                "audio_type": audio_type,
                "audio_length": audio_length,
                "guest": guest,
                "filename": filename,
            }
        )

    return podcast_title, episodes


def parse_feed(feed_input: str):
    """Fetches and parses episodes from one or multiple RSS feed URLs (comma-separated)."""
    urls = [u.strip() for u in feed_input.split(",") if u.strip()]
    all_episodes = []
    podcast_titles = []
    seen_urls = set()

    for url in urls:
        try:
            title, eps = parse_single_feed(url)
            podcast_titles.append(title)
            for ep in eps:
                if ep["audio_url"] not in seen_urls:
                    seen_urls.add(ep["audio_url"])
                    all_episodes.append(ep)
        except Exception as e:
            logger.error(f"Error fetching feed {url}: {e}")

    primary_title = " / ".join(podcast_titles) if podcast_titles else "Podcast"
    return primary_title, all_episodes


def download_audio(audio_url: str, dest_path: Path) -> Path:
    """Downloads audio file using curl with retries, resume support, and validation."""
    logger.info(f"Downloading audio: {audio_url}")
    cmd = [
        "curl",
        "-f",
        "-sL",
        "--retry",
        "5",
        "--retry-delay",
        "5",
        "--retry-all-errors",
        "--retry-connrefused",
        "-C",
        "-",
        "-A",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
        audio_url,
        "-o",
        str(dest_path),
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=600)
    if res.returncode != 0 or not dest_path.exists() or dest_path.stat().st_size < 10000:
        size = dest_path.stat().st_size if dest_path.exists() else 0
        err_msg = res.stderr.decode("utf-8", errors="ignore")
        if dest_path.exists():
            dest_path.unlink()
        raise RuntimeError(f"Failed to download audio (size={size} bytes, exit={res.returncode}): {err_msg}")

    mb = dest_path.stat().st_size / (1024 * 1024)
    logger.info(f"Downloaded {mb:.1f} MB -> {dest_path.name}")
    return dest_path


def format_obsidian_markdown(episode: dict, transcript_body: str, host_name: str) -> str:
    """Formats the final note with YAML frontmatter and Obsidian wiki-links."""
    guest = episode.get("guest")
    guest_yaml = f'\nguest: "[[{guest}]]"' if guest else ""
    guest_tag = "\n  - interview" if guest else ""

    return f"""---
title: "{episode['title']}"
podcast: "{episode['podcast_title']}"
date: {episode['full_date']}
audio_url: "{episode['audio_url']}"
host: "[[{host_name}]]"{guest_yaml}
tags:
  - podcast
  - transcript{guest_tag}
---

# {episode['title']}

{transcript_body}
"""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Podcast Transcriber & Obsidian Sync")
    parser.add_argument("--setup", action="store_true", help="Run interactive setup wizard to configure keys, local models, and paths")
    parser.add_argument("--feed", default=os.environ.get("PODCAST_FEED_URL"), help="Podcast RSS feed URL (comma-separated for multiple)")
    parser.add_argument("--vault", default=os.environ.get("OBSIDIAN_VAULT_PATH"), help="Path to Obsidian vault or output folder")
    parser.add_argument("--folder", default=os.environ.get("TRANSCRIPTS_REL_PATH", "Podcasts/Transcripts"), help="Relative folder in vault")
    parser.add_argument("--host", default=os.environ.get("DEFAULT_HOST_NAME", "Host"), help="Default podcast host name")
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "groq", "ollama", "lmstudio", "local", "anthropic", "openrouter", "custom"],
        default=None,
        help="AI provider preset (overrides AI_PROVIDER in .env)",
    )
    parser.add_argument(
        "--stt-provider",
        choices=["gemini", "openai", "groq", "local-whisper", "openai-compatible"],
        default=None,
        help="Override Stage 1 speech-to-text provider",
    )
    parser.add_argument(
        "--llm-provider",
        choices=["gemini", "openai-compatible", "anthropic", "none"],
        default=None,
        help="Override Stage 2 summary/formatting LLM provider",
    )
    parser.add_argument("--model", type=str, default=None, help="Override LLM (or Gemini) model name")
    parser.add_argument("--base-url", type=str, default=None, help="Override OpenAI-compatible API base URL (e.g. Ollama/LM Studio/OpenRouter)")
    parser.add_argument("--no-summary", action="store_true", help="Skip LLM summary/polish and save raw timestamped transcript only")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of episodes to process")
    parser.add_argument("--episode", type=str, default=None, help="Filter by episode title substring")
    parser.add_argument("--order", choices=["oldest-first", "newest-first"], default="oldest-first", help="Processing order")
    parser.add_argument("--dry-run", action="store_true", help="Preview episodes without downloading or transcribing")
    parser.add_argument("--force", action="store_true", help="Re-transcribe even if file already exists in vault")
    return parser


def main():
    load_dotenv()

    parser = build_arg_parser()
    args = parser.parse_args()

    if args.setup:
        run_setup_wizard()
        return

    if not args.feed:
        logger.error("No RSS feed URL specified. Set PODCAST_FEED_URL in .env, pass --feed, or run: python3 podcast_sync.py --setup")
        sys.exit(1)

    if not args.vault:
        logger.error("No Obsidian vault path specified. Set OBSIDIAN_VAULT_PATH in .env, pass --vault, or run: python3 podcast_sync.py --setup")
        sys.exit(1)

    vault_dir = Path(args.vault).expanduser().resolve()
    target_dir = vault_dir / args.folder
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Target transcripts directory: {target_dir}")

    # Fetch episodes
    podcast_title, episodes = parse_feed(args.feed)
    logger.info(f"Loaded {len(episodes)} episodes from '{podcast_title}'")

    # Order
    epoch = parsedate_to_datetime("Fri, 01 Jan 1970 00:00:00 +0000")
    episodes = sorted(episodes, key=lambda x: x["pub_dt"] or epoch, reverse=(args.order == "newest-first"))

    # Filter by title query if requested
    if args.episode:
        episodes = [ep for ep in episodes if args.episode.lower() in ep["title"].lower()]
        logger.info(f"Filtered to {len(episodes)} episodes matching '{args.episode}'")

    # Determine status of each episode
    pending = []
    for ep in episodes:
        out_file = target_dir / ep["filename"]
        exists = out_file.exists()
        ep["target_file"] = out_file
        ep["already_exists"] = exists
        if not exists or args.force:
            pending.append(ep)

    logger.info(f"Episodes: Total={len(episodes)}, Already Transcribed={len(episodes) - len(pending)}, Pending={len(pending)}")

    if args.dry_run:
        print("\n--- DRY RUN PREVIEW ---")
        for i, ep in enumerate(episodes, 1):
            status = "EXISTS" if ep["already_exists"] and not args.force else "PENDING"
            guest_str = f" [Guest: {ep['guest']}]" if ep["guest"] else ""
            print(f"[{status}] {i:02d}. {ep['filename']}{guest_str}")
        print("-----------------------\n")
        return

    if not pending:
        logger.info("All episodes are already transcribed! Nothing to do.")
        return

    if args.limit:
        pending = pending[: args.limit]
        logger.info(f"Limited processing batch to {len(pending)} episode(s).")

    # Resolve and validate AI provider configuration
    provider_config = build_provider_config(args)
    try:
        validate_config(provider_config)
    except ValueError as err:
        logger.error(str(err))
        sys.exit(1)

    if provider_config.is_gemini_native:
        logger.info(f"AI Pipeline: Gemini native audio ({provider_config.stt_model})")
    else:
        logger.info(
            f"AI Pipeline: STT={provider_config.stt_provider} ({provider_config.stt_model}) -> "
            f"LLM={provider_config.llm_provider} ({provider_config.llm_model or 'none'})"
        )

    temp_dir = Path("temp_audio")
    temp_dir.mkdir(exist_ok=True)

    success_count = 0
    failure_count = 0

    for idx, ep in enumerate(pending, 1):
        logger.info("\n==================================================")
        logger.info(f"[{idx}/{len(pending)}] Processing: {ep['filename']}")
        logger.info(f"Audio URL: {ep['audio_url']}")

        ext_match = re.search(r"\.(m4a|mp3|wav|ogg|aac)(?:\?|$)", ep["audio_url"], re.IGNORECASE)
        ext = ext_match.group(1).lower() if ext_match else "mp3"
        temp_audio_path = temp_dir / f"ep_{idx}_{int(time.time())}.{ext}"

        try:
            download_audio(ep["audio_url"], temp_audio_path)
            transcript_body = process_episode(provider_config, temp_audio_path, ep, args.host)
            full_markdown = format_obsidian_markdown(ep, transcript_body, args.host)

            ep["target_file"].write_text(full_markdown, encoding="utf-8")
            logger.info(f"Saved transcript note to: {ep['target_file']}")
            success_count += 1
            time.sleep(3)
        except Exception as e:
            logger.error(f"Failed to process episode '{ep['title']}': {e}", exc_info=True)
            failure_count += 1
        finally:
            if temp_audio_path.exists():
                temp_audio_path.unlink()

    logger.info("\n==================================================")
    logger.info(f"Sync complete! Successfully transcribed: {success_count}, Failed: {failure_count}")


if __name__ == "__main__":
    main()
