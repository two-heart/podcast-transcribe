#!/usr/bin/env python3

import argparse
import os
import re
from pathlib import Path
from typing import Optional

from transcription_engine import (
    canonical_audio_name,
    DEFAULT_EXTS,
    DEFAULT_TRANSCRIBE_FORMAT,
    DEFAULT_TRANSCRIBE_MODEL,
    FORMAT_CHOICES,
    preflight_transcription_environment,
    resolve_input_dir,
    run_transcribe,
)


def _download_file(url: str, folder: Path) -> tuple[Path, bool]:
    import requests
    from urllib.parse import urlparse

    filename = canonical_audio_name(url)
    filepath = folder / filename
    if filepath.exists():
        print(f"    Already downloaded: {filepath.name}")
        return filepath, False

    legacy_path = folder / Path(urlparse(url).path).name
    if legacy_path != filepath and legacy_path.exists():
        legacy_path.rename(filepath)
        print(f"    Renamed legacy download: {legacy_path.name} -> {filepath.name}")
        return filepath, False

    print(f"    Downloading: {filename}")
    response = requests.get(url, stream=True, timeout=20)
    response.raise_for_status()
    with open(filepath, "wb") as output_file:
        for chunk in response.iter_content(chunk_size=8192):
            output_file.write(chunk)
    return filepath, True


def _default_download_dir(keyword: Optional[str]) -> Path:
    if not keyword:
        return Path("episodes_downloads")

    safe_keyword = re.sub(r"[\\/]+", "-", keyword).strip()
    safe_keyword = re.sub(r"\s+", " ", safe_keyword)
    return Path(f"episodes_{safe_keyword or 'downloads'}")


def download_from_rss(rss_url: str, keyword: Optional[str], dest_dir: Optional[Path]) -> Path:
    import feedparser
    import requests

    if not dest_dir:
        dest_dir = _default_download_dir(keyword)
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching feed: {rss_url}")
    response = requests.get(rss_url, timeout=15)
    response.raise_for_status()
    feed = feedparser.parse(response.text)

    total = 0
    matched = 0
    downloaded = 0

    for entry in feed.entries:
        total += 1
        title = getattr(entry, "title", "").strip()
        if keyword and keyword.lower() not in title.lower():
            continue
        matched += 1
        for enclosure in getattr(entry, "enclosures", []) or []:
            href = enclosure.get("href")
            if href:
                _, was_downloaded = _download_file(href, dest_dir)
                if was_downloaded:
                    downloaded += 1

    print(
        f"Feed items: {total}, matched by keyword: {matched}, "
        f"enclosures downloaded: {downloaded}"
    )
    return dest_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download podcast episodes from RSS and transcribe them with OpenAI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_download = sub.add_parser("download", help="Download audio enclosures from an RSS feed")
    p_download.add_argument(
        "--rss",
        required=False,
        default=os.environ.get("PODCAST_RSS", "https://ctfradi.ooo/episodes.mp3.rss"),
        help="RSS feed URL",
    )
    p_download.add_argument(
        "--keyword",
        default=os.environ.get("PODCAST_KEYWORD"),
        help="Filter items by keyword in title",
    )
    p_download.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Destination directory (default: episodes_<keyword> or episodes_downloads)",
    )

    p_transcribe = sub.add_parser("transcribe", help="Transcribe audio files in a folder")
    p_transcribe.add_argument(
        "input",
        nargs="?",
        default=None,
        help=(
            "Folder containing episodes (default: use the only matching "
            "'episodes_*' or legacy 'epispodes_*' folder, otherwise current dir)"
        ),
    )
    p_transcribe.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output folder for transcripts (default: <input>/transcripts)",
    )
    p_transcribe.add_argument(
        "-m",
        "--model",
        default=DEFAULT_TRANSCRIBE_MODEL,
        help="OpenAI model to use",
    )
    p_transcribe.add_argument(
        "-f",
        "--format",
        default=DEFAULT_TRANSCRIBE_FORMAT,
        choices=FORMAT_CHOICES,
        help="Output format; 'transcript' renders speaker turns with time codes",
    )
    p_transcribe.add_argument(
        "-l",
        "--language",
        default=os.environ.get("OPENAI_TRANSCRIBE_LANG"),
        help="Optional language hint like 'en' or 'de'",
    )
    p_transcribe.add_argument(
        "--exts",
        default=DEFAULT_EXTS,
        help="Comma-separated list of audio extensions to include",
    )
    p_transcribe.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe even if an output file exists",
    )

    p_run = sub.add_parser("run", help="Download then transcribe in one go")
    p_run.add_argument(
        "--rss",
        required=False,
        default=os.environ.get("PODCAST_RSS", "https://ctfradi.ooo/episodes.mp3.rss"),
        help="RSS feed URL",
    )
    p_run.add_argument(
        "--keyword",
        default=os.environ.get("PODCAST_KEYWORD"),
        help="Filter items by keyword in title",
    )
    p_run.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Destination directory for downloads",
    )
    p_run.add_argument(
        "-m",
        "--model",
        default=DEFAULT_TRANSCRIBE_MODEL,
        help="OpenAI model to use",
    )
    p_run.add_argument(
        "-f",
        "--format",
        default=DEFAULT_TRANSCRIBE_FORMAT,
        choices=FORMAT_CHOICES,
        help="Output format; 'transcript' renders speaker turns with time codes",
    )
    p_run.add_argument(
        "-l",
        "--language",
        default=os.environ.get("OPENAI_TRANSCRIBE_LANG"),
        help="Optional language hint like 'en' or 'de'",
    )
    p_run.add_argument(
        "--exts",
        default=DEFAULT_EXTS,
        help="Comma-separated list of audio extensions to include",
    )
    p_run.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe even if an output file exists",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.cmd == "download":
        dest = download_from_rss(args.rss, args.keyword, args.outdir)
        print(f"Saved downloads under: {dest}")
        return

    include_exts = [ext.strip().lstrip(".") for ext in args.exts.split(",") if ext.strip()]

    if args.cmd == "transcribe":
        preflight_transcription_environment()
        input_dir = resolve_input_dir(args.input)
        if not input_dir.exists() or not input_dir.is_dir():
            raise SystemExit(f"Input folder not found or not a directory: {input_dir}")
        run_transcribe(
            input_dir,
            output_dir=args.output,
            model=args.model,
            fmt=args.format,
            language=args.language,
            include_exts=include_exts,
            force=args.force,
        )
        return

    if args.cmd == "run":
        preflight_transcription_environment()
        dest = download_from_rss(args.rss, args.keyword, args.outdir)
        run_transcribe(
            dest,
            output_dir=dest / "transcripts",
            model=args.model,
            fmt=args.format,
            language=args.language,
            include_exts=include_exts,
            force=args.force,
        )
        return


if __name__ == "__main__":
    main()
