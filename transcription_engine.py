#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import os
import random
import re
import shutil
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlparse


DEFAULT_TRANSCRIBE_MODEL = os.environ.get(
    "OPENAI_TRANSCRIBE_MODEL",
    "gpt-4o-transcribe-diarize",
)
DEFAULT_TRANSCRIBE_FORMAT = os.environ.get(
    "OPENAI_TRANSCRIBE_FORMAT",
    "transcript",
)
DEFAULT_EXTS = "mp3,m4a,wav,flac,mp4,mpeg,ogg,webm"
FORMAT_CHOICES = (
    "transcript",
    "text",
    "json",
    "diarized_json",
    "srt",
    "vtt",
    "verbose_json",
)
EPISODE_DIR_PATTERNS = ("episodes_*/", "epispodes_*/")


@dataclass
class TranscriptSegment:
    text: str
    start: Optional[float]
    end: Optional[float]
    speaker: Optional[str] = None


def canonical_audio_name(name_or_url: str) -> str:
    candidate = Path(unquote(urlparse(name_or_url).path)).name
    decoded_candidate = unquote(candidate)
    if decoded_candidate.startswith(("http://", "https://")):
        nested_name = Path(unquote(urlparse(decoded_candidate).path)).name
        if nested_name:
            return nested_name
    return candidate or "file"


def find_audio_files(folder: Path, exts: Iterable[str]) -> List[Path]:
    normalized_exts = {f".{ext.strip().lstrip('.').lower()}" for ext in exts if ext.strip()}
    files = sorted(
        file_path
        for file_path in folder.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in normalized_exts
    )

    filtered: List[Path] = []
    for file_path in files:
        canonical_name = canonical_audio_name(file_path.name)
        canonical_path = file_path.with_name(canonical_name)
        if canonical_path != file_path and canonical_path.exists():
            continue
        filtered.append(file_path)

    return filtered


def resolve_input_dir(input_path: Optional[str]) -> Path:
    if input_path is not None:
        return Path(input_path)

    candidates: list[Path] = []
    seen: set[Path] = set()

    for pattern in EPISODE_DIR_PATTERNS:
        for candidate in sorted(Path.cwd().glob(pattern)):
            if candidate not in seen:
                candidates.append(candidate)
                seen.add(candidate)

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        options = "\n".join(f"  - {candidate}" for candidate in candidates)
        raise SystemExit(
            "Multiple episode folders found. Pass one explicitly instead of relying on "
            f"autodetect:\n{options}"
        )

    return Path.cwd()


def _serialize_result_to_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        text = result.get("text")
        return text if isinstance(text, str) else json.dumps(result, ensure_ascii=False)
    return getattr(result, "text", str(result))


def _result_to_obj(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return result

    dump = getattr(result, "model_dump", None)
    if callable(dump):
        try:
            dumped = dump()
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass

    if isinstance(result, (str, bytes)):
        try:
            loaded = json.loads(result)
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            pass
        return {
            "text": result if isinstance(result, str) else result.decode("utf-8", errors="ignore")
        }

    to_json = getattr(result, "json", None)
    if callable(to_json):
        try:
            dumped = json.loads(to_json())
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass

    if hasattr(result, "__dict__"):
        try:
            maybe_dict = dict(result.__dict__)
            if isinstance(maybe_dict, dict):
                return maybe_dict
        except Exception:
            pass

    return {"text": _serialize_result_to_text(result)}


def _load_json_mapping(value: Any) -> Optional[dict[str, Any]]:
    if isinstance(value, dict):
        return value

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")

    if isinstance(value, str):
        try:
            loaded = json.loads(value)
        except Exception:
            return None
        return loaded if isinstance(loaded, dict) else None

    return None


def _extract_raw_json_payload(response: Any) -> dict[str, Any]:
    producers: list[Any] = []

    for attr_name in ("json", "text", "read"):
        attr = getattr(response, attr_name, None)
        if attr is not None:
            producers.append(attr)

    for attr_name in ("http_response", "response"):
        raw = getattr(response, attr_name, None)
        if raw is None:
            continue
        for raw_attr_name in ("json", "text", "read", "content"):
            attr = getattr(raw, raw_attr_name, None)
            if attr is not None:
                producers.append(attr)

    for producer in producers:
        try:
            value = producer() if callable(producer) else producer
        except Exception:
            continue

        payload = _load_json_mapping(value)
        if payload is not None:
            return payload

    parse = getattr(response, "parse", None)
    if callable(parse):
        try:
            parsed = parse()
        except Exception:
            parsed = None
        if parsed is not None:
            payload = _result_to_obj(parsed)
            if isinstance(payload, dict):
                return payload

    payload = _result_to_obj(response)
    if isinstance(payload, dict):
        return payload

    raise RuntimeError("Unable to parse JSON payload from raw transcription response")


def _is_diarize_model(model: str) -> bool:
    return "diarize" in (model or "").lower()


def _is_whisper_model(model: str) -> bool:
    return (model or "").lower().startswith("whisper")


def _get_audio_duration_sec(audio_path: Path) -> float:
    try:
        from pydub import AudioSegment
    except Exception:
        return 0.0

    try:
        audio = AudioSegment.from_file(audio_path)
        return float(len(audio)) / 1000.0
    except Exception:
        return 0.0


def preflight_transcription_environment() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Please set OPENAI_API_KEY in your environment")

    missing_tools = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing_tools:
        missing = ", ".join(missing_tools)
        raise SystemExit(
            f"Missing required audio tool(s): {missing}. "
            "Install ffmpeg so both ffmpeg and ffprobe are available on your PATH."
        )


def _can_use_full_file(audio_path: Path, *, model: str) -> bool:
    max_payload_bytes = int(os.environ.get("OPENAI_MAX_AUDIO_BYTES", str(24 * 1024 * 1024)))
    if audio_path.stat().st_size > max_payload_bytes:
        return False

    if _is_diarize_model(model):
        diarize_max_sec = int(os.environ.get("DIARIZE_MAX_SEC", "1400"))
        duration_sec = _get_audio_duration_sec(audio_path)
        if duration_sec > diarize_max_sec > 0:
            return False

    return True


def _transcribe_with_retries(
    client,
    *,
    model: str,
    audio_fp,
    response_format: str,
    language: Optional[str],
    chunking_strategy: Optional[str] = "auto",
    timestamp_granularities: Optional[Sequence[str]] = None,
    extra_body: Optional[dict[str, Any]] = None,
    max_retries: int = 3,
    base_delay: float = 2.0,
):
    attempt = 0
    while True:
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "file": audio_fp,
                "response_format": response_format,
                "language": language,
            }
            if chunking_strategy:
                kwargs["chunking_strategy"] = chunking_strategy
            if timestamp_granularities:
                kwargs["timestamp_granularities"] = list(timestamp_granularities)
            if extra_body:
                kwargs["extra_body"] = extra_body

            if response_format == "diarized_json":
                logger = logging.getLogger("openai.resources.audio.transcriptions")
                prior_level = logger.level
                try:
                    logger.setLevel(max(logging.ERROR, prior_level))
                    response = client.audio.transcriptions.with_raw_response.create(**kwargs)
                finally:
                    logger.setLevel(prior_level)
                return _extract_raw_json_payload(response)

            return client.audio.transcriptions.create(**kwargs)
        except Exception as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            sleep_for = base_delay * (2 ** (attempt - 1)) * (0.7 + 0.6 * random.random())
            print(
                f"      Retry {attempt}/{max_retries} after error: {exc}. "
                f"Sleeping {sleep_for:.1f}s"
            )
            time.sleep(sleep_for)


def _transcribe_full_file(
    client,
    audio_path: Path,
    *,
    model: str,
    response_format: str,
    language: Optional[str],
    timestamp_granularities: Optional[Sequence[str]] = None,
):
    with open(audio_path, "rb") as audio_file:
        return _transcribe_with_retries(
            client,
            model=model,
            audio_fp=audio_file,
            response_format=response_format,
            language=language,
            timestamp_granularities=timestamp_granularities,
        )


def _load_audio_and_ranges(audio_path: Path, *, target_ms: int) -> tuple[Any, list[tuple[int, int]]]:
    try:
        from pydub import AudioSegment
        from pydub.silence import detect_nonsilent
    except Exception as exc:
        print(exc)
        raise SystemExit("Missing dependency: install pydub and ffmpeg for chunked transcription") from exc

    audio = AudioSegment.from_file(audio_path)
    silence_thresh = audio.dBFS - 16 if audio.dBFS is not None else -40
    min_silence_len = int(os.environ.get("CHUNK_MIN_SILENCE_MS", "700"))
    keep_silence = int(os.environ.get("CHUNK_KEEP_SILENCE_MS", "250"))
    detected = detect_nonsilent(
        audio,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh,
    )

    if not detected:
        ranges = []
        start_ms = 0
        while start_ms < len(audio):
            end_ms = min(start_ms + target_ms, len(audio))
            ranges.append((start_ms, end_ms))
            start_ms = end_ms
        return audio, ranges

    expanded: list[tuple[int, int]] = []
    for start_ms, end_ms in detected:
        start_ms = max(0, start_ms - keep_silence)
        end_ms = min(len(audio), end_ms + keep_silence)
        if expanded and start_ms <= expanded[-1][1]:
            expanded[-1] = (expanded[-1][0], max(expanded[-1][1], end_ms))
        else:
            expanded.append((start_ms, end_ms))

    def flush_range(
        start_ms: int,
        end_ms: int,
        out: list[tuple[int, int]],
    ) -> None:
        if end_ms - start_ms <= target_ms:
            out.append((start_ms, end_ms))
            return

        cursor = start_ms
        while cursor < end_ms:
            next_end = min(cursor + target_ms, end_ms)
            out.append((cursor, next_end))
            cursor = next_end

    ranges: list[tuple[int, int]] = []
    current_start: Optional[int] = None
    current_end: Optional[int] = None

    for start_ms, end_ms in expanded:
        if current_start is None:
            current_start = start_ms
            current_end = end_ms
            continue

        assert current_end is not None
        if end_ms - current_start <= target_ms:
            current_end = end_ms
            continue

        flush_range(current_start, current_end, ranges)
        current_start = start_ms
        current_end = end_ms

    if current_start is not None and current_end is not None:
        flush_range(current_start, current_end, ranges)

    return audio, ranges


def _export_chunk(
    audio,
    *,
    audio_path: Path,
    start_ms: int,
    end_ms: int,
    chunk_index: int,
) -> tuple[BytesIO, str, int]:
    max_payload_bytes = int(os.environ.get("OPENAI_MAX_AUDIO_BYTES", str(24 * 1024 * 1024)))
    export_bitrate = os.environ.get("CHUNK_EXPORT_BITRATE", "128k")

    segment = audio[start_ms:end_ms]
    attempt_bitrates = [export_bitrate, "96k", "64k"]

    for bitrate in attempt_bitrates:
        bio = BytesIO()
        bio.name = f"{audio_path.stem}.part{chunk_index:03d}.mp3"
        segment.export(bio, format="mp3", bitrate=bitrate)
        size = bio.tell()
        if size <= max_payload_bytes or bitrate == attempt_bitrates[-1]:
            bio.seek(0)
            return bio, bitrate, size

    raise RuntimeError("Failed to export an audio chunk within the payload limit")


def _normalize_seconds(value: Any, *, assume_ms: bool = False) -> Optional[float]:
    if value is None:
        return None

    if isinstance(value, dict):
        for key in ("seconds", "value", "time", "offset", "start", "end"):
            if value.get(key) is not None:
                return _normalize_seconds(value[key], assume_ms=assume_ms)
        return None

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            value = float(stripped)
        except ValueError:
            return None

    if isinstance(value, (int, float)):
        number = float(value)
        if assume_ms or abs(number) >= 10000:
            return number / 1000.0
        return number

    return None


def _extract_time(seg: dict[str, Any], *keys: str) -> Optional[float]:
    for key in keys:
        value = seg.get(key)
        if value is not None:
            return _normalize_seconds(value, assume_ms=key.endswith("_ms"))

    for container_name in ("timestamp", "timestamps", "timing"):
        container = seg.get(container_name)
        if not isinstance(container, dict):
            continue
        for key in keys:
            value = container.get(key)
            if value is not None:
                return _normalize_seconds(value, assume_ms=key.endswith("_ms"))

    return None


def _extract_speaker(seg: dict[str, Any]) -> Optional[str]:
    raw = seg.get("speaker")
    if isinstance(raw, dict):
        candidate = raw.get("name") or raw.get("label") or raw.get("id")
        if candidate:
            return str(candidate).strip() or None
    if raw is not None:
        candidate = str(raw).strip()
        if candidate:
            return candidate

    for key in ("speaker_id", "speaker_label", "spk", "name"):
        value = seg.get(key)
        if value is None:
            continue
        candidate = str(value).strip()
        if candidate:
            return candidate

    diarization = seg.get("diarization")
    if isinstance(diarization, dict):
        for key in ("speaker", "speaker_id", "id"):
            value = diarization.get(key)
            if value is None:
                continue
            candidate = str(value).strip()
            if candidate:
                return candidate

    return None


def _extract_segment_text(seg: dict[str, Any]) -> str:
    for key in ("text", "caption", "content", "utterance"):
        value = seg.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    words = seg.get("words")
    if isinstance(words, list):
        parts: list[str] = []
        for word in words:
            if isinstance(word, dict):
                token = word.get("word") or word.get("text")
            else:
                token = getattr(word, "word", None) or getattr(word, "text", None)
            if isinstance(token, str) and token.strip():
                parts.append(token.strip())
        if parts:
            return " ".join(parts)

    return ""


def _extract_segments(payload: dict[str, Any], *, offset_sec: float = 0.0) -> list[TranscriptSegment]:
    candidates: list[list[Any]] = []

    for key in ("segments", "speaker_segments", "turns", "paragraphs", "monologues"):
        value = payload.get(key)
        if isinstance(value, list):
            candidates.append(value)

    diarization = payload.get("diarization")
    if isinstance(diarization, dict) and isinstance(diarization.get("segments"), list):
        candidates.append(diarization["segments"])

    for candidate in candidates:
        segments: list[TranscriptSegment] = []
        for item in candidate:
            if not isinstance(item, dict):
                continue

            text = _extract_segment_text(item)
            if not text:
                continue

            start = _extract_time(
                item,
                "start",
                "start_time",
                "start_ms",
                "begin",
                "begin_ms",
                "offset",
                "offset_ms",
                "t0",
            )
            end = _extract_time(
                item,
                "end",
                "end_time",
                "end_ms",
                "finish",
                "finish_ms",
                "t1",
            )

            if start is None or end is None:
                words = item.get("words")
                if isinstance(words, list) and words:
                    first = words[0] if isinstance(words[0], dict) else {}
                    last = words[-1] if isinstance(words[-1], dict) else {}
                    if start is None and isinstance(first, dict):
                        start = _extract_time(first, "start", "start_time")
                    if end is None and isinstance(last, dict):
                        end = _extract_time(last, "end", "end_time")

            segments.append(
                TranscriptSegment(
                    text=text,
                    speaker=_extract_speaker(item),
                    start=(start + offset_sec) if start is not None else None,
                    end=(end + offset_sec) if end is not None else None,
                )
            )

        if segments:
            return segments

    return []


def _segment_to_dict(segment: TranscriptSegment) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "text": segment.text,
        "start": segment.start,
        "end": segment.end,
    }
    if segment.speaker:
        payload["speaker"] = segment.speaker
    return payload


def _aggregate_chunked_payload(
    client,
    audio_path: Path,
    *,
    model: str,
    response_format: str,
    language: Optional[str],
    timestamp_granularities: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    target_ms = int(os.environ.get("CHUNK_MAX_MS", str(20 * 60 * 1000)))
    audio, ranges = _load_audio_and_ranges(audio_path, target_ms=target_ms)

    combined_texts: list[str] = []
    combined_segments: list[TranscriptSegment] = []
    parts_meta: list[dict[str, Any]] = []

    for index, (start_ms, end_ms) in enumerate(ranges, start=1):
        print(f"      part {index}/{len(ranges)}")
        exported, bitrate, size = _export_chunk(
            audio,
            audio_path=audio_path,
            start_ms=start_ms,
            end_ms=end_ms,
            chunk_index=index,
        )
        result = _transcribe_with_retries(
            client,
            model=model,
            audio_fp=exported,
            response_format=response_format,
            language=language,
            timestamp_granularities=timestamp_granularities,
        )
        payload = _result_to_obj(result)
        text = _serialize_result_to_text(result).strip()
        if text:
            combined_texts.append(text)
        combined_segments.extend(_extract_segments(payload, offset_sec=start_ms / 1000.0))
        parts_meta.append(
            {
                "index": index,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": end_ms - start_ms,
                "bitrate": bitrate,
                "bytes": size,
            }
        )

    aggregated: dict[str, Any] = {
        "text": "\n".join(text for text in combined_texts if text),
        "meta": {
            "chunks": len(ranges),
            "parts": parts_meta,
        },
    }
    if combined_segments:
        aggregated["segments"] = [_segment_to_dict(segment) for segment in combined_segments]
    return aggregated


def _transcribe_chunked_text(
    client,
    audio_path: Path,
    *,
    model: str,
    language: Optional[str],
) -> tuple[str, dict[str, Any]]:
    payload = _aggregate_chunked_payload(
        client,
        audio_path,
        model=model,
        response_format="text",
        language=language,
    )
    return payload.get("text", ""), payload.get("meta", {})


def _format_timestamp(value: Optional[float]) -> str:
    if value is None:
        return "??:??:??"

    total_seconds = max(0, int(round(value)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _speaker_display_label(
    speaker: Optional[str],
    speaker_state: dict[str, Any],
) -> Optional[str]:
    if "num_map" not in speaker_state:
        speaker_state["num_map"] = {}
        speaker_state["next_num"] = 1
        speaker_state["unknown_next"] = 1
        speaker_state["last_unknown_key"] = None

    num_map: dict[str, int] = speaker_state["num_map"]
    raw = (speaker or "").strip()
    if not raw:
        if speaker_state["last_unknown_key"] is None:
            speaker_state["last_unknown_key"] = f"unknown:{speaker_state['unknown_next']}"
            speaker_state["unknown_next"] += 1
        key = speaker_state["last_unknown_key"]
        if key not in num_map:
            num_map[key] = speaker_state["next_num"]
            speaker_state["next_num"] += 1
        return f"Speaker {num_map[key]}"

    normalized = raw.lower().strip()
    match = re.fullmatch(r"(speaker|spk|id)[\s_-]*(.+)", normalized)
    if match:
        normalized = match.group(2).strip()

    if any(ch.isalpha() for ch in raw) and not normalized.replace(".", "", 1).isdigit():
        speaker_state["last_unknown_key"] = None
        return raw

    speaker_state["last_unknown_key"] = None
    key = f"id:{normalized or raw}"
    if key not in num_map:
        num_map[key] = speaker_state["next_num"]
        speaker_state["next_num"] += 1
    return f"Speaker {num_map[key]}"


def _merge_transcript_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    if not segments:
        return []

    merge_gap_sec = float(os.environ.get("TRANSCRIPT_MERGE_GAP_SEC", "1.5"))
    ordered = sorted(
        segments,
        key=lambda seg: (
            float("inf") if seg.start is None else seg.start,
            float("inf") if seg.end is None else seg.end,
        ),
    )

    merged: list[TranscriptSegment] = []
    for segment in ordered:
        text = segment.text.strip()
        if not text:
            continue

        if not merged:
            merged.append(segment)
            continue

        prev = merged[-1]
        same_speaker = (prev.speaker or "").strip() == (segment.speaker or "").strip()
        prev_end = prev.end
        next_start = segment.start
        close_enough = (
            prev_end is not None
            and next_start is not None
            and next_start - prev_end <= merge_gap_sec
        )

        if same_speaker and close_enough:
            separator = "" if prev.text.endswith(("-", "—")) else " "
            prev.text = f"{prev.text.rstrip()}{separator}{text}".strip()
            if segment.end is not None:
                prev.end = segment.end
            continue

        merged.append(segment)

    return merged


def render_transcript(payload: dict[str, Any]) -> str:
    segments = _merge_transcript_segments(_extract_segments(payload))
    if not segments:
        return payload.get("text", "").strip()

    speaker_state: dict[str, Any] = {}
    lines: list[str] = []
    for segment in segments:
        speaker_label = _speaker_display_label(segment.speaker, speaker_state)
        start = _format_timestamp(segment.start)
        end = _format_timestamp(segment.end)
        prefix = f"[{start} - {end}]"
        if speaker_label:
            lines.append(f"{prefix} {speaker_label}: {segment.text.strip()}")
        else:
            lines.append(f"{prefix} {segment.text.strip()}")

    return "\n\n".join(lines)


def _structured_json_response(
    client,
    audio_path: Path,
    *,
    model: str,
    fmt: str,
    language: Optional[str],
) -> dict[str, Any]:
    if fmt == "diarized_json":
        if not _is_diarize_model(model):
            raise RuntimeError(
                "The diarized_json format requires a diarization model such as gpt-4o-transcribe-diarize."
            )
        api_format = "diarized_json"
        timestamp_granularities = None
    elif fmt == "verbose_json":
        api_format = "verbose_json"
        timestamp_granularities = ["segment"]
    elif fmt == "json":
        api_format = "diarized_json" if _is_diarize_model(model) else "json"
        timestamp_granularities = None
    elif fmt == "transcript":
        if _is_diarize_model(model):
            api_format = "diarized_json"
            timestamp_granularities = None
        elif _is_whisper_model(model):
            api_format = "verbose_json"
            timestamp_granularities = ["segment"]
        else:
            api_format = "json"
            timestamp_granularities = None
    else:
        raise RuntimeError(f"Unsupported structured format: {fmt}")

    if _can_use_full_file(audio_path, model=model):
        result = _transcribe_full_file(
            client,
            audio_path,
            model=model,
            response_format=api_format,
            language=language,
            timestamp_granularities=timestamp_granularities,
        )
        payload = _result_to_obj(result)
        if "text" not in payload:
            payload["text"] = _serialize_result_to_text(result)
        payload.setdefault("meta", {})
        if api_format != fmt:
            payload["meta"]["source_response_format"] = api_format
        return payload

    if fmt in {"verbose_json"} and not (_is_diarize_model(model) or _is_whisper_model(model)):
        raise RuntimeError(
            "Chunked verbose_json output needs a model that returns segment timestamps. "
            "Use gpt-4o-transcribe-diarize or whisper-1."
        )

    payload = _aggregate_chunked_payload(
        client,
        audio_path,
        model=model,
        response_format=api_format,
        language=language,
        timestamp_granularities=timestamp_granularities,
    )
    payload.setdefault("meta", {})
    if api_format != fmt:
        payload["meta"]["source_response_format"] = api_format
    return payload


def transcribe_audio_file(
    client,
    audio_path: Path,
    *,
    model: str,
    fmt: str,
    language: Optional[str],
) -> str:
    if fmt == "transcript":
        payload = _structured_json_response(
            client,
            audio_path,
            model=model,
            fmt=fmt,
            language=language,
        )
        return render_transcript(payload)

    if fmt == "text":
        if _can_use_full_file(audio_path, model=model):
            result = _transcribe_full_file(
                client,
                audio_path,
                model=model,
                response_format="text",
                language=language,
            )
            return _serialize_result_to_text(result)

        combined_text, _ = _transcribe_chunked_text(
            client,
            audio_path,
            model=model,
            language=language,
        )
        return combined_text

    if fmt in {"json", "diarized_json", "verbose_json"}:
        payload = _structured_json_response(
            client,
            audio_path,
            model=model,
            fmt=fmt,
            language=language,
        )
        return json.dumps(payload, ensure_ascii=False, indent=2)

    if fmt in {"srt", "vtt"}:
        if not _can_use_full_file(audio_path, model=model):
            raise RuntimeError(
                f"The {fmt} format is only supported when the file can be sent in one request. "
                "Use --format transcript for long episodes."
            )
        result = _transcribe_full_file(
            client,
            audio_path,
            model=model,
            response_format=fmt,
            language=language,
        )
        return _serialize_result_to_text(result)

    raise RuntimeError(f"Unsupported output format: {fmt}")


def output_extension(fmt: str) -> str:
    mapping = {
        "transcript": ".txt",
        "text": ".txt",
        "json": ".json",
        "diarized_json": ".json",
        "verbose_json": ".json",
        "srt": ".srt",
        "vtt": ".vtt",
    }
    return mapping.get(fmt, ".txt")


def run_transcribe(
    input_dir: Path,
    *,
    output_dir: Optional[Path],
    model: str,
    fmt: str,
    language: Optional[str],
    include_exts: Sequence[str],
    force: bool,
) -> None:
    preflight_transcription_environment()

    try:
        from openai import OpenAI
    except Exception as exc:
        raise SystemExit("Missing dependency: install with 'pip install openai'") from exc

    output_dir = output_dir or (input_dir / "transcripts")
    output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[Path, Exception]] = []

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    audio_files = find_audio_files(input_dir, include_exts)
    if not audio_files:
        print(f"No audio files with extensions {list(include_exts)} under {input_dir}")
        return

    print(
        f"Transcribing {len(audio_files)} file(s) from {input_dir} → {output_dir} "
        f"using model {model} (format={fmt})"
    )

    out_ext = output_extension(fmt)

    for index, audio_path in enumerate(audio_files, start=1):
        rel = audio_path.relative_to(input_dir)
        out_path = output_dir / rel.with_suffix(out_ext)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and not force:
            print(f"[{index}/{len(audio_files)}] Skip existing: {rel} → {out_path.name}")
            continue

        print(f"[{index}/{len(audio_files)}] Transcribing: {rel}")
        try:
            content = transcribe_audio_file(
                client,
                audio_path,
                model=model,
                fmt=fmt,
                language=language,
            )
            out_path.write_text(content, encoding="utf-8")
            print(f"    ✔ Saved → {out_path}")
        except Exception as exc:
            print(f"    ✖ Failed: {exc}")
            failures.append((audio_path, exc))

    if failures:
        raise SystemExit(
            f"Transcription failed for {len(failures)}/{len(audio_files)} file(s). "
            "See the errors above."
        )
