# podcast-transcribe

Small Python scripts for downloading podcast episodes from an RSS feed and sending them to the OpenAI transcription API.

`podcast_cli.py` is the entry point.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You also need:

- `OPENAI_API_KEY` in your environment
- `ffmpeg` available on your `PATH` for normal audio handling and chunking longer files

Example:

```bash
export OPENAI_API_KEY=your_key_here
```

## Usage

Download matching episodes from an RSS feed and transcribe them in one go:

```bash
python3 podcast_cli.py run \
  --rss https://ctfradi.ooo/episodes.mp3.rss \
  --keyword AIxCC
```

Only download episodes:

```bash
python3 podcast_cli.py download \
  --rss https://ctfradi.ooo/episodes.mp3.rss \
  --keyword "Asymmetric Research"
```

Transcribe a folder you already have:

```bash
python3 podcast_cli.py transcribe episodes_AIxCC
```

By default transcripts go into `<input>/transcripts`.

## Useful Flags

Pick a different output format:

```bash
python3 podcast_cli.py transcribe episodes_AIxCC --format srt
```

Force re-transcription even if an output file already exists:

```bash
python3 podcast_cli.py transcribe episodes_AIxCC --force
```

Set a language hint:

```bash
python3 podcast_cli.py transcribe episodes_AIxCC --language en
```

Supported formats are:

- `transcript` (default, speaker turns with timestamps when available)
- `text`
- `json`
- `diarized_json`
- `srt`
- `vtt`
- `verbose_json`

## Notes

- New downloads default to `episodes_*`. Legacy `epispodes_*` folders are still recognized as input.
- If more than one episode folder is present, the transcribe commands now ask you to pass the folder explicitly instead of guessing.
- Defaults can also be set with env vars such as `OPENAI_TRANSCRIBE_MODEL`, `OPENAI_TRANSCRIBE_FORMAT`, `OPENAI_TRANSCRIBE_LANG`, `PODCAST_RSS`, and `PODCAST_KEYWORD`.

## License

WTFPL. See `LICENSE`.
