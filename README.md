# shorts_factory

Turns one long video into vertical shorts: it downloads the source, transcribes it, scores candidate moments for virality, cuts them, captions them with word-timed subtitles, and optionally uploads the results to Telegram.

## Run it

```bash
pip install -r requirements.txt          # heavy: torch, whisper, pyannote, moviepy
python main.py --check                   # verify ffmpeg and the Python dependencies
python main.py                           # interactive mode
python main.py --ci "https://youtu.be/…" # headless, one URL in
```

Copy `config.example.json` to `config.json` and edit it first. The config has around forty knobs: caption style, font, colours, outline, position, short length (`short_duration_min` / `short_duration_max`), how many shorts (`shorts_count`), background blur, progress bar, intro and outro animations, watermark, `whisper_model`, `language`, and the Telegram and Hugging Face tokens.

## The pipeline

| Stage | File | What it does |
| --- | --- | --- |
| Download | `downloader.py` | yt-dlp pulls the source video. |
| Transcribe | `transcriber.py` | openai-whisper produces word-level timings. |
| Score | `viral_scorer.py` | Scores windows on hook strength and self-containment, using thresholds and keyword lists from `config.json` and `assets/viral_keywords.json`. |
| Cut | `clip_extractor.py` | Cuts the chosen windows at the best available quality. |
| Captions | `caption_renderer.py` | Burns in word-timed captions in the configured style. |
| Motion | `motion_graphics.py` | Intro, outro, progress bar and other overlays. |
| Camera | `speaker_camera.py` | pyannote diarization drives a speaker-focused crop, so the active speaker stays in frame. |
| Deliver | `telegram_uploader.py` | Sends the finished shorts to a Telegram chat. |

`assets/` holds the bundled Montserrat fonts and the viral keyword list.

## What it does not do

- No tests and no CI.
- The dependency stack is heavy: torch, torchaudio, pyannote and whisper, plus ffmpeg on the PATH. Expect a long first run while models download.
- Speaker detection needs a Hugging Face token (`hf_token` in the config), and the Telegram step needs a bot token and a chat ID. Both are placeholders in the committed `config.json`.
- It only works on one source at a time and does not keep a queue.
- No license file, so the default is all rights reserved.
