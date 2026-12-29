# PBP Video Mapper

Map basketball play-by-play game clock to video timestamps by reading the broadcast scoreboard with OCR.

## Prerequisites

- **Python 3.11** (recommended; `paddlepaddle==3.3.0` targets Python 3.11)
- **`ffmpeg`** on `PATH` (required for video frame extraction and highlight clipping)
- **GPU (optional, Linux only):** NVIDIA driver >= 550.54.14 + CUDA 12.6 for `paddlepaddle-gpu`; on Windows/macOS or CPU-only machines, install CPU `paddlepaddle==3.3.0` and pass `--no-gpu`
- **Internet on first run:** `PaddleOCR` downloads and caches its OCR models automatically on first run (set `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` to skip the startup check afterward)
- **`aria2c` (optional):** Speeds up YouTube downloads when installed

## Python Environment Setup

`requirements.txt` installs `paddlepaddle-gpu==3.3.0` for CUDA 12.6. That wheel is Linux x86_64 only and needs an NVIDIA driver >= 550.54.14, so `pip install -r requirements.txt` does not work on macOS.

On Linux:

```bash
cd pbp-video-mapper
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On a Mac or Windows (CPU), install the same packages with the CPU build of Paddle (Python 3.11 recommended, and `ffmpeg` on `PATH`):

```bash
cd pbp-video-mapper
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install opencv-python-headless "numpy>=1.26.0" "pydantic>=2.9.0" "paddleocr>=3.0.0,<4" "yt-dlp>=2024.8.6" "fastapi>=0.115.0" "uvicorn>=0.32.0"
python -m pip install paddlepaddle==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
```

Deactivate when done:

```bash
deactivate
```

## 1. Mark scoreboard regions

1. Open `scoreboard-marker.html` in a browser
2. Load a game video and seek to a clear scoreboard frame
3. Draw a box around the whole **scorebug**, then **Game Clock**, **Home**, **Away** inside it (required); Shot Clock / Quarter optional
4. Download `scoreboard_roi.json`

## 2. Run OCR

YouTube or a direct video link:

```bash
python worker/scripts/detect_scoreboard.py \
  --url "https://www.youtube.com/watch?v=VIDEO_ID" \
  --roi scoreboard_roi.json \
  --output worker/output/scoreboard_track.json
```

Or a local file:

```bash
python worker/scripts/detect_scoreboard.py \
  --video /path/to/game.mp4 \
  --roi scoreboard_roi.json \
  --output worker/output/scoreboard_track.json
```

Or a video id from the app (`GET $SCOREBUG_API_BASE/api/scorebug-videos/{id}`, default `http://localhost:3000`). The response supplies the video URL and the scorebug markings. Field boxes are already relative to the scorebug crop.

```bash
python worker/scripts/detect_scoreboard.py \
  --id VIDEO_ID \
  --output worker/output/scoreboard_track.json
```

`--url` accepts a YouTube link (`youtube.com`, `youtu.be`, Shorts) or a direct `.mp4`, `.webm`, `.mkv`, or `.mov` link. Other http(s) links are accepted when the response is `video/*`. A URL is read at 720p, video only, while OCR runs (`SCOREBUG_MAX_HEIGHT` overrides the cap). A local `--video` file is sampled from disk. Pass one of `--url`, `--video`, or `--id`. `--roi` is required unless `--id` is set. `ffmpeg` must be on `PATH`.

Flags:

- `--id` — scorebug video id; loads the URL and markings from `$SCOREBUG_API_BASE` (default `http://localhost:3000`)
- `--url` — YouTube or direct video URL (instead of `--video`)
- `--fps 1.0` — sample rate (default 1 fps)
- `--no-gpu` — force CPU for EasyOCR
- `--debug` — include raw OCR text in output
- `--no-smooth` — skip outlier smoothing

## Output

`scoreboard_track.json` includes:

- `readings` — video time → score, `gameClock` (`M:SS` / `MM:SS`), shot clock, quarter
- `gameClockToVideo` — each unique canonical `gameClock` → first video timestamp

## 3. Map Play-by-Play Events to Video

Once you have `scoreboard_track.json` and an enriched play-by-play JSON file (with game clock times), match each play-by-play action to its timestamp in the video:

```bash
python worker/scripts/map_pbp_to_video.py \
  --pbp path/to/pbp.json \
  --track worker/output/scoreboard_track.json \
  --output worker/output/mapped_events.json
```

## 4. Browse Events in the Video Navigator

`pbp-video-navigator.html` is a standalone browser UI where you can load a game video and `mapped_events.json` to click any play-by-play event (made shots, fouls, turnovers, etc.) and jump straight to that moment in the video.

To test it with the included sample game:

```bash
cd pbp-video-mapper
python -m http.server 8080
```

Then open `http://localhost:8080/pbp-video-navigator.html` (auto-loads `sample-data/latvia-vs-germany.json`; you can also pass `?json=path/to/file.json` or click **Load JSON** in the page).

## 5. Clip Made-Shot Highlights (Optional)

If your `scoreboard_track.json` includes `homeScore` and `awayScore`, you can automatically cut and merge every scoring play into a single highlight reel using `ffmpeg`:

```bash
# Preview detected score jumps without rendering
python worker/scripts/clip_highlights.py --track worker/output/scoreboard_track.json --dry-run

# Render highlights.mp4 (default: 8s before to 2s after each score change)
python worker/scripts/clip_highlights.py \
  --track worker/output/scoreboard_track.json \
  --output worker/output/highlights.mp4 \
  --pre 8 --post 2
```

## Droplet

GitHub Actions builds this image on the default branch and pushes it to GitHub Container Registry as `ghcr.io/<owner>/<repo>/pbp-video-mapper` (`:<short-sha>` and `:latest`). Set `SCOREBUG_API_BASE` as an Actions repository variable before the first build. That value is baked into the image, and `docker run -e SCOREBUG_API_BASE=...` can still override it.

On the GPU droplet (NVIDIA driver >= 550.54.14), with Docker and the NVIDIA container toolkit:

```bash
docker login ghcr.io
export PBP_IMAGE=ghcr.io/<owner>/<repo>/pbp-video-mapper
docker compose pull
docker compose up -d
curl -X POST http://localhost:8000/detect -H 'Content-Type: application/json' -d '{"id":"VIDEO_ID"}'
```

`docker compose up` serves the API on port 8000. `POST /detect` runs one OCR job, POSTs the track JSON to `{SCOREBUG_API_BASE}/api/scorebug-videos/{videoId}/score-timeline`, and returns that same JSON. A one-off CLI run overrides that entrypoint:

```bash
docker compose run --rm --entrypoint python worker worker/scripts/detect_scoreboard.py --id VIDEO_ID
```

## Mac Vision API

On a Mac, a separate service reads the scorebug with Apple Vision instead of Paddle. `POST /detect` posts the track JSON to `{SCOREBUG_API_BASE}/api/scorebug-videos/{videoId}/score-timeline` and returns that same JSON.

```bash
cd pbp-video-mapper
python3 -m venv .venv-mac
source .venv-mac/bin/activate
python -m pip install -r requirements-mac.txt
export SCOREBUG_API_BASE=http://localhost:3000
# ffmpeg is required. Optional: SCOREBUG_MAX_HEIGHT=480
python -m uvicorn mac.api:app --host 127.0.0.1 --port 8000
```

```bash
curl -X POST http://127.0.0.1:8000/detect -H 'Content-Type: application/json' -d '{"id":"VIDEO_ID"}'
```

## Sample / Test Game

- **Test video (Latvia vs Germany):** https://www.youtube.com/watch?v=S1qVmykgWsg
- **Sample mapped data:** [sample-data/latvia-vs-germany.json](sample-data/latvia-vs-germany.json) (generated by `worker/scripts/map_pbp_to_video.py`).
- To test the navigator UI with auto-loaded sample data, serve `pbp-video-mapper/` locally (`python -m http.server 8080`) and open `http://localhost:8080/pbp-video-navigator.html` (or pass `?json=...`), or open `pbp-video-navigator.html` directly and click **Load JSON**.
