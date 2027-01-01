# Web Broadcast (Sub-Second WHEP Viewer & ScoreBug)

A Next.js web app that plays a sub-second live WebRTC stream from `whip-whep-bridge` (`WHEP`), overlays a latency-synced basketball ScoreBug, and lets an operator update scores or push match titles/descriptions to YouTube Live.

## Prerequisites

- **Node.js 20+** (Node 22 LTS recommended)
- **npm** (included with Node.js)
- A running **`whip-whep-bridge`** instance (local `http://localhost:8787` or deployed Cloudflare Worker URL) if you want live video playback.

## Setup (macOS, Linux, Windows)

1. Open a terminal in `web-broadcast/` and install dependencies:

   ```bash
   cd web-broadcast
   npm install
   ```

2. Create your local environment file from the example:

   **macOS / Linux:**
   ```bash
   cp .env.example .env.local
   ```
   **Windows PowerShell:**
   ```powershell
   Copy-Item .env.example .env.local
   ```

3. Edit `.env.local` (gitignored) as needed:
   - `NEXT_PUBLIC_WORKER_URL`: URL of your `whip-whep-bridge` worker (defaults to `http://localhost:8787`).
   - `NEXT_PUBLIC_DEFAULT_STREAM_ID`: Default stream room name (defaults to `match-1`).
   - *(Optional, recommended before public deployment)* `SCORE_API_TOKEN`: Require `Authorization: Bearer <SCORE_API_TOKEN>` on `POST /api/score` (also required to enable server-side `YOUTUBE_BROADCAST_ID` / `YOUTUBE_ACCESS_TOKEN`).

## Run Locally

Start the development server (runs on `http://localhost:3000`):

```bash
npm run dev
```

- **Main viewer & ScoreBug operator UI:** `http://localhost:3000`
- **Built-in browser WHIP test broadcaster:** `http://localhost:3000/test-whip` (generates a 720p test stream from a `<canvas>` so you can test `whip-whep-bridge` without a camera or OBS).

## Verify & Production Build

```bash
npm run typecheck
npm run build
npm run start
```
