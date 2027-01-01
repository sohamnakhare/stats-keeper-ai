# WHIP/WHEP Bridge (Cloudflare Worker)

A lightweight WebRTC relay that lets a camera/OBS/browser publish live video (**WHIP**) and viewers watch it in under a second (**WHEP**), powered by Cloudflare Workers, Durable Objects, and Cloudflare Realtime SFU.

## Prerequisites

- **Node.js 22+** (LTS or newer; `npm test` uses Node's built-in `--experimental-strip-types`)
- **npm** (included with Node.js)
- A **Cloudflare account** with **Cloudflare Realtime (Calls) SFU** enabled (`CF_SFU_APP_ID` and `CF_SFU_APP_SECRET`) — required to relay video, even in local dev.

## Setup (macOS, Linux, Windows)

1. Open a terminal in `whip-whep-bridge/` and install dependencies:

   ```bash
   cd whip-whep-bridge
   npm install
   ```

2. Create your local secrets file from the example:

   **macOS / Linux:**
   ```bash
   cp .dev.vars.example .dev.vars
   ```
   **Windows PowerShell:**
   ```powershell
   Copy-Item .dev.vars.example .dev.vars
   ```

3. Open `.dev.vars` (gitignored) and fill in your Cloudflare Realtime credentials:
   - `CF_SFU_APP_ID`
   - `CF_SFU_APP_SECRET`
   - `BROADCASTER_TOKEN` (any secret string you choose; or uncomment `ALLOW_UNAUTHENTICATED_WHIP=true` for local-only testing without a token)

## Run Locally

Start the local Worker dev server (runs on `http://localhost:8787`):

```bash
npm run dev
```

## Verify (Typecheck & Tests)

```bash
npm run typecheck
npm test
```

## Deploy to Cloudflare

1. Log in with Wrangler (first time only):

   ```bash
   npx wrangler login
   ```

2. Store your secrets securely in Cloudflare (never commit them):

   ```bash
   npx wrangler secret put CF_SFU_APP_ID
   npx wrangler secret put CF_SFU_APP_SECRET
   npx wrangler secret put BROADCASTER_TOKEN
   ```

3. Deploy:

   ```bash
   npm run deploy
   ```

## Endpoints

- `POST /whip/<streamId>` — Publish a WebRTC stream (requires `Authorization: Bearer <BROADCASTER_TOKEN>`)
- `PATCH /whip/<streamId>/<sessionId>` — Trickle ICE for publisher
- `DELETE /whip/<streamId>/<sessionId>` — Stop publishing
- `POST /whep/<streamId>` — Subscribe/watch a WebRTC stream
- `PATCH /whep/<streamId>/<sessionId>` — Trickle ICE for viewer
- `DELETE /whep/<streamId>/<sessionId>` — Disconnect viewer
- `GET /status/<streamId>` — Check active stream status
