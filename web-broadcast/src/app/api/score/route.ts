import { timingSafeEqual } from "node:crypto";
import { NextRequest } from "next/server";

export interface ScoreState {
  homeName: string;
  awayName: string;
  homeScore: number;
  awayScore: number;
  period: string;
  note: string;
  title: string;
  description: string;
  eventTimestamp: number;
}

function todayIsoDate(): string {
  return new Date().toISOString().slice(0, 10);
}

function createDefaultScore(): ScoreState {
  const date = todayIsoDate();
  return {
    homeName: "HOME",
    awayName: "AWAY",
    homeScore: 0,
    awayScore: 0,
    period: "Q1",
    note: "LIVE",
    title: `Home vs Away - ${date}`,
    description: `Basketball match 2026 - ${date}`,
    eventTimestamp: Date.now(),
  };
}

// In-memory store per streamId (sufficient for single-node MVP / local broadcast)
const streamScores = new Map<string, ScoreState>();
const subscribers = new Map<string, Set<(state: ScoreState) => void>>();

function getScore(streamId: string): ScoreState {
  return streamScores.get(streamId) ?? createDefaultScore();
}

export async function GET(req: NextRequest) {
  const streamId = req.nextUrl.searchParams.get("streamId") || "match-1";

  if (req.headers.get("accept")?.includes("text/event-stream")) {
    const encoder = new TextEncoder();
    let cleanup: (() => void) | null = null;

    const stream = new ReadableStream({
      start(controller) {
        const send = (state: ScoreState) => {
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(state)}\n\n`));
        };

        send(getScore(streamId));

        if (!subscribers.has(streamId)) {
          subscribers.set(streamId, new Set());
        }
        const subs = subscribers.get(streamId)!;
        subs.add(send);

        const heartbeat = setInterval(() => {
          controller.enqueue(encoder.encode(": keepalive\n\n"));
        }, 15000);

        cleanup = () => {
          clearInterval(heartbeat);
          subs.delete(send);
        };
      },
      cancel() {
        cleanup?.();
      },
    });

    return new Response(stream, {
      headers: {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
      },
    });
  }

  return Response.json({
    ...getScore(streamId),
    serverTime: Date.now(),
  });
}

async function updateYouTubeMetadata(
  videoId: string,
  accessToken: string,
  title: string,
  description: string
): Promise<{ ok: boolean; error?: string }> {
  const getRes = await fetch(
    `https://www.googleapis.com/youtube/v3/videos?part=snippet&id=${encodeURIComponent(videoId)}`,
    { headers: { Authorization: `Bearer ${accessToken}` } }
  );
  if (!getRes.ok) {
    return { ok: false, error: `YouTube GET ${getRes.status}: ${await getRes.text()}` };
  }
  const data = (await getRes.json()) as {
    items?: Array<{ snippet?: { categoryId?: string } }>;
  };
  const categoryId = data.items?.[0]?.snippet?.categoryId ?? "17"; // 17 = Sports

  const putRes = await fetch(
    "https://www.googleapis.com/youtube/v3/videos?part=snippet",
    {
      method: "PUT",
      headers: {
        Authorization: `Bearer ${accessToken}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        id: videoId,
        snippet: {
          title,
          description,
          categoryId,
        },
      }),
    }
  );
  if (!putRes.ok) {
    return { ok: false, error: `YouTube PUT ${putRes.status}: ${await putRes.text()}` };
  }
  return { ok: true };
}

function isAuthorizedScoreUpdate(req: NextRequest): boolean {
  const expected = process.env.SCORE_API_TOKEN?.trim();
  if (!expected) return true;
  const auth = req.headers.get("authorization") ?? "";
  const prefix = "Bearer ";
  if (!auth.startsWith(prefix)) return false;
  const provided = auth.slice(prefix.length);
  const a = Buffer.from(provided);
  const b = Buffer.from(expected);
  return a.length === b.length && timingSafeEqual(a, b);
}

export async function POST(req: NextRequest) {
  if (!isAuthorizedScoreUpdate(req)) {
    return Response.json({ error: "Unauthorized" }, { status: 401 });
  }

  const body = (await req.json()) as Partial<ScoreState> & {
    streamId?: string;
    youtubeBroadcastId?: string;
    youtubeAccessToken?: string;
    syncYoutube?: boolean;
  };
  const streamId = body.streamId || "match-1";
  const prev = getScore(streamId);

  const next: ScoreState = {
    homeName: body.homeName ?? prev.homeName,
    awayName: body.awayName ?? prev.awayName,
    homeScore: body.homeScore ?? prev.homeScore,
    awayScore: body.awayScore ?? prev.awayScore,
    period: body.period ?? prev.period,
    note: body.note ?? prev.note,
    title: body.title ?? prev.title,
    description: body.description ?? prev.description,
    eventTimestamp: body.eventTimestamp ?? Date.now(),
  };

  streamScores.set(streamId, next);
  subscribers.get(streamId)?.forEach((send) => send(next));

  let youtubeSync: { ok: boolean; error?: string } | undefined;
  const hasServerAuth = Boolean(process.env.SCORE_API_TOKEN?.trim());
  const videoId =
    body.youtubeBroadcastId?.trim() ||
    (hasServerAuth ? process.env.YOUTUBE_BROADCAST_ID?.trim() : undefined);
  const accessToken =
    body.youtubeAccessToken?.trim() ||
    (hasServerAuth ? process.env.YOUTUBE_ACCESS_TOKEN?.trim() : undefined);

  if (body.syncYoutube && videoId && accessToken) {
    youtubeSync = await updateYouTubeMetadata(videoId, accessToken, next.title, next.description);
  }

  return Response.json({ ...next, ...(youtubeSync ? { youtubeSync } : {}) });
}
