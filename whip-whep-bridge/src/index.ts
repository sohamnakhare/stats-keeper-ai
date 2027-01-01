import { DurableObject } from "cloudflare:workers";
import { parseSdpMediaSections, type MediaKind } from "./sdp";

export interface Env {
  STREAM_REGISTRY: DurableObjectNamespace<StreamRegistry>;
  CF_SFU_APP_ID: string;
  CF_SFU_APP_SECRET: string;
  BROADCASTER_TOKEN?: string;
  ALLOW_UNAUTHENTICATED_WHIP?: string;
}

interface PublishedTrack {
  kind: MediaKind;
  trackName: string;
}

interface StreamRecord {
  sessionId: string;
  tracks: PublishedTrack[];
  updatedAt: number;
}

interface SfuSessionResponse {
  sessionId: string;
}

interface SfuTracksResponse {
  sessionDescription?: {
    type: "answer" | "offer";
    sdp: string;
  };
  errorCode?: string;
  errorDescription?: string;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
  "Access-Control-Expose-Headers": "Location",
};

function withCors(response: Response): Response {
  const headers = new Headers(response.headers);
  for (const [key, value] of Object.entries(CORS_HEADERS)) {
    headers.set(key, value);
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function jsonResponse(body: unknown, status = 200): Response {
  return withCors(
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    })
  );
}

function isAuthorizedBroadcaster(request: Request, env: Env): boolean {
  const expected = env.BROADCASTER_TOKEN?.trim();
  if (!expected) {
    return env.ALLOW_UNAUTHENTICATED_WHIP === "true";
  }
  const auth = request.headers.get("Authorization") ?? "";
  return auth === `Bearer ${expected}`;
}

async function callSfu<T>(
  env: Env,
  path: string,
  body?: unknown,
  method: "POST" | "PUT" = "POST"
): Promise<T> {
  if (!env.CF_SFU_APP_ID || !env.CF_SFU_APP_SECRET) {
    throw new Error("Missing CF_SFU_APP_ID or CF_SFU_APP_SECRET");
  }
  const url = `https://rtc.live.cloudflare.com/v1/apps/${env.CF_SFU_APP_ID}${path}`;
  const res = await fetch(url, {
    method,
    headers: {
      Authorization: `Bearer ${env.CF_SFU_APP_SECRET}`,
      ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`SFU ${path} failed (${res.status}): ${errText}`);
  }
  return (await res.json()) as T;
}

export class StreamRegistry extends DurableObject<Env> {
  async getStream(): Promise<StreamRecord | null> {
    return (await this.ctx.storage.get<StreamRecord>("stream")) ?? null;
  }

  async setStream(record: StreamRecord): Promise<void> {
    await this.ctx.storage.put("stream", record);
  }

  async clearStream(sessionId: string): Promise<boolean> {
    const current = await this.getStream();
    if (!current || current.sessionId !== sessionId) return false;
    await this.ctx.storage.delete("stream");
    return true;
  }
}

async function handleWhipIngest(
  request: Request,
  env: Env,
  streamId: string
): Promise<Response> {
  if (!isAuthorizedBroadcaster(request, env)) {
    return jsonResponse({ error: "Unauthorized" }, 401);
  }

  const offerSdp = await request.text();
  const sections = parseSdpMediaSections(offerSdp);
  if (sections.length === 0) {
    return jsonResponse({ error: "No audio or video m-lines in SDP offer" }, 400);
  }

  const { sessionId } = await callSfu<SfuSessionResponse>(env, "/sessions/new");

  const trackDefs = sections.map((section, idx) => ({
    location: "local" as const,
    mid: section.mid,
    trackName: `${section.kind}-${idx}`,
  }));

  const sfuResult = await callSfu<SfuTracksResponse>(
    env,
    `/sessions/${sessionId}/tracks/new`,
    {
      sessionDescription: { type: "offer", sdp: offerSdp },
      tracks: trackDefs,
    }
  );

  if (!sfuResult.sessionDescription?.sdp) {
    return jsonResponse(
      { error: sfuResult.errorDescription ?? "SFU did not return SDP answer" },
      502
    );
  }

  const stub = env.STREAM_REGISTRY.get(
    env.STREAM_REGISTRY.idFromName(streamId)
  );
  await stub.setStream({
    sessionId,
    tracks: sections.map((s, idx) => ({
      kind: s.kind,
      trackName: trackDefs[idx].trackName,
    })),
    updatedAt: Date.now(),
  });

  return withCors(
    new Response(sfuResult.sessionDescription.sdp, {
      status: 201,
      headers: {
        "Content-Type": "application/sdp",
        Location: `/whip/${encodeURIComponent(streamId)}/${encodeURIComponent(sessionId)}`,
      },
    })
  );
}

async function handleWhepPlayback(
  _request: Request,
  env: Env,
  streamId: string
): Promise<Response> {
  const stub = env.STREAM_REGISTRY.get(
    env.STREAM_REGISTRY.idFromName(streamId)
  );
  const publisher = await stub.getStream();
  if (!publisher || publisher.tracks.length === 0) {
    return jsonResponse({ error: "Stream is offline" }, 404);
  }

  const remoteTracks = publisher.tracks.map((track) => ({
    location: "remote" as const,
    sessionId: publisher.sessionId,
    trackName: track.trackName,
  }));

  const { sessionId: viewerSessionId } = await callSfu<SfuSessionResponse>(
    env,
    "/sessions/new"
  );

  // Cloudflare Realtime SFU acts as the SDP offerer when pulling remote tracks
  const sfuResult = await callSfu<SfuTracksResponse>(
    env,
    `/sessions/${viewerSessionId}/tracks/new`,
    { tracks: remoteTracks }
  );

  if (!sfuResult.sessionDescription?.sdp) {
    return jsonResponse(
      { error: sfuResult.errorDescription ?? "SFU did not return viewer SDP offer" },
      502
    );
  }

  return withCors(
    new Response(sfuResult.sessionDescription.sdp, {
      status: 201,
      headers: {
        "Content-Type": "application/sdp",
        Location: `/whep/${encodeURIComponent(streamId)}/${encodeURIComponent(viewerSessionId)}`,
      },
    })
  );
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);
    const parts = url.pathname.split("/").filter(Boolean);

    try {
      // GET /status/:streamId
      if (request.method === "GET" && parts[0] === "status" && parts[1]) {
        const stub = env.STREAM_REGISTRY.get(
          env.STREAM_REGISTRY.idFromName(parts[1])
        );
        const record = await stub.getStream();
        return jsonResponse({
          live: Boolean(record),
          streamId: parts[1],
          tracks: record?.tracks ?? [],
          updatedAt: record?.updatedAt ?? null,
        });
      }

      // POST /whip/:streamId
      if (request.method === "POST" && parts[0] === "whip" && parts.length === 2) {
        return await handleWhipIngest(request, env, parts[1]);
      }

      // DELETE /whip/:streamId/:sessionId
      if (request.method === "DELETE" && parts[0] === "whip" && parts.length === 3) {
        if (!isAuthorizedBroadcaster(request, env)) {
          return jsonResponse({ error: "Unauthorized" }, 401);
        }
        const stub = env.STREAM_REGISTRY.get(
          env.STREAM_REGISTRY.idFromName(parts[1])
        );
        const cleared = await stub.clearStream(parts[2]);
        return jsonResponse({ cleared }, 200);
      }

      // POST /whep/:streamId
      if (request.method === "POST" && parts[0] === "whep" && parts.length === 2) {
        return await handleWhepPlayback(request, env, parts[1]);
      }

      // DELETE /whep/:streamId/:sessionId
      if (request.method === "DELETE" && parts[0] === "whep" && parts.length === 3) {
        return jsonResponse({ closed: true }, 200);
      }

      // PATCH /whep/:streamId/:sessionId -> complete offerless WHEP renegotiation with viewer SDP answer
      if (request.method === "PATCH" && parts[0] === "whep" && parts.length === 3) {
        const answerSdp = await request.text();
        await callSfu(
          env,
          `/sessions/${parts[2]}/renegotiate`,
          {
            sessionDescription: { type: "answer", sdp: answerSdp },
          },
          "PUT"
        );
        return withCors(new Response(null, { status: 204 }));
      }

      // PATCH /whip/:streamId/:sessionId -> non-trickle ICE
      if (request.method === "PATCH" && parts[0] === "whip" && parts.length === 3) {
        return withCors(new Response("Trickle ICE not supported", { status: 405 }));
      }

      return jsonResponse({ error: "Not found" }, 404);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Internal error";
      return jsonResponse({ error: message }, 500);
    }
  },
};
