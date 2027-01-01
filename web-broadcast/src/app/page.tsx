"use client";

import { useState } from "react";
import { ScoreBug } from "@/components/ScoreBug";
import { WhepPlayer } from "@/components/WhepPlayer";
import { useSyncedScore } from "@/hooks/useSyncedScore";

const DEFAULT_WORKER_URL =
  process.env.NEXT_PUBLIC_WORKER_URL ?? "http://localhost:8787";
const DEFAULT_STREAM_ID = process.env.NEXT_PUBLIC_DEFAULT_STREAM_ID ?? "match-1";

export default function BroadcastPage() {
  const [streamId, setStreamId] = useState(DEFAULT_STREAM_ID);
  const [youtubeId, setYoutubeId] = useState("");
  const [syncDelayMs, setSyncDelayMs] = useState(450);
  const [jitterMs, setJitterMs] = useState<number | null>(null);
  const [viewerMode, setViewerMode] = useState(false);

  const { score, publishScore } = useSyncedScore(streamId, syncDelayMs);

  const [homeDraft, setHomeDraft] = useState("HOME");
  const [awayDraft, setAwayDraft] = useState("AWAY");
  const [periodDraft, setPeriodDraft] = useState("Q1");
  const [noteDraft, setNoteDraft] = useState("LIVE");
  const today = new Date().toISOString().slice(0, 10);
  const [titleDraft, setTitleDraft] = useState(`Home vs Away - ${today}`);
  const [descDraft, setDescDraft] = useState(`Basketball match 2026 - ${today}`);
  const [ytTokenDraft, setYtTokenDraft] = useState("");
  const [ytSyncStatus, setYtSyncStatus] = useState("");

  return (
    <main style={{ maxWidth: 1040, margin: "0 auto", padding: "20px 16px" }}>
      {/* Header */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          marginBottom: 16,
        }}
      >
        <div>
          <h1 style={{ fontSize: 20, fontWeight: 700 }}>StatsKeeper Live Broadcast</h1>
          <p style={{ fontSize: 13, color: "#94a3b8" }}>
            Sub-second WHEP stream + synced score bug
            {jitterMs !== null ? ` • Receiver jitter buffer: ${jitterMs} ms` : ""}
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <label style={{ fontSize: 13, color: "#cbd5e1" }}>YouTube ID:</label>
          <input
            value={youtubeId}
            onChange={(e) => setYoutubeId(e.target.value.trim())}
            placeholder="Optional YT Video ID"
            style={{
              background: "#1e293b",
              color: "#fff",
              border: "1px solid #334155",
              borderRadius: 6,
              padding: "6px 10px",
              width: 150,
              fontSize: 13,
            }}
          />
          <label style={{ fontSize: 13, color: "#cbd5e1" }}>Stream ID:</label>
          <input
            value={streamId}
            onChange={(e) => setStreamId(e.target.value.trim() || "match-1")}
            style={{
              background: "#1e293b",
              color: "#fff",
              border: "1px solid #334155",
              borderRadius: 6,
              padding: "6px 10px",
              width: 120,
              fontSize: 13,
            }}
          />
          <button
            type="button"
            onClick={() => setViewerMode((v) => !v)}
            style={{
              padding: "6px 12px",
              borderRadius: 6,
              border: "1px solid #334155",
              background: viewerMode ? "#2563eb" : "#1e293b",
              color: "#fff",
              fontSize: 13,
            }}
          >
            {viewerMode ? "Show Scorer" : "Viewer Mode"}
          </button>
        </div>
      </div>

      {/* Live Video + Score Bug Overlay (YouTube Embed or WHEP) */}
      {youtubeId ? (
        <div
          style={{
            position: "relative",
            width: "100%",
            aspectRatio: "16 / 9",
            background: "#000",
            borderRadius: 12,
            overflow: "hidden",
            border: "1px solid #1e293b",
          }}
        >
          <iframe
            src={`https://www.youtube.com/embed/${encodeURIComponent(youtubeId)}?autoplay=1&mute=1`}
            title="YouTube Live Stream"
            allow="autoplay; encrypted-media; picture-in-picture"
            allowFullScreen
            style={{ width: "100%", height: "100%", border: 0 }}
          />
        </div>
      ) : (
        <WhepPlayer
          workerUrl={DEFAULT_WORKER_URL}
          streamId={streamId}
          onStats={(ms) => setJitterMs(ms)}
        >
          <ScoreBug score={score} />
        </WhepPlayer>
      )}

      {/* Manual Scorer Panel */}
      {!viewerMode && (
        <section
          style={{
            marginTop: 18,
            background: "#111827",
            border: "1px solid #1e293b",
            borderRadius: 12,
            padding: 16,
            display: "grid",
            gap: 14,
          }}
        >
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              justifyContent: "space-between",
              alignItems: "center",
              gap: 12,
            }}
          >
            <h2 style={{ fontSize: 15, fontWeight: 700 }}>Manual Score Bug Controls</h2>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <label style={{ fontSize: 12, color: "#94a3b8" }}>
                Video Sync Delay: <strong>{syncDelayMs} ms</strong>
              </label>
              <input
                type="range"
                min={0}
                max={1500}
                step={50}
                value={syncDelayMs}
                onChange={(e) => setSyncDelayMs(Number(e.target.value))}
              />
            </div>
          </div>

          {/* Score buttons */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
              gap: 12,
            }}
          >
            <div style={cardStyle}>
              <div style={{ fontSize: 12, color: "#94a3b8" }}>
                {score.homeName} ({score.homeScore})
              </div>
              <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
                <button
                  type="button"
                  style={btnStyle("#16a34a")}
                  onClick={() => publishScore({ homeScore: score.homeScore + 1 })}
                >
                  +1
                </button>
                <button
                  type="button"
                  style={btnStyle("#15803d")}
                  onClick={() => publishScore({ homeScore: score.homeScore + 2 })}
                >
                  +2
                </button>
                <button
                  type="button"
                  style={btnStyle("#166534")}
                  onClick={() => publishScore({ homeScore: score.homeScore + 3 })}
                >
                  +3
                </button>
                <button
                  type="button"
                  style={btnStyle("#334155")}
                  onClick={() =>
                    publishScore({ homeScore: Math.max(0, score.homeScore - 1) })
                  }
                >
                  -1
                </button>
              </div>
            </div>

            <div style={cardStyle}>
              <div style={{ fontSize: 12, color: "#94a3b8" }}>
                {score.awayName} ({score.awayScore})
              </div>
              <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
                <button
                  type="button"
                  style={btnStyle("#2563eb")}
                  onClick={() => publishScore({ awayScore: score.awayScore + 1 })}
                >
                  +1
                </button>
                <button
                  type="button"
                  style={btnStyle("#1d4ed8")}
                  onClick={() => publishScore({ awayScore: score.awayScore + 2 })}
                >
                  +2
                </button>
                <button
                  type="button"
                  style={btnStyle("#1e40af")}
                  onClick={() => publishScore({ awayScore: score.awayScore + 3 })}
                >
                  +3
                </button>
                <button
                  type="button"
                  style={btnStyle("#334155")}
                  onClick={() =>
                    publishScore({ awayScore: Math.max(0, score.awayScore - 1) })
                  }
                >
                  -1
                </button>
              </div>
            </div>
          </div>

          {/* Team names & period */}
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
            <input
              value={homeDraft}
              onChange={(e) => setHomeDraft(e.target.value)}
              placeholder="Home Team"
              style={inputStyle}
            />
            <input
              value={awayDraft}
              onChange={(e) => setAwayDraft(e.target.value)}
              placeholder="Away Team"
              style={inputStyle}
            />
            <input
              value={periodDraft}
              onChange={(e) => setPeriodDraft(e.target.value)}
              placeholder="Period (Q1)"
              style={{ ...inputStyle, width: 90 }}
            />
            <input
              value={noteDraft}
              onChange={(e) => setNoteDraft(e.target.value)}
              placeholder="Status (LIVE)"
              style={{ ...inputStyle, width: 110 }}
            />
            <button
              type="button"
              style={btnStyle("#475569")}
              onClick={() =>
                publishScore({
                  homeName: homeDraft.trim() || "HOME",
                  awayName: awayDraft.trim() || "AWAY",
                  period: periodDraft.trim() || "Q1",
                  note: noteDraft.trim(),
                })
              }
            >
              Update Labels
            </button>
            <button
              type="button"
              style={btnStyle("#991b1b")}
              onClick={() =>
                publishScore({ homeScore: 0, awayScore: 0, period: "Q1", note: "LIVE" })
              }
            >
              Reset Score
            </button>
          </div>

          {/* YouTube Stream Title & Description (served via /api/score & optional YouTube API sync) */}
          <div style={{ display: "grid", gap: 8, paddingTop: 8, borderTop: "1px solid #1e293b" }}>
            <div style={{ fontSize: 13, fontWeight: 600, color: "#cbd5e1" }}>
              Stream Title &amp; Description (Active: {score.title})
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              <input
                value={titleDraft}
                onChange={(e) => setTitleDraft(e.target.value)}
                placeholder="Stream Title"
                style={{ ...inputStyle, flex: "1 1 240px" }}
              />
              <input
                value={descDraft}
                onChange={(e) => setDescDraft(e.target.value)}
                placeholder="Stream Description"
                style={{ ...inputStyle, flex: "2 1 320px" }}
              />
              <input
                value={ytTokenDraft}
                onChange={(e) => setYtTokenDraft(e.target.value)}
                placeholder="Optional YouTube OAuth Token"
                style={{ ...inputStyle, flex: "1 1 200px" }}
              />
              <button
                type="button"
                style={btnStyle("#dc2626")}
                onClick={async () => {
                  const res = await publishScore({
                    title: titleDraft.trim() || `Home vs Away - ${today}`,
                    description: descDraft.trim() || `Basketball match 2026 - ${today}`,
                    youtubeBroadcastId: youtubeId,
                    youtubeAccessToken: ytTokenDraft,
                    syncYoutube: Boolean(youtubeId && ytTokenDraft),
                  });
                  if (res?.youtubeSync) {
                    setYtSyncStatus(
                      res.youtubeSync.ok
                        ? "YouTube Title & Description updated!"
                        : `YouTube sync error: ${res.youtubeSync.error}`
                    );
                  } else {
                    setYtSyncStatus("Saved to Score API (add YouTube ID + OAuth token to push to YouTube)");
                  }
                }}
              >
                Update Title &amp; Desc
              </button>
            </div>
            {ytSyncStatus ? (
              <div style={{ fontSize: 12, color: "#94a3b8" }}>{ytSyncStatus}</div>
            ) : null}
          </div>
        </section>
      )}
    </main>
  );
}

const cardStyle: React.CSSProperties = {
  background: "#0f172a",
  border: "1px solid #1e293b",
  borderRadius: 8,
  padding: 12,
};

const inputStyle: React.CSSProperties = {
  background: "#0f172a",
  color: "#fff",
  border: "1px solid #334155",
  borderRadius: 6,
  padding: "6px 10px",
  fontSize: 13,
  width: 130,
};

function btnStyle(bg: string): React.CSSProperties {
  return {
    background: bg,
    color: "#fff",
    border: "none",
    borderRadius: 6,
    padding: "6px 12px",
    fontSize: 13,
    fontWeight: 600,
  };
}
