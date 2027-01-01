"use client";

import { useEffect, useRef, useState } from "react";

interface WhepPlayerProps {
  workerUrl: string;
  streamId: string;
  onStats?: (jitterMs: number | null, state: string) => void;
  children?: React.ReactNode;
}

type ConnectionStatus = "checking" | "offline" | "connecting" | "live" | "error";

function waitForIceGathering(pc: RTCPeerConnection, timeoutMs = 500): Promise<void> {
  if (pc.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      pc.removeEventListener("icegatheringstatechange", onChange);
      resolve();
    }, timeoutMs);
    const onChange = () => {
      if (pc.iceGatheringState === "complete") {
        clearTimeout(timer);
        pc.removeEventListener("icegatheringstatechange", onChange);
        resolve();
      }
    };
    pc.addEventListener("icegatheringstatechange", onChange);
  });
}

export function WhepPlayer({ workerUrl, streamId, onStats, children }: WhepPlayerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [status, setStatus] = useState<ConnectionStatus>("checking");
  const [errorMsg, setErrorMsg] = useState<string>("");
  const [isMuted, setIsMuted] = useState(true);
  const [rxInfo, setRxInfo] = useState<string>("");

  useEffect(() => {
    let cancelled = false;
    let pc: RTCPeerConnection | null = null;
    let resourcePath: string | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let statsTimer: ReturnType<typeof setInterval> | null = null;
    let retryMs = 2000;

    let prevDelay = 0;
    let prevCount = 0;

    const cleanBase = workerUrl.replace(/\/+$/, "");

    const cleanupConnection = async () => {
      if (statsTimer) {
        clearInterval(statsTimer);
        statsTimer = null;
      }
      if (pc) {
        pc.close();
        pc = null;
      }
      if (resourcePath) {
        const path = resourcePath;
        resourcePath = null;
        fetch(`${cleanBase}${path}`, { method: "DELETE" }).catch(() => {});
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
    };

    const connect = async () => {
      if (cancelled) return;
      await cleanupConnection();

      try {
        setStatus("checking");
        const statusRes = await fetch(`${cleanBase}/status/${encodeURIComponent(streamId)}`);
        if (cancelled) return;
        if (statusRes.ok) {
          const data = (await statusRes.json()) as { live?: boolean };
          if (!data.live) {
            setStatus("offline");
            onStats?.(null, "offline");
            retryTimer = setTimeout(connect, 3000);
            return;
          }
        }

        setStatus("connecting");
        setErrorMsg("");

        const peer = new RTCPeerConnection({
          iceServers: [{ urls: "stun:stun.cloudflare.com:3478" }],
        });
        pc = peer;

        const remoteStream = new MediaStream();
        let trackCount = 0;
        peer.ontrack = (event) => {
          trackCount += 1;
          remoteStream.addTrack(event.track);
          const videoEl = videoRef.current;
          if (videoEl) {
            if (videoEl.srcObject !== remoteStream) {
              videoEl.srcObject = remoteStream;
            }
            videoEl.play().catch(() => {});
          }
        };

        peer.oniceconnectionstatechange = () => {
          const state = peer.iceConnectionState;
          if (state === "connected" || state === "completed") {
            retryMs = 2000;
            setStatus("live");
            onStats?.(null, "live");
          } else if (state === "disconnected" || state === "failed") {
            setStatus("error");
            setErrorMsg(`ICE ${state}`);
            onStats?.(null, state);
            if (!cancelled) {
              const delay = retryMs;
              retryMs = Math.min(retryMs * 2, 15000);
              retryTimer = setTimeout(connect, delay);
            }
          }
        };

        // Offerless WHEP: request SFU SDP offer first, then send answer via PATCH
        const whepRes = await fetch(`${cleanBase}/whep/${encodeURIComponent(streamId)}`, {
          method: "POST",
        });

        if (!whepRes.ok) {
          if (whepRes.status === 404) {
            setStatus("offline");
            retryTimer = setTimeout(connect, 3000);
            return;
          }
          const errText = await whepRes.text();
          throw new Error(`WHEP ${whepRes.status}: ${errText}`);
        }

        resourcePath = whepRes.headers.get("Location");
        const offerSdp = await whepRes.text();
        if (cancelled) return;

        await peer.setRemoteDescription({ type: "offer", sdp: offerSdp });
        const answer = await peer.createAnswer();
        await peer.setLocalDescription(answer);
        await waitForIceGathering(peer, 500);

        if (cancelled || !peer.localDescription?.sdp || !resourcePath) return;

        const patchRes = await fetch(`${cleanBase}${resourcePath}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/sdp" },
          body: peer.localDescription.sdp,
        });

        if (!patchRes.ok) {
          const errText = await patchRes.text();
          throw new Error(`WHEP PATCH ${patchRes.status}: ${errText}`);
        }

        statsTimer = setInterval(async () => {
          if (!pc || pc.connectionState === "closed") return;
          const stats = await pc.getStats();
          let bytes = 0;
          let packets = 0;
          let frames = 0;
          let framesRx = 0;
          let framesDropped = 0;
          let codecId = "";
          const codecs = new Map<string, string>();
          stats.forEach((report) => {
            if (report.type === "codec" && typeof report.mimeType === "string") {
              codecs.set(report.id, report.mimeType);
            }
            if (report.type === "inbound-rtp" && report.kind === "video") {
              if (typeof report.bytesReceived === "number") bytes = report.bytesReceived;
              if (typeof report.packetsReceived === "number") packets = report.packetsReceived;
              if (typeof report.framesDecoded === "number") frames = report.framesDecoded;
              if (typeof report.framesReceived === "number") framesRx = report.framesReceived;
              if (typeof report.framesDropped === "number") framesDropped = report.framesDropped;
              if (typeof report.codecId === "string") codecId = report.codecId;
              if (
                typeof report.jitterBufferDelay === "number" &&
                typeof report.jitterBufferEmittedCount === "number"
              ) {
                const dDelay = report.jitterBufferDelay - prevDelay;
                const dCount = report.jitterBufferEmittedCount - prevCount;
                prevDelay = report.jitterBufferDelay;
                prevCount = report.jitterBufferEmittedCount;
                if (dCount > 0) {
                  const ms = Math.round((dDelay / dCount) * 1000);
                  onStats?.(ms, "live");
                }
              }
            }
          });
          const codec = codecs.get(codecId) ?? "?";
          const w = videoRef.current?.videoWidth ?? 0;
          const h = videoRef.current?.videoHeight ?? 0;
          setRxInfo(
            `pkt:${packets} • ${Math.round(bytes / 1024)}KB • rx:${framesRx} • dec:${frames} • drop:${framesDropped} • ${codec} • ${w}x${h}`
          );
        }, 1000);
      } catch (err) {
        if (cancelled) return;
        setStatus("error");
        setErrorMsg(err instanceof Error ? err.message : "Connection failed");
        const delay = retryMs;
        retryMs = Math.min(retryMs * 2, 15000);
        retryTimer = setTimeout(connect, delay);
      }
    };

    connect();

    return () => {
      cancelled = true;
      if (retryTimer) clearTimeout(retryTimer);
      cleanupConnection();
    };
  }, [workerUrl, streamId]);

  const toggleMute = () => {
    if (!videoRef.current) return;
    videoRef.current.muted = !videoRef.current.muted;
    setIsMuted(videoRef.current.muted);
  };

  const toggleFullscreen = () => {
    if (!containerRef.current) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else {
      containerRef.current.requestFullscreen().catch(() => {});
    }
  };

  return (
    <div
      ref={containerRef}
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
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        style={{ width: "100%", height: "100%", objectFit: "contain", display: "block" }}
      />

      {/* Score Bug / Overlay slot */}
      {children}

      {/* Top-right status badge */}
      <div
        style={{
          position: "absolute",
          top: 12,
          right: 12,
          display: "flex",
          gap: 8,
          alignItems: "center",
        }}
      >
        {status === "live" && rxInfo ? (
          <span
            style={{
              padding: "4px 8px",
              borderRadius: 6,
              fontSize: 11,
              background: "rgba(15, 23, 42, 0.8)",
              color: "#cbd5e1",
              border: "1px solid rgba(255,255,255,0.15)",
            }}
          >
            {rxInfo}
          </span>
        ) : null}
        <span
          style={{
            padding: "4px 10px",
            borderRadius: 999,
            fontSize: 12,
            fontWeight: 700,
            letterSpacing: "0.04em",
            background:
              status === "live"
                ? "#dc2626"
                : status === "connecting" || status === "checking"
                ? "#d97706"
                : "#334155",
            color: "#fff",
          }}
        >
          {status === "live"
            ? "LIVE"
            : status === "offline"
            ? "STREAM OFFLINE"
            : status === "error"
            ? `RECONNECTING (${errorMsg})`
            : "CONNECTING..."}
        </span>

        <button
          type="button"
          onClick={toggleMute}
          style={{
            padding: "4px 10px",
            borderRadius: 6,
            border: "1px solid rgba(255,255,255,0.25)",
            background: "rgba(15, 23, 42, 0.75)",
            color: "#fff",
            fontSize: 12,
          }}
        >
          {isMuted ? "Unmute" : "Mute"}
        </button>

        <button
          type="button"
          onClick={toggleFullscreen}
          style={{
            padding: "4px 10px",
            borderRadius: 6,
            border: "1px solid rgba(255,255,255,0.25)",
            background: "rgba(15, 23, 42, 0.75)",
            color: "#fff",
            fontSize: 12,
          }}
        >
          Fullscreen
        </button>
      </div>

      {/* Offline placeholder */}
      {status === "offline" && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            pointerEvents: "none",
            color: "#94a3b8",
            gap: 6,
          }}
        >
          <div style={{ fontSize: 16, fontWeight: 600 }}>Waiting for broadcaster ({streamId})</div>
          <div style={{ fontSize: 13 }}>Tap &ldquo;Go Live + Rec&rdquo; on your Android phone</div>
        </div>
      )}
    </div>
  );
}
