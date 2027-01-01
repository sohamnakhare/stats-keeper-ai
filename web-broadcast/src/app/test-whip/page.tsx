"use client";

import { useRef, useState } from "react";

const WORKER_URL =
  process.env.NEXT_PUBLIC_WORKER_URL ?? "http://localhost:8787";

export default function TestWhipPage() {
  const [status, setStatus] = useState("Idle");
  const [token, setToken] = useState("");
  const [streamId, setStreamId] = useState("match-1");
  const pcRef = useRef<RTCPeerConnection | null>(null);
  const timerRef = useRef<number | null>(null);
  const locRef = useRef<string | null>(null);

  const startTestStream = async () => {
    setStatus("Starting canvas test stream...");
    const canvas = document.createElement("canvas");
    canvas.width = 1280;
    canvas.height = 720;
    const ctx = canvas.getContext("2d")!;

    let frame = 0;
    timerRef.current = window.setInterval(() => {
      frame += 1;
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, 1280, 720);
      ctx.fillStyle = "#22c55e";
      ctx.font = "bold 48px system-ui";
      ctx.fillText(`WHIP TEST STREAM • ${new Date().toISOString()}`, 80, 320);
      ctx.fillStyle = "#38bdf8";
      ctx.fillText(`Frame #${frame}`, 80, 400);
    }, 33);

    const stream = canvas.captureStream(30);
    const pc = new RTCPeerConnection({
      iceServers: [{ urls: "stun:stun.cloudflare.com:3478" }],
    });
    pcRef.current = pc;

    stream.getTracks().forEach((track) => pc.addTrack(track, stream));

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);

    await new Promise<void>((resolve) => {
      if (pc.iceGatheringState === "complete") return resolve();
      const t = setTimeout(resolve, 500);
      pc.onicegatheringstatechange = () => {
        if (pc.iceGatheringState === "complete") {
          clearTimeout(t);
          resolve();
        }
      };
    });

    const headers: Record<string, string> = { "Content-Type": "application/sdp" };
    if (token.trim()) headers["Authorization"] = `Bearer ${token.trim()}`;

    const res = await fetch(`${WORKER_URL}/whip/${encodeURIComponent(streamId)}`, {
      method: "POST",
      headers,
      body: pc.localDescription!.sdp,
    });

    if (!res.ok) {
      setStatus(`Error ${res.status}: ${await res.text()}`);
      return;
    }

    locRef.current = res.headers.get("Location");
    const answerSdp = await res.text();
    await pc.setRemoteDescription({ type: "answer", sdp: answerSdp });
    setStatus(`Live! Open http://localhost:3000 in another tab.`);
  };

  const stopTestStream = async () => {
    if (timerRef.current) clearInterval(timerRef.current);
    pcRef.current?.close();
    pcRef.current = null;
    if (locRef.current) {
      const headers: Record<string, string> = {};
      if (token.trim()) headers["Authorization"] = `Bearer ${token.trim()}`;
      await fetch(`${WORKER_URL}${locRef.current}`, { method: "DELETE", headers }).catch(() => {});
      locRef.current = null;
    }
    setStatus("Stopped");
  };

  return (
    <main style={{ maxWidth: 640, margin: "40px auto", padding: 20, display: "grid", gap: 12 }}>
      <h1 style={{ fontSize: 20, fontWeight: 700 }}>WHIP Pipeline Self-Test (No Phone Needed)</h1>
      <p style={{ fontSize: 13, color: "#94a3b8" }}>
        Streams a generated 720p30 test card from this browser tab into Cloudflare SFU so you can verify
        http://localhost:3000 independently of the Android app.
      </p>
      <input
        value={streamId}
        onChange={(e) => setStreamId(e.target.value)}
        placeholder="Stream ID (match-1)"
        style={{ padding: 8, background: "#1e293b", color: "#fff", border: "1px solid #334155", borderRadius: 6 }}
      />
      <input
        value={token}
        onChange={(e) => setToken(e.target.value)}
        placeholder="BROADCASTER_TOKEN (leave blank if not set)"
        style={{ padding: 8, background: "#1e293b", color: "#fff", border: "1px solid #334155", borderRadius: 6 }}
      />
      <div style={{ display: "flex", gap: 8 }}>
        <button onClick={startTestStream} style={{ padding: "8px 14px", background: "#16a34a", color: "#fff", border: "none", borderRadius: 6 }}>
          Start Test WHIP
        </button>
        <button onClick={stopTestStream} style={{ padding: "8px 14px", background: "#dc2626", color: "#fff", border: "none", borderRadius: 6 }}>
          Stop
        </button>
      </div>
      <div style={{ fontSize: 13, color: "#cbd5e1" }}>Status: {status}</div>
    </main>
  );
}
