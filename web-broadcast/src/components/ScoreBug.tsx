"use client";

import type { ScoreState } from "@/app/api/score/route";

export function ScoreBug({ score }: { score: ScoreState }) {
  return (
    <div
      style={{
        position: "absolute",
        left: 16,
        bottom: 16,
        display: "inline-flex",
        alignItems: "stretch",
        borderRadius: 8,
        overflow: "hidden",
        boxShadow: "0 8px 24px rgba(0,0,0,0.55)",
        border: "1px solid rgba(255,255,255,0.18)",
        fontVariantNumeric: "tabular-nums",
        pointerEvents: "none",
        userSelect: "none",
      }}
    >
      <div
        style={{
          background: "#1e293b",
          padding: "6px 12px",
          display: "flex",
          alignItems: "center",
          gap: 8,
        }}
      >
        <span style={{ fontSize: 13, fontWeight: 700, color: "#cbd5e1" }}>
          {score.homeName}
        </span>
        <span style={{ fontSize: 18, fontWeight: 800, color: "#ffffff" }}>
          {score.homeScore}
        </span>
      </div>

      <div
        style={{
          background: "#0f172a",
          padding: "6px 12px",
          display: "flex",
          alignItems: "center",
          gap: 8,
          borderLeft: "1px solid rgba(255,255,255,0.12)",
        }}
      >
        <span style={{ fontSize: 13, fontWeight: 700, color: "#cbd5e1" }}>
          {score.awayName}
        </span>
        <span style={{ fontSize: 18, fontWeight: 800, color: "#ffffff" }}>
          {score.awayScore}
        </span>
      </div>

      <div
        style={{
          background: "#dc2626",
          padding: "6px 10px",
          display: "flex",
          flexDirection: "column",
          justifyContent: "center",
          alignItems: "center",
          minWidth: 52,
        }}
      >
        <span style={{ fontSize: 12, fontWeight: 800, color: "#fff", lineHeight: 1.1 }}>
          {score.period}
        </span>
        {score.note ? (
          <span style={{ fontSize: 10, fontWeight: 600, color: "#fee2e2", lineHeight: 1.1 }}>
            {score.note}
          </span>
        ) : null}
      </div>
    </div>
  );
}
