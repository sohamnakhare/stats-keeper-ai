"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ScoreState } from "@/app/api/score/route";

const today = new Date().toISOString().slice(0, 10);

const INITIAL_SCORE: ScoreState = {
  homeName: "HOME",
  awayName: "AWAY",
  homeScore: 0,
  awayScore: 0,
  period: "Q1",
  note: "LIVE",
  title: `Home vs Away - ${today}`,
  description: `Basketball match 2026 - ${today}`,
  eventTimestamp: 0,
};

export function useSyncedScore(streamId: string, syncDelayMs: number) {
  const [score, setScore] = useState<ScoreState>(INITIAL_SCORE);
  const timersRef = useRef<Set<ReturnType<typeof setTimeout>>>(new Set());
  const delayRef = useRef(syncDelayMs);
  delayRef.current = syncDelayMs;

  useEffect(() => {
    const timers = timersRef.current;
    const es = new EventSource(`/api/score?streamId=${encodeURIComponent(streamId)}`);

    es.onmessage = (event) => {
      try {
        const incoming = JSON.parse(event.data) as ScoreState;
        const delay = Math.max(0, delayRef.current);
        if (delay === 0) {
          setScore(incoming);
          return;
        }
        const timer = setTimeout(() => {
          timers.delete(timer);
          setScore(incoming);
        }, delay);
        timers.add(timer);
      } catch {
        // Ignore malformed SSE payload
      }
    };

    return () => {
      es.close();
      timers.forEach((t) => clearTimeout(t));
      timers.clear();
    };
  }, [streamId]);

  const publishScore = useCallback(
    async (
      patch: Partial<ScoreState> & {
        youtubeBroadcastId?: string;
        youtubeAccessToken?: string;
        syncYoutube?: boolean;
      }
    ) => {
      const res = await fetch("/api/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...patch,
          streamId,
          eventTimestamp: Date.now(),
        }),
      });
      return res.json();
    },
    [streamId]
  );

  return { score, publishScore };
}
