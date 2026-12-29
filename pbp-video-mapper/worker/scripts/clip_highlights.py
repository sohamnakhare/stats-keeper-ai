#!/usr/bin/env python3
"""Clip and concatenate made-shot highlights from scoreboard_track.json."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ScoreEvent:
    """Detected score increase event."""

    video_time_sec: float
    team: str
    prev_score: int
    new_score: int
    points: int


@dataclass
class ClipWindow:
    """Video time window [start, end] in seconds."""

    start: float
    end: float
    events: list[ScoreEvent]


def _confirm_score_series(
    values: list[int | None],
    times: list[float],
    team: str,
    max_jump: int = 10,
) -> list[ScoreEvent]:
    """Detect score increases (+1..+max_jump) confirmed by repeated readings, handling resets."""
    events: list[ScoreEvent] = []
    confirmed: int | None = None
    i = 0
    n = len(values)

    while i < n:
        val = values[i]
        if val is None:
            i += 1
            continue

        # Look ahead at the next few non-None readings to filter single-frame OCR noise.
        lookahead = [v for v in values[i + 1 : i + 6] if v is not None]

        if confirmed is None:
            if lookahead.count(val) >= 1:
                confirmed = val
            i += 1
            continue

        # Handle game/quarter reset (e.g., previous game final 71 -> new game 0, or false spike -> 0).
        if confirmed > 0 and val <= 3 and sum(1 for v in lookahead[:4] if v <= 3) >= 2:
            if val < confirmed:
                confirmed = val
                i += 1
                continue

        delta = val - confirmed
        if 1 <= delta <= max_jump and lookahead.count(val) >= 1:
            events.append(
                ScoreEvent(
                    video_time_sec=times[i],
                    team=team,
                    prev_score=confirmed,
                    new_score=val,
                    points=delta,
                )
            )
            confirmed = val
        i += 1

    return events


def detect_score_events(
    readings: list[dict],
    max_jump: int = 10,
) -> list[ScoreEvent]:
    """Extract sorted score-increase events from scoreboard_track readings."""
    times = [float(r["videoTimeSec"]) for r in readings]
    home_vals = [r.get("homeScore") for r in readings]
    away_vals = [r.get("awayScore") for r in readings]

    events = _confirm_score_series(home_vals, times, "home", max_jump=max_jump)
    events.extend(_confirm_score_series(away_vals, times, "away", max_jump=max_jump))
    events.sort(key=lambda e: e.video_time_sec)
    return events


def build_clip_windows(
    events: list[ScoreEvent],
    pre_sec: float = 8.0,
    post_sec: float = 2.0,
    merge_gap: float = 2.0,
) -> list[ClipWindow]:
    """Convert score events into merged [start, end] clip windows."""
    windows: list[ClipWindow] = []
    for ev in events:
        start = max(0.0, ev.video_time_sec - pre_sec)
        end = ev.video_time_sec + post_sec
        if windows and start <= windows[-1].end + merge_gap:
            windows[-1].end = max(windows[-1].end, end)
            windows[-1].events.append(ev)
        else:
            windows.append(ClipWindow(start=start, end=end, events=[ev]))
    return windows


def render_highlights(
    video_path: Path,
    windows: list[ClipWindow],
    output_path: Path,
) -> None:
    """Cut each window with ffmpeg and concatenate into output_path."""
    if not windows:
        raise ValueError("No highlight windows to render")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pbp_highlights_") as tmp_dir:
        tmp = Path(tmp_dir)
        segment_paths: list[Path] = []
        for idx, win in enumerate(windows):
            seg = tmp / f"seg_{idx:04d}.mp4"
            duration = max(0.5, win.end - win.start)
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{win.start:.3f}",
                "-i",
                str(video_path),
                "-t",
                f"{duration:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(seg),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            segment_paths.append(seg)

        concat_list = tmp / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in segment_paths),
            encoding="utf-8",
        )
        concat_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(output_path),
        ]
        subprocess.run(concat_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clip and merge made-shot highlights from scoreboard_track.json"
    )
    parser.add_argument("--track", type=Path, required=True, help="Path to scoreboard_track.json")
    parser.add_argument("--video", type=Path, help="Override source video path")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("worker/output/highlights.mp4"),
        help="Output highlights MP4 path",
    )
    parser.add_argument("--pre", type=float, default=8.0, help="Seconds before score change")
    parser.add_argument("--post", type=float, default=2.0, help="Seconds after score change")
    parser.add_argument("--merge-gap", type=float, default=2.0, help="Merge clips within N seconds")
    parser.add_argument("--max-jump", type=int, default=10, help="Max valid point jump per score")
    parser.add_argument("--dry-run", action="store_true", help="Print detected clips without rendering")
    args = parser.parse_args()

    track = json.loads(args.track.read_text(encoding="utf-8"))
    video_path = args.video or Path(track["videoPath"])
    readings = track.get("readings", [])

    events = detect_score_events(readings, max_jump=args.max_jump)
    windows = build_clip_windows(
        events, pre_sec=args.pre, post_sec=args.post, merge_gap=args.merge_gap
    )

    print(f"Detected {len(events)} score event(s) -> {len(windows)} highlight clip(s):")
    for idx, win in enumerate(windows, 1):
        desc = ", ".join(
            f"{e.team} +{e.points} ({e.prev_score}->{e.new_score} @ {e.video_time_sec:.1f}s)"
            for e in win.events
        )
        print(f"  {idx:2d}. [{win.start:.1f}s - {win.end:.1f}s] {desc}")

    if args.dry_run or not windows:
        return

    render_highlights(video_path, windows, args.output)
    print(f"Saved highlights video to {args.output}")


if __name__ == "__main__":
    main()
