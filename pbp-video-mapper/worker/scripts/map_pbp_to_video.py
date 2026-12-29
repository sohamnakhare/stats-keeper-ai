""" 
Map play-by-play actions to video timestamps using a scoreboard_track.json.
Specifically designed for FIBA 3 on 3 basketball games, 
but can be adapted for other sports with similar clock-based play-by-play data
"""

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path
from typing import Any


def _clock_str_to_sec(clock: str) -> int:
    minutes, seconds = clock.split(":")
    return int(minutes) * 60 + int(seconds)


def _ms_to_clock_str(ms: int) -> str:
    sec = max(0, round(ms / 1000))
    return f"{sec // 60}:{sec % 60:02d}"


def _format_video_time(sec: float) -> str:
    total = max(0, int(round(sec)))
    m, s = divmod(total, 60)
    return f"{m}:{s:02d}"


def _build_clock_lookup(track: dict[str, Any]) -> tuple[list[int], list[float], dict[str, float]]:
    """Return sorted descending clock_secs, corresponding video_secs, and exact map."""
    c2v = {item["gameClock"]: float(item["videoTimeSec"]) for item in track.get("gameClockToVideo", [])}
    # Sort ascending by clock_sec for bisect
    pairs = sorted((_clock_str_to_sec(k), v) for k, v in c2v.items())
    clock_secs = [p[0] for p in pairs]
    video_secs = [p[1] for p in pairs]
    return clock_secs, video_secs, c2v


def _lookup_video_time(
    rem_ms: int,
    clock_secs: list[int],
    video_secs: list[float],
    c2v: dict[str, float],
) -> tuple[float | None, str]:
    if not clock_secs:
        return None, "unmapped"
    clk = _ms_to_clock_str(rem_ms)
    if clk in c2v:
        return c2v[clk], "exact_clock"

    target_sec = rem_ms / 1000.0
    min_sec, max_sec = clock_secs[0], clock_secs[-1]
    if target_sec < min_sec or target_sec > max_sec:
        return None, "out_of_window"

    idx = bisect.bisect_left(clock_secs, target_sec)
    if idx == 0:
        return video_secs[0], "interpolated_clock"
    if idx >= len(clock_secs):
        return video_secs[-1], "interpolated_clock"

    c_lo, v_lo = clock_secs[idx - 1], video_secs[idx - 1]
    c_hi, v_hi = clock_secs[idx], video_secs[idx]
    if c_hi == c_lo:
        return v_lo, "interpolated_clock"
    ratio = (target_sec - c_lo) / (c_hi - c_lo)
    # Note: lower remaining clock = later in video, so v_lo > v_hi normally
    return round(v_lo + (v_hi - v_lo) * ratio, 2), "interpolated_clock"


def _describe_action(action: dict[str, Any], players: dict[str, dict[str, Any]], teams: dict[str, dict[str, Any]]) -> tuple[str, str]:
    t = action.get("type", "")
    pid = action.get("playerId")
    tid = action.get("teamId")
    player = players.get(pid) if pid else None
    team = teams.get(tid) if tid else None

    who = ""
    if player:
        who = f"{player['firstName']} {player['lastName']} (#{player['jerseyNumber']})"
    elif team:
        who = team["teamName"]

    if t == "ScoreStatActionDto":
        pts = action.get("points") or 1
        if action.get("isFreeThrow"):
            kind = "Made FT" if action.get("isMade") else "Missed FT"
            cat = "made_shot" if action.get("isMade") else "missed_shot"
        elif action.get("isMade"):
            extras = []
            if action.get("isDunk"):
                extras.append("Dunk")
            if action.get("isDrive"):
                extras.append("Drive")
            if action.get("isBuzzerBeater"):
                extras.append("Buzzer Beater")
            suffix = f" ({', '.join(extras)})" if extras else ""
            kind = f"Made {pts}PT{suffix}"
            cat = "made_shot"
        else:
            kind = f"Missed {pts}PT"
            cat = "missed_shot"
        return (f"{kind} — {who}" if who else kind), cat

    if t == "FoulStatActionDto":
        ft = action.get("foulType")
        kind = "Unsportsmanlike Foul" if ft == "FOUL_TYPE_UNSPORSTMANLIKE" else "Foul"
        return (f"{kind} — {who}" if who else kind), "foul"

    if t == "DefensiveReboundStatDto":
        return (f"Defensive Rebound — {who}" if who else "Defensive Rebound"), "rebound"

    if t == "OffensiveReboundStatDto":
        return (f"Offensive Rebound — {who}" if who else "Offensive Rebound"), "rebound"

    if t == "TurnOverStatActionDto":
        return (f"Turnover — {who}" if who else "Turnover"), "turnover"

    if t == "KeyAssistStatActionDto":
        return (f"Key Assist — {who}" if who else "Key Assist"), "assist"

    if t == "StatGameFinalizationActionDto":
        return "Game Finalized", "other"

    return (f"{t} — {who}" if who else t), "other"


def map_pbp_to_video(pbp: dict[str, Any], track: dict[str, Any]) -> dict[str, Any]:
    clock_secs, video_secs, c2v = _build_clock_lookup(track)
    players = {p["id"]: p for p in pbp.get("players", [])}
    teams = {
        pbp["homeTeam"]["teamId"]: pbp["homeTeam"],
        pbp["awayTeam"]["teamId"]: pbp["awayTeam"],
    }

    mapped_actions: list[dict[str, Any]] = []
    for idx, a in enumerate(pbp.get("actions", [])):
        rem_ms = a.get("remainingTime")
        if rem_ms is None:
            continue
        v_sec, v_src = _lookup_video_time(rem_ms, clock_secs, video_secs, c2v)
        if v_sec is None:
            continue

        pid = a.get("playerId")
        tid = a.get("teamId")
        player = players.get(pid) if pid else None
        team = teams.get(tid) if tid else None
        label, category = _describe_action(a, players, teams)

        mapped_actions.append(
            {
                "index": idx,
                "type": a.get("type"),
                "category": category,
                "label": label,
                "videoTimeSec": v_sec,
                "videoTimeFormatted": _format_video_time(v_sec),
                "videoTimeSource": v_src,
                "remainingTimeMs": rem_ms,
                "gameClock": _ms_to_clock_str(rem_ms),
                "pbpTimeSource": a.get("timeSource"),
                "homeTeamScore": a.get("homeTeamScore"),
                "awayTeamScore": a.get("awayTeamScore"),
                "homeTeamFouls": a.get("homeTeamFouls"),
                "awayTeamFouls": a.get("awayTeamFouls"),
                "teamId": tid,
                "teamName": team["teamName"] if team else None,
                "teamNationality": team["teamNationality"] if team else None,
                "playerId": pid,
                "playerName": f"{player['firstName']} {player['lastName']}" if player else None,
                "jerseyNumber": player["jerseyNumber"] if player else None,
                "points": a.get("points"),
                "isMade": a.get("isMade"),
                "isFreeThrow": a.get("isFreeThrow"),
                "foulType": a.get("foulType"),
            }
        )

    readings = track.get("readings", [])
    video_duration_sec = max((r.get("videoTimeSec", 0) for r in readings), default=0)

    return {
        "gameId": pbp.get("gameId"),
        "gameDetails": pbp.get("gameDetails"),
        "homeTeam": pbp.get("homeTeam"),
        "awayTeam": pbp.get("awayTeam"),
        "players": pbp.get("players"),
        "videoPath": track.get("videoPath"),
        "sampleFps": track.get("sampleFps"),
        "trackedWindow": {
            "maxVideoTimeSec": video_duration_sec,
            "highestGameClock": _ms_to_clock_str(clock_secs[-1] * 1000) if clock_secs else None,
            "lowestGameClock": _ms_to_clock_str(clock_secs[0] * 1000) if clock_secs else None,
            "mappedEventCount": len(mapped_actions),
            "totalPbpEvents": len(pbp.get("actions", [])),
        },
        "events": mapped_actions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Map PBP actions to video timestamps.")
    parser.add_argument("--pbp", required=True, help="Path to enriched play-by-play JSON")
    parser.add_argument("--track", required=True, help="Path to scoreboard_track.json")
    parser.add_argument("--output", required=True, help="Output mapped events JSON path")
    args = parser.parse_args()

    pbp = json.loads(Path(args.pbp).read_text(encoding="utf-8"))
    track = json.loads(Path(args.track).read_text(encoding="utf-8"))
    result = map_pbp_to_video(pbp, track)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Mapped {result['trackedWindow']['mappedEventCount']} / "
        f"{result['trackedWindow']['totalPbpEvents']} events -> {out_path}"
    )


if __name__ == "__main__":
    main()
