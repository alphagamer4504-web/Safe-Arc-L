"""
live_runner.py - Real-time SafeArc pipeline for a YouTube live stream,
webcam index, RTSP/HTTP camera stream, or video file with automatic
weather detection.

Examples:
    python live_runner.py --source "https://www.youtube.com/watch?v=YOUR_ID" --config yt_site.json --save-video
    python live_runner.py --source 0 --config live_site.json
    python live_runner.py --source rtsp://user:pass@ip:554/stream1 --config live_site.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from alert_engine import AlertConfig, AlertEngine, AutoWeather, draw_hud
from irc_physics import WEATHER_PRESETS, CurveGeometry, compute_safe_speed
from vision_tracker import RoadZone, SpeedTracker, VisibilityAnalyzer, VisibilityConfig

DEFAULT_CURVE = {
    "name": "Live curve",
    "radius_m": 120.0,
    "superelevation": 0.06,
    "grade_pct": 0.0,
    "sight_distance_m": 120.0,
}


def is_youtube_url(raw: str) -> bool:
    low = raw.lower()
    return "youtube.com/" in low or "youtu.be/" in low


def resolve_youtube_stream(url: str) -> str:
    """Extract a direct stream URL from a YouTube watch/live link via yt-dlp."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise SystemExit(
            "yt-dlp is required for YouTube links. Install it with:\n"
            "  pip install -U yt-dlp"
        ) from exc

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "best[ext=mp4]/best",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if not info:
            raise RuntimeError(f"yt-dlp returned no metadata for: {url}")
        stream_url = info.get("url")
        if not stream_url and info.get("requested_formats"):
            stream_url = info["requested_formats"][0].get("url")
        if not stream_url:
            raise RuntimeError(f"Could not extract playable stream URL from: {url}")
        return stream_url


def resolve_source(raw: str):
    """Return int camera index, extracted YouTube stream URL, or string path/URL."""
    if raw.isdigit():
        return int(raw)
    if is_youtube_url(raw):
        print("[SafeArc Live] Resolving YouTube stream URL via yt-dlp...")
        return resolve_youtube_stream(raw)
    return raw


def load_config(
    config_path: Path,
    weather_override: str | None = None,
    ground_point: str | None = None,
) -> dict:
    cfg = {
        "curve": dict(DEFAULT_CURVE),
        "weather": "dry",
        "approach_sign": -1,
        "vision": {},
        "alert": {},
    }
    loaded = json.loads(config_path.read_text(encoding="utf-8"))
    for k, v in loaded.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    if weather_override:
        cfg["weather"] = weather_override
    if ground_point:
        cfg["ground_point"] = ground_point
    return cfg


def check_zone_fit(zone: RoadZone, w: int, h: int) -> None:
    poly = zone.pixel_polygon
    msgs = []
    if (
        np.any(poly[:, 0] < 0)
        or np.any(poly[:, 0] >= w)
        or np.any(poly[:, 1] < 0)
        or np.any(poly[:, 1] >= h)
    ):
        msgs.append(f"zone corners fall outside the {w}x{h} frame")
    frac = cv2.contourArea(poly) / float(max(w * h, 1))
    if frac < 0.03:
        msgs.append(f"zone covers only {frac:.1%} of the {w}x{h} frame")
    if msgs:
        print(
            "WARNING: " + "; ".join(msgs)
            + ". Re-calibrate with calibrate_zone.py if the resolution changed.",
            file=sys.stderr,
        )


def maybe_resize(frame: np.ndarray, max_height: int | None) -> np.ndarray:
    if not max_height or max_height <= 0:
        return frame
    h, w = frame.shape[:2]
    if h <= max_height:
        return frame
    scale = max_height / float(h)
    new_w = max(1, int(round(w * scale)))
    return cv2.resize(frame, (new_w, max_height), interpolation=cv2.INTER_LINEAR)


def run_live(
    source_raw: str,
    cfg: dict,
    out_dir: Path,
    show: bool = True,
    save_video: bool = False,
    auto_weather: bool = True,
    tag: str = "live_yt",
    reconnect_delay_s: float = 2.0,
    max_height: int | None = None,
) -> None:
    if "zone" not in cfg:
        raise SystemExit("Missing 'zone' in config JSON. Run calibrate_zone.py first.")

    zone = RoadZone.from_dict(cfg["zone"])
    geometry = CurveGeometry(**cfg["curve"])
    tracker = SpeedTracker(
        zone,
        approach_sign=cfg.get("approach_sign", -1),
        ground_point=cfg.get("ground_point", "centroid"),
    )
    vis_an = VisibilityAnalyzer(zone, VisibilityConfig(**cfg.get("vision", {})))
    resolver = AutoWeather(cfg["weather"], enabled=auto_weather)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{tag}_audit.csv"
    engine = AlertEngine(csv_path, AlertConfig(**cfg.get("alert", {})))

    is_yt = is_youtube_url(source_raw)
    is_live = (
        source_raw.isdigit()
        or is_yt
        or source_raw.lower().startswith(("rtsp://", "http://", "https://"))
    )

    cap = None
    writer = None
    safe_cache: dict = {}
    checked_fit = False
    t0 = time.monotonic()
    idx = 0
    last_weather = None

    print(
        f"[SafeArc Live] Source: {source_raw} | "
        f"Auto weather detection: {'ON' if auto_weather else 'OFF'}"
    )
    print("[SafeArc Live] Press 'q' or 'Esc' in the video window (or Ctrl+C) to stop.")

    try:
        while True:
            if cap is None:
                try:
                    target = resolve_source(source_raw) if (is_yt or idx == 0) else parse_fallback(source_raw)
                except Exception as exc:
                    if not is_live:
                        raise SystemExit(f"Failed to resolve source: {exc}") from exc
                    print(f"[SafeArc Live] Source resolve error ({exc}), retrying in {reconnect_delay_s:.1f}s...")
                    time.sleep(reconnect_delay_s)
                    continue

                cap = cv2.VideoCapture(target)
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    if not is_live:
                        raise SystemExit(f"Cannot open video source: {source_raw}")
                    print(f"[SafeArc Live] Stream not ready, retrying in {reconnect_delay_s:.1f}s...")
                    time.sleep(reconnect_delay_s)
                    continue

                if not checked_fit:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    if w > 0 and h > 0:
                        if max_height and max_height > 0 and h > max_height:
                            scale = max_height / float(h)
                            w, h = max(1, int(round(w * scale))), max_height
                        check_zone_fit(zone, w, h)
                        checked_fit = True

            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                cap = None
                if not is_live:
                    break
                print("[SafeArc Live] Frame/stream lost, re-resolving and reconnecting...")
                time.sleep(reconnect_delay_s)
                continue

            frame = maybe_resize(frame, max_height)
            t = time.monotonic() - t0
            vis = vis_an.analyze(frame)
            weather = resolver.update(vis.label, t)
            if weather != last_weather:
                print(
                    f"[Weather] t={t:.1f}s | label={vis.label} "
                    f"conf={vis.confidence:.2f} -> weather={weather}"
                )
                last_weather = weather

            if weather not in safe_cache:
                safe_cache[weather] = compute_safe_speed(geometry, weather)
            safe = safe_cache[weather]

            meas = tracker.process(frame, t)
            decision = engine.update(idx, t, vis, safe, meas)

            if save_video or show:
                hud = draw_hud(frame, zone.pixel_polygon, decision, vis, weather, idx, t)
                if save_video:
                    if writer is None:
                        h, w = hud.shape[:2]
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        if not fps or fps <= 1.0 or fps > 120.0:
                            fps = 25.0
                        out_video = out_dir / f"{tag}_hud.mp4"
                        writer = cv2.VideoWriter(
                            str(out_video),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (w, h),
                        )
                    if writer is not None and writer.isOpened():
                        writer.write(hud)
                if show:
                    cv2.imshow("SafeArc Live", hud)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break

            idx += 1
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        engine.close()
        tracker.finalize()
        print(f"[SafeArc Live] Stopped. Audit log saved to {csv_path}")


def parse_fallback(raw: str):
    return int(raw) if raw.isdigit() else raw


def main():
    ap = argparse.ArgumentParser(
        description="SafeArc live runner for YouTube live streams, cameras, or video files."
    )
    ap.add_argument("--source", required=True, help="YouTube link, camera index (0), RTSP/HTTP URL, or file")
    ap.add_argument("--config", required=True, type=Path, help="Calibrated zone/curve JSON config")
    ap.add_argument("--out-dir", type=Path, default=Path("output/live"))
    ap.add_argument("--tag", default="live_yt")
    ap.add_argument("--weather", choices=sorted(WEATHER_PRESETS), help="Base weather preset (default: dry)")
    ap.add_argument("--ground-point", choices=("centroid", "bottom"))
    ap.add_argument("--max-height", type=int, help="Optional frame height cap (e.g. 720) for faster CPU speed")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--no-auto-weather", action="store_true", help="Disable automatic vision weather detection")
    args = ap.parse_args()

    cfg = load_config(
        args.config,
        weather_override=args.weather,
        ground_point=args.ground_point,
    )
    run_live(
        source_raw=args.source,
        cfg=cfg,
        out_dir=args.out_dir,
        show=not args.no_show,
        save_video=args.save_video,
        auto_weather=not args.no_auto_weather,
        tag=args.tag,
        max_height=args.max_height,
    )


if __name__ == "__main__":
    main()