"""
calibrate_zone.py - Build a SafeArc config for a camera/stream or video by
marking 4 points on the road surface:
    1 near-left   2 near-right   3 far-right   4 far-left
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

LABELS = ["1 near-left", "2 near-right", "3 far-right", "4 far-left"]


def is_youtube_url(raw: str) -> bool:
    low = raw.lower()
    return "youtube.com/" in low or "youtu.be/" in low


def resolve_youtube_stream(url: str) -> str:
    try:
        import yt_dlp
    except ImportError as exc:
        sys.exit("yt-dlp is required for YouTube URLs. Install with: pip install -U yt-dlp")

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "best[ext=mp4]/best",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        stream_url = info.get("url") if info else None
        if not stream_url and info and info.get("requested_formats"):
            stream_url = info["requested_formats"][0].get("url")
        if not stream_url:
            sys.exit(f"could not resolve stream URL from: {url}")
        return stream_url


def parse_source(raw: str):
    if raw.isdigit():
        return int(raw)
    if is_youtube_url(raw):
        print("Resolving YouTube stream URL via yt-dlp...")
        return resolve_youtube_stream(raw)
    return raw


def read_frame(source_raw: str, index: int):
    source = parse_source(source_raw)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"cannot open source: {source_raw}")
    if isinstance(source, str) and not source.startswith(("rtsp://", "http://", "https://")):
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n and index >= n:
            index = max(n // 4, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    if not ok or frame is None:
        sys.exit("could not read a frame from the source")
    return frame, fps


def draw_preview(frame, pts):
    img = frame.copy()
    if len(pts) >= 2:
        cv2.polylines(img, [np.array(pts, np.int32)], len(pts) == 4, (255, 255, 0), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(img, tuple(int(v) for v in p), 6, (0, 0, 255), -1)
        cv2.putText(
            img, LABELS[i], (int(p[0]) + 8, int(p[1]) - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA,
        )
    return img


def click_points(frame):
    h, w = frame.shape[:2]
    scale = min(1.0, 1280.0 / w, 800.0 / h)
    pts = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_mouse)
    while True:
        view = draw_preview(frame, pts)
        if scale < 1:
            view = cv2.resize(view, None, fx=scale, fy=scale)
        msg = f"click {LABELS[len(pts)]}" if len(pts) < 4 else "Enter/s = save, u = undo, q = quit"
        cv2.putText(view, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("calibrate", view)
        k = cv2.waitKey(30) & 0xFF
        if k in (13, ord("s")) and len(pts) == 4:
            break
        if k == ord("u") and pts:
            pts.pop()
        if k in (27, ord("q")):
            cv2.destroyAllWindows()
            sys.exit("cancelled")
    cv2.destroyAllWindows()
    return pts


def validate(pts, shape):
    h, w = shape[:2]
    poly = np.array(pts, np.float32)
    warnings = []
    if any(not (0 <= x < w and 0 <= y < h) for x, y in pts):
        warnings.append("a point is outside the frame")
    area = cv2.contourArea(poly) / float(w * h)
    if area < 0.03:
        warnings.append(f"zone covers only {area:.1%} of the frame: vehicles may be too small to track")
    if not cv2.isContourConvex(poly.reshape(-1, 1, 2).astype(np.int32)):
        warnings.append("polygon is not convex: check the click order 1 near-left, 2 near-right, 3 far-right, 4 far-left")
    if min(pts[0][1], pts[1][1]) < max(pts[2][1], pts[3][1]):
        warnings.append("points 1-2 should be lower in the image (nearer) than points 3-4")
    return warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="Video file path, camera index (0), YouTube link, or RTSP/HTTP URL")
    ap.add_argument("--width-m", type=float, required=True, help="real width of the zone (m)")
    ap.add_argument("--length-m", type=float, required=True, help="real length of the zone (m)")
    ap.add_argument("--out", default="live_site.json")
    ap.add_argument("--frame", type=int, default=30)
    ap.add_argument("--points", nargs=4, metavar="X,Y")
    ap.add_argument("--approach-sign", type=int, choices=(-1, 1), default=-1)
    ap.add_argument("--radius", type=float, default=120.0)
    ap.add_argument("--superelevation", type=float, default=0.06)
    ap.add_argument("--grade", type=float, default=0.0)
    ap.add_argument("--sight", type=float, default=120.0)
    ap.add_argument("--weather", default="dry")
    a = ap.parse_args()
    if a.width_m <= 0 or a.length_m <= 0:
        sys.exit("--width-m and --length-m must be > 0")

    frame, _ = read_frame(a.video, a.frame)
    print(f"frame size: {frame.shape[1]}x{frame.shape[0]} px")
    if a.points:
        pts = [tuple(float(v) for v in p.split(",")) for p in a.points]
    else:
        try:
            pts = click_points(frame)
        except cv2.error:
            sys.exit("no display available: pass --points x1,y1 x2,y2 x3,y3 x4,y4 instead")

    for w in validate(pts, frame.shape):
        print("WARNING:", w)

    cfg = {
        "zone": {
            "pixel_polygon": [[round(x, 1), round(y, 1)] for x, y in pts],
            "width_m": a.width_m,
            "length_m": a.length_m,
        },
        "approach_sign": a.approach_sign,
        "curve": {
            "name": "Live curve",
            "radius_m": a.radius,
            "superelevation": a.superelevation,
            "grade_pct": a.grade,
            "sight_distance_m": a.sight,
        },
        "weather": a.weather,
    }
    out = Path(a.out)
    out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    prev = out.with_name(out.stem + "_preview.png")
    cv2.imwrite(str(prev), draw_preview(frame, pts))
    print(f"wrote {out} and {prev}")


if __name__ == "__main__":
    main()