"""
vision_tracker.py - Road-zone homography, vehicle tracking/speed, and
live visibility/weather condition detection for SafeArc.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class TrackMeasurement:
    track_id: int
    bbox: Tuple[int, int, int, int]
    world_xy: Tuple[float, float]
    approaching: bool
    speed_kmh: Optional[float]
    speed_conf: float


@dataclass
class VisibilityState:
    confidence: float                      # 0.0 .. 1.0
    label: str                             # CLEAR | HAZE | DARK | GLARE | BLUR


@dataclass
class VisibilityConfig:
    contrast_lo: float = 12.0
    contrast_hi: float = 30.0
    sharp_lo: float = 20.0
    sharp_hi: float = 120.0
    dark_mean_lo: float = 35.0
    bright_mean_hi: float = 225.0
    glare_sat_frac: float = 0.08
    smooth_alpha: float = 0.25


class RoadZone:
    """Maps a 4-point road ground rectangle in pixels to real-world (x_m, y_m)."""

    def __init__(
        self,
        pixel_polygon: Sequence[Sequence[float]],
        width_m: float,
        length_m: float,
    ) -> None:
        poly = np.asarray(pixel_polygon, dtype=np.float32)
        if poly.shape != (4, 2):
            raise ValueError("pixel_polygon must contain 4 (x, y) points")
        if not np.all(np.isfinite(poly)):
            raise ValueError("pixel_polygon points must be finite numbers")
        if width_m is None or width_m <= 0:
            raise ValueError("width_m must be > 0")
        if length_m is None or length_m <= 0:
            raise ValueError("length_m must be > 0")

        self.pixel_polygon: np.ndarray = poly
        self.width_m: float = float(width_m)
        self.length_m: float = float(length_m)

        # Order: 0 near-left, 1 near-right, 2 far-right, 3 far-left
        world_pts = np.array(
            [
                [0.0, 0.0],
                [self.width_m, 0.0],
                [self.width_m, self.length_m],
                [0.0, self.length_m],
            ],
            dtype=np.float32,
        )
        self._H_to_world = cv2.getPerspectiveTransform(self.pixel_polygon, world_pts)
        self._mask_cache: Optional[Tuple[int, int, np.ndarray]] = None

    @classmethod
    def from_dict(cls, data: dict) -> "RoadZone":
        return cls(
            pixel_polygon=data["pixel_polygon"],
            width_m=data["width_m"],
            length_m=data["length_m"],
        )

    def get_mask(self, frame_shape: Tuple[int, ...]) -> np.ndarray:
        h, w = frame_shape[:2]
        if self._mask_cache is not None and self._mask_cache[0] == h and self._mask_cache[1] == w:
            return self._mask_cache[2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(self.pixel_polygon).astype(np.int32)], 255)
        self._mask_cache = (h, w, mask)
        return mask

    def pixel_to_world(self, pt_xy: Tuple[float, float]) -> Tuple[float, float]:
        arr = np.array([[[float(pt_xy[0]), float(pt_xy[1])]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(arr, self._H_to_world)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def touches_edge(self, bbox: Tuple[int, int, int, int], margin_px: int = 3) -> bool:
        x, y, w, h = bbox
        pts = np.array(
            [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            dtype=np.float32,
        )
        dists = np.array(
            [cv2.pointPolygonTest(self.pixel_polygon, (float(px), float(py)), True) for px, py in pts]
        )
        return bool(np.any(np.abs(dists) <= margin_px))


@dataclass
class _Track:
    track_id: int
    bbox: Tuple[int, int, int, int]
    world_xy: Tuple[float, float]
    last_t: float
    samples: List[Tuple[float, float, float]]
    missed: int = 0


class SpeedTracker:
    """MOG2 + road-plane homography tracker estimating vehicle speed in km/h."""

    def __init__(
        self,
        zone: RoadZone,
        approach_sign: int = -1,
        ground_point: str = "centroid",
        min_area_px: int = 180,
        max_match_dist_m: float = 4.5,
        max_missed: int = 4,
    ) -> None:
        self.zone = zone
        self.approach_sign = 1 if approach_sign >= 0 else -1
        self.ground_point = ground_point if ground_point in ("centroid", "bottom") else "centroid"
        self.min_area_px = min_area_px
        self.max_match_dist_m = max_match_dist_m
        self.max_missed = max_missed

        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=250, varThreshold=25, detectShadows=True
        )
        self._tracks: Dict[int, _Track] = {}
        self._next_id = 1
        self._prev_mean_luma: Optional[float] = None

    def _anchor_pixel(self, bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        x, y, w, h = bbox
        cx = x + 0.5 * w
        cy = float(y + h) if self.ground_point == "bottom" else (y + 0.5 * h)
        return cx, cy

    def _estimate_speed_kmh(self, tr: _Track) -> Tuple[Optional[float], float, bool]:
        valid = [(t, ym) for (t, _, ym) in tr.samples]
        if len(valid) < 5:
            return None, 0.0, True

        ts = np.array([p[0] for p in valid], dtype=np.float64)
        ys = np.array([p[1] for p in valid], dtype=np.float64)
        dt_span = float(ts[-1] - ts[0])
        if dt_span < 0.25 or np.allclose(ts, ts[0]):
            return None, 0.0, True

        slope_mps, intercept = np.polyfit(ts, ys, 1)
        signed_speed_mps = float(slope_mps) * self.approach_sign
        approaching = signed_speed_mps > 0.5
        speed_kmh = max(0.0, abs(float(slope_mps)) * 3.6)

        if speed_kmh > 220.0:
            return None, 0.0, approaching

        pred_ys = slope_mps * ts + intercept
        rmse_m = float(np.sqrt(np.mean((ys - pred_ys) ** 2)))
        fit_conf = float(np.clip(1.0 - rmse_m / 1.5, 0.0, 1.0))
        sample_conf = float(np.clip(len(valid) / 15.0, 0.0, 1.0))
        conf = round(0.6 * fit_conf + 0.4 * sample_conf, 3)
        return speed_kmh, conf, approaching

    def process(self, frame: np.ndarray, t: float) -> List[TrackMeasurement]:
        mask = self.zone.get_mask(frame.shape)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray[mask > 0])) if np.any(mask > 0) else float(np.mean(gray))

        if self._prev_mean_luma is not None and abs(mean_luma - self._prev_mean_luma) > 35.0:
            self._prev_mean_luma = mean_luma
            return []
        self._prev_mean_luma = mean_luma

        fg = self._bg.apply(frame)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        fg = cv2.bitwise_and(fg, mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_DILATE, kernel, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Tuple[Tuple[int, int, int, int], Tuple[float, float], bool]] = []
        for cnt in contours:
            if cv2.contourArea(cnt) < self.min_area_px:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 10 or h < 10:
                continue
            bbox = (int(x), int(y), int(w), int(h))
            wx, wy = self.zone.pixel_to_world(self._anchor_pixel(bbox))
            edge_touch = self.zone.touches_edge(bbox)
            detections.append((bbox, (wx, wy), edge_touch))

        matched_tracks = set()
        matched_dets = set()
        pairs: List[Tuple[float, int, int]] = []
        for d_idx, (_, d_xy, _) in enumerate(detections):
            for tid, tr in self._tracks.items():
                dist = float(np.hypot(d_xy[0] - tr.world_xy[0], d_xy[1] - tr.world_xy[1]))
                if dist <= self.max_match_dist_m:
                    pairs.append((dist, tid, d_idx))
        pairs.sort(key=lambda item: item[0])

        for _, tid, d_idx in pairs:
            if tid in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(d_idx)
            bbox, w_xy, edge_touch = detections[d_idx]
            tr = self._tracks[tid]
            tr.bbox = bbox
            tr.world_xy = w_xy
            tr.last_t = t
            tr.missed = 0
            if not edge_touch:
                tr.samples.append((t, w_xy[0], w_xy[1]))
                if len(tr.samples) > 30:
                    tr.samples.pop(0)

        for d_idx, (bbox, w_xy, edge_touch) in enumerate(detections):
            if d_idx in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            samples = [] if edge_touch else [(t, w_xy[0], w_xy[1])]
            self._tracks[tid] = _Track(
                track_id=tid,
                bbox=bbox,
                world_xy=w_xy,
                last_t=t,
                samples=samples,
                missed=0,
            )

        stale_ids = []
        for tid, tr in self._tracks.items():
            if tid not in matched_tracks:
                tr.missed += 1
                if tr.missed > self.max_missed:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracks[tid]

        measurements: List[TrackMeasurement] = []
        for tid, tr in self._tracks.items():
            if tr.missed > 0:
                continue
            speed_kmh, speed_conf, approaching = self._estimate_speed_kmh(tr)
            measurements.append(
                TrackMeasurement(
                    track_id=tid,
                    bbox=tr.bbox,
                    world_xy=tr.world_xy,
                    approaching=approaching,
                    speed_kmh=speed_kmh,
                    speed_conf=speed_conf,
                )
            )
        return measurements

    def finalize(self) -> None:
        self._tracks.clear()


class VisibilityAnalyzer:
    """Scores frame visibility confidence and detects CLEAR / HAZE / DARK / GLARE / BLUR."""

    def __init__(self, zone: RoadZone, cfg: Optional[VisibilityConfig] = None) -> None:
        self.zone = zone
        self.cfg = cfg or VisibilityConfig()
        self._smooth_conf: Optional[float] = None

    def analyze(self, frame: np.ndarray) -> VisibilityState:
        cfg = self.cfg
        mask = self.zone.get_mask(frame.shape)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        roi_pixels = gray[mask > 0]
        if roi_pixels.size == 0:
            roi_pixels = gray.reshape(-1)
            roi_img = gray
        else:
            roi_img = cv2.bitwise_and(gray, gray, mask=mask)

        mean_val = float(np.mean(roi_pixels))
        std_val = float(np.std(roi_pixels))

        h, w = gray.shape[:2]
        norm_scale = np.sqrt((640.0 * 480.0) / max(float(h * w), 1.0))
        lap = cv2.Laplacian(roi_img, cv2.CV_64F)
        sharp_val = float(np.var(lap)) * (norm_scale ** 2)

        glare_frac = float(np.mean(roi_pixels >= 245))

        contrast_score = float(
            np.clip(
                (std_val - cfg.contrast_lo) / max(cfg.contrast_hi - cfg.contrast_lo, 1e-6),
                0.0,
                1.0,
            )
        )
        sharp_score = float(
            np.clip(
                (sharp_val - cfg.sharp_lo) / max(cfg.sharp_hi - cfg.sharp_lo, 1e-6),
                0.0,
                1.0,
            )
        )

        brightness_penalty = 1.0
        if mean_val < cfg.dark_mean_lo:
            brightness_penalty = float(np.clip(mean_val / max(cfg.dark_mean_lo, 1e-6), 0.0, 1.0))
        elif mean_val > cfg.bright_mean_hi:
            brightness_penalty = float(
                np.clip((255.0 - mean_val) / max(255.0 - cfg.bright_mean_hi, 1e-6), 0.0, 1.0)
            )

        glare_penalty = 1.0 - float(np.clip(glare_frac / max(cfg.glare_sat_frac, 1e-6), 0.0, 0.85))
        raw_conf = float(
            np.clip(
                (0.55 * contrast_score + 0.45 * sharp_score) * brightness_penalty * glare_penalty,
                0.0,
                1.0,
            )
        )

        if self._smooth_conf is None:
            self._smooth_conf = raw_conf
        else:
            a = float(np.clip(cfg.smooth_alpha, 0.05, 1.0))
            self._smooth_conf = a * raw_conf + (1.0 - a) * self._smooth_conf

        if glare_frac >= cfg.glare_sat_frac:
            label = "GLARE"
        elif mean_val < cfg.dark_mean_lo:
            label = "DARK"
        elif std_val < cfg.contrast_lo and mean_val >= cfg.dark_mean_lo:
            label = "HAZE"
        elif sharp_val < cfg.sharp_lo:
            label = "BLUR"
        else:
            label = "CLEAR"

        return VisibilityState(confidence=round(float(self._smooth_conf), 3), label=label)