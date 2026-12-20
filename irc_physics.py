"""
irc_physics.py - Highway geometric physics for SafeArc.

Computes a condition-aware dynamic safe curve speed (V_safe) for a horizontal
curve from radius R, superelevation e, longitudinal grade G, sight distance SD,
and weather-adjusted friction, reaction time, and visibility range.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

G_ACCEL = 9.81

# Baseline design parameters (dry pavement, IRC-style planning values)
IRC_LATERAL_FRICTION = 0.15
IRC_LONGITUDINAL_FRICTION = 0.375
IRC_REACTION_TIME_S = 2.5
IRC_E_MAX_PLAIN = 0.07

MIN_ADVISORY_KMH = 10.0
ADVISORY_STEP_KMH = 5.0
V_SEARCH_MAX_KMH = 200.0


@dataclass(frozen=True)
class CurveGeometry:
    """Static geometry of one horizontal curve."""
    radius_m: float
    superelevation: float = 0.06
    grade_pct: float = 0.0
    sight_distance_m: float = 150.0
    name: str = "Curve"

    def __post_init__(self) -> None:
        if not (self.radius_m > 0):
            raise ValueError("radius_m must be > 0")
        if not (-0.05 <= self.superelevation <= 0.12):
            raise ValueError("superelevation must be a fraction in [-0.05, 0.12]")
        if not (-15.0 <= self.grade_pct <= 15.0):
            raise ValueError("grade_pct must be within +/-15 %")
        if not (self.sight_distance_m > 0):
            raise ValueError("sight_distance_m must be > 0")


@dataclass(frozen=True)
class WeatherCondition:
    """Weather / surface modifiers applied to the IRC baseline values."""
    name: str
    lateral_friction_factor: float
    longitudinal_friction_factor: float
    reaction_time_add_s: float = 0.0
    visibility_range_m: Optional[float] = None


WEATHER_PRESETS: Dict[str, WeatherCondition] = {
    "dry":        WeatherCondition("dry",        1.00, 1.00, 0.00, None),
    "wet":        WeatherCondition("wet",        0.60, 0.65, 0.25, None),
    "rain":       WeatherCondition("rain",       0.60, 0.65, 0.25, 200.0),
    "heavy_rain": WeatherCondition("heavy_rain", 0.45, 0.50, 0.50, 120.0),
    "fog":        WeatherCondition("fog",        0.70, 0.75, 0.50, 60.0),
    "dense_fog":  WeatherCondition("dense_fog",  0.60, 0.70, 0.75, 30.0),
    "night":      WeatherCondition("night",      1.00, 1.00, 0.30, 80.0),
    "ice":        WeatherCondition("ice",        0.25, 0.20, 0.50, None),
}


@dataclass(frozen=True)
class SafeSpeedResult:
    v_curve_kmh: float
    v_sight_kmh: float
    v_safe_kmh: float
    advised_kmh: float
    limiting_factor: str
    f_lat: float
    f_long: float
    reaction_time_s: float
    effective_sight_m: float
    ssd_at_safe_m: float
    weather: str
    notes: tuple = ()

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["notes"] = list(self.notes)
        return d


def equilibrium_speed_kmh(radius_m: float, e: float, f_lat: float) -> float:
    total = e + f_lat
    if total <= 0:
        return 0.0
    return math.sqrt(127.0 * radius_m * total)


def stopping_sight_distance_m(
    v_kmh: float, t_r: float, f_long: float, grade_pct: float
) -> float:
    eff = max(f_long + grade_pct / 100.0, 0.05)
    return 0.278 * v_kmh * t_r + (v_kmh ** 2) / (254.0 * eff)


def max_speed_for_sight_kmh(
    sight_m: float, t_r: float, f_long: float, grade_pct: float
) -> float:
    if stopping_sight_distance_m(V_SEARCH_MAX_KMH, t_r, f_long, grade_pct) <= sight_m:
        return V_SEARCH_MAX_KMH
    lo, hi = 0.0, V_SEARCH_MAX_KMH
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if stopping_sight_distance_m(mid, t_r, f_long, grade_pct) <= sight_m:
            lo = mid
        else:
            hi = mid
    return lo


def compute_safe_speed(
    geometry: CurveGeometry,
    weather: WeatherCondition | str = "dry",
) -> SafeSpeedResult:
    if isinstance(weather, str):
        if weather not in WEATHER_PRESETS:
            raise KeyError(
                f"unknown weather '{weather}'. Options: {sorted(WEATHER_PRESETS)}"
            )
        weather = WEATHER_PRESETS[weather]

    f_lat = IRC_LATERAL_FRICTION * weather.lateral_friction_factor
    f_long = IRC_LONGITUDINAL_FRICTION * weather.longitudinal_friction_factor
    t_r = IRC_REACTION_TIME_S + weather.reaction_time_add_s
    sight = geometry.sight_distance_m
    if weather.visibility_range_m is not None:
        sight = min(sight, weather.visibility_range_m)

    v_curve = equilibrium_speed_kmh(geometry.radius_m, geometry.superelevation, f_lat)
    v_sight = max_speed_for_sight_kmh(sight, t_r, f_long, geometry.grade_pct)
    v_safe = max(min(v_curve, v_sight), 0.0)
    limiting = "curve_equilibrium" if v_curve <= v_sight else "sight_distance"
    advised = max(
        MIN_ADVISORY_KMH,
        math.floor(v_safe / ADVISORY_STEP_KMH) * ADVISORY_STEP_KMH,
    )

    notes = []
    if geometry.superelevation > IRC_E_MAX_PLAIN:
        notes.append(
            f"superelevation {geometry.superelevation:.3f} exceeds "
            f"{IRC_E_MAX_PLAIN:.2f} plain-terrain limit"
        )
    if geometry.superelevation > f_lat:
        notes.append(
            "e > available f_lat: slow/stopped vehicles may slide "
            "toward the inside edge on this surface"
        )
    if v_safe < MIN_ADVISORY_KMH:
        notes.append("computed V_safe below 10 km/h; advisory clamped")

    return SafeSpeedResult(
        v_curve_kmh=v_curve,
        v_sight_kmh=v_sight,
        v_safe_kmh=v_safe,
        advised_kmh=advised,
        limiting_factor=limiting,
        f_lat=f_lat,
        f_long=f_long,
        reaction_time_s=t_r,
        effective_sight_m=sight,
        ssd_at_safe_m=stopping_sight_distance_m(
            v_safe, t_r, f_long, geometry.grade_pct
        ),
        weather=weather.name,
        notes=tuple(notes),
    )


def safe_speed_table(geometry: CurveGeometry) -> list[SafeSpeedResult]:
    return [compute_safe_speed(geometry, w) for w in WEATHER_PRESETS]