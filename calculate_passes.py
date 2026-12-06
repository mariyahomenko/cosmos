#!/usr/bin/env python3
"""Расчёт пролётов ИСЗ по TLE через SGP4 без Orbitron.
Все времена — UTC. Границы сеанса: пересечение геометрического горизонта 0°.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from sgp4.api import Satrec, jday

EARTH_MU = 398600.4418  # км^3/с^2
WGS84_A = 6378.137      # км
WGS84_F = 1.0 / 298.257223563

@dataclass(frozen=True)
class Site:
    name: str
    lat: float
    lon: float
    height_m: float

@dataclass
class Pass:
    satellite: str
    site: str
    date_utc: str
    rise_utc: str
    max_utc: str
    set_utc: str
    duration_min: float
    max_elevation_deg: float
    rise_azimuth_deg: float
    set_azimuth_deg: float

SITES = [
    Site("Барнаул", 53.3548, 83.7456, 200),
    Site("Мурманск", 68.9585, 33.0827, 50),
    Site("Сингапур", 1.3521, 103.8198, 15),
]


def read_tle(path: Path, wanted: list[str]) -> dict[str, Satrec]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    result = {}
    for i in range(0, len(lines) - 2, 3):
        name = lines[i].strip()
        if name in wanted:
            result[name] = Satrec.twoline2rv(lines[i + 1].strip(), lines[i + 2].strip())
    missing = set(wanted) - set(result)
    if missing:
        raise ValueError(f"Не найдены спутники: {sorted(missing)}")
    return result


def gmst_rad(dt: datetime) -> float:
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute,
                  dt.second + dt.microsecond * 1e-6)
    jd_ut1 = jd + fr  # разница UT1–UTC пренебрежимо мала для учебного расчёта
    t = (jd_ut1 - 2451545.0) / 36525.0
    gmst_sec = (67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * t
                + 0.093104 * t * t - 6.2e-6 * t * t * t)
    return math.radians((gmst_sec % 86400.0) / 240.0)


def observer_ecef(site: Site) -> np.ndarray:
    lat, lon = math.radians(site.lat), math.radians(site.lon)
    h = site.height_m / 1000.0
    e2 = WGS84_F * (2.0 - WGS84_F)
    n = WGS84_A / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    return np.array([
        (n + h) * math.cos(lat) * math.cos(lon),
        (n + h) * math.cos(lat) * math.sin(lon),
        (n * (1.0 - e2) + h) * math.sin(lat),
    ])


def look_angles(sat: Satrec, site: Site, dt: datetime) -> tuple[float, float]:
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute,
                  dt.second + dt.microsecond * 1e-6)
    error, r_teme, _ = sat.sgp4(jd, fr)
    if error != 0:
        raise RuntimeError(f"SGP4 error {error} at {dt.isoformat()}")
    theta = gmst_rad(dt)
    c, s = math.cos(theta), math.sin(theta)
    r_ecef = np.array([c * r_teme[0] + s * r_teme[1],
                       -s * r_teme[0] + c * r_teme[1], r_teme[2]])
    rho = r_ecef - observer_ecef(site)
    lat, lon = math.radians(site.lat), math.radians(site.lon)
    east = -math.sin(lon) * rho[0] + math.cos(lon) * rho[1]
    north = (-math.sin(lat) * math.cos(lon) * rho[0]
             - math.sin(lat) * math.sin(lon) * rho[1]
             + math.cos(lat) * rho[2])
    up = (math.cos(lat) * math.cos(lon) * rho[0]
          + math.cos(lat) * math.sin(lon) * rho[1]
          + math.sin(lat) * rho[2])
    elevation = math.degrees(math.atan2(up, math.hypot(east, north)))
    azimuth = math.degrees(math.atan2(east, north)) % 360.0
    return elevation, azimuth


def elevation(sat: Satrec, site: Site, dt: datetime) -> float:
    return look_angles(sat, site, dt)[0]


def refine_crossing(sat: Satrec, site: Site, left: datetime, right: datetime) -> datetime:
    seconds = brentq(lambda x: elevation(sat, site, left + timedelta(seconds=x)),
                     0.0, (right - left).total_seconds(), xtol=1e-5)
    return left + timedelta(seconds=seconds)


def predict_day(name: str, sat: Satrec, site: Site, start: datetime) -> list[Pass]:
    end = start + timedelta(days=1)
    step = timedelta(seconds=20)
    times = [start + i * step for i in range(int((end - start) / step) + 1)]
    if times[-1] != end:
        times.append(end)
    elevations = [elevation(sat, site, t) for t in times]
    passes = []

    for i in range(len(times) - 1):
        # Начало интервала выше горизонта: учитываем сеанс, начавшийся до 00:00 UTC.
        if i == 0 and elevations[0] >= 0:
            segments = [(times[0], None, 0)]
        else:
            segments = []
        if elevations[i] < 0 <= elevations[i + 1]:
            segments.append((times[i], refine_crossing(sat, site, times[i], times[i + 1]), i))
        for seg_start, rise, idx in segments:
            j = max(i, idx)
            while j + 1 < len(times) and elevations[j + 1] >= 0:
                if elevations[j] >= 0 > elevations[j + 1]:
                    break
                j += 1
            # Ищем первый отрицательный отсчёт после входа в текущий сеанс.
            k = idx
            while k + 1 < len(times) and elevations[k + 1] >= 0:
                k += 1
            if k + 1 < len(times):
                setting = refine_crossing(sat, site, times[k], times[k + 1])
                finish = times[k + 1]
            else:
                setting, finish = end, end
            if rise is None:
                rise = start
            if setting <= rise:
                continue
            opt = minimize_scalar(
                lambda x: -elevation(sat, site, rise + timedelta(seconds=x)),
                bounds=(0.0, (setting - rise).total_seconds()), method="bounded",
                options={"xatol": 1e-5},
            )
            maximum = rise + timedelta(seconds=float(opt.x))
            max_el = elevation(sat, site, maximum)
            rise_az = look_angles(sat, site, rise)[1]
            set_az = look_angles(sat, site, setting)[1]
            passes.append(Pass(
                name, site.name, start.strftime("%d.%m.%Y"),
                rise.isoformat(timespec="seconds"), maximum.isoformat(timespec="seconds"),
                setting.isoformat(timespec="seconds"),
                (setting - rise).total_seconds() / 60.0,
                max_el, rise_az, set_az,
            ))
    # Сегменты не пересекаются; убираем возможные дубли по границам отсчётов.
    unique = {p.rise_utc: p for p in passes}
    return sorted(unique.values(), key=lambda p: p.rise_utc)


def orbital_parameters(sat: Satrec) -> dict[str, float | str]:
    n_rad_s = sat.no_kozai / 60.0  # рад/мин -> рад/с
    a = (EARTH_MU / (n_rad_s ** 2)) ** (1.0 / 3.0)
    return {
        "norad": str(sat.satnum),
        "inclination_deg": math.degrees(sat.inclo),
        "eccentricity": sat.ecco,
        "period_min": 2.0 * math.pi / n_rad_s / 60.0,
        "mean_altitude_km": a - 6378.137,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tle", type=Path, help="Файл TLE на дату расчёта")
    parser.add_argument("--date", default="2026-10-10", help="Дата UTC, YYYY-MM-DD")
    parser.add_argument("--output", type=Path, default=Path("passes.json"))
    parser.add_argument("--threshold", type=float, default=30.0,
                        help="Основной фильтр максимальной высоты, градусы")
    args = parser.parse_args()
    names = ["NOAA 20 (JPSS-1)", "METEOR-M2 3"]
    sats = read_tle(args.tle, names)
    start = datetime.fromisoformat(args.date).replace(tzinfo=timezone.utc)
    all_passes = []
    summary = {}
    for name, sat in sats.items():
        for site in SITES:
            day_passes = predict_day(name, sat, site, start)
            threshold = args.threshold
            selected = [p for p in day_passes if p.max_elevation_deg > threshold]
            if len(selected) < 2:
                threshold = 10.0
                selected = [p for p in day_passes if p.max_elevation_deg > threshold]
            all_passes.extend(selected)
            summary[f"{name} / {site.name}"] = {
                "threshold_deg": threshold,
                "all_horizon_passes": len(day_passes),
                "selected_passes": len(selected),
                "total_duration_min": sum(p.duration_min for p in selected),
                "max_elevation_deg": max((p.max_elevation_deg for p in selected), default=None),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "date_utc": args.date,
        "tle_file": str(args.tle),
        "sites": [asdict(s) for s in SITES],
        "orbital_parameters": {name: orbital_parameters(sat) for name, sat in sats.items()},
        "summary": summary,
        "passes": [asdict(p) for p in all_passes],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(all_passes[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(p) for p in all_passes)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Сохранено: {args.output} и {args.output.with_suffix('.csv')}")

if __name__ == "__main__":
    main()
