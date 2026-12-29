#!/usr/bin/env python3
"""
Group G6C - Numerical Science IF.1204
Second part of the simulation: the corrections and extra checks.

  1. Eccentricity correction of the Galileo/GPS documentation (dt_r = F e sqrt(A) sin E)
     applied to the simulated GSAT0201 clock, on a Kepler orbit and on an orbit with J2.
  2. Drift as a function of the orbit radius (where speed and gravity cancel).
  3. Factory frequency offset (GPS 10.23 MHz) and the Galileo value.
  4. Step-size test of the numerical integration.
  5. Ground clock at another latitude (equator, Paris, pole).
  6. Sagnac effect for a receiver on the rotating Earth.

Run:  python corrections.py     (needs clock_sim.py in the same folder)
Writes results/corrections_summary.txt, results/corrections_summary.json, figures/fig6..fig8.
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import clock_sim as cs
from clock_sim import GM, C, RE, OMEGA, W0, DAY

A_GSAT, E_GSAT = 27977.6e3, 0.162          # GSC reference orbit, GSAT0201
A_GAL, A_GPS = 29599.8e3, 26560e3
F_ICD = -4.442807309e-10                   # s / sqrt(m), Galileo OS SIS ICD and IS-GPS-200
WGS84_F = 1 / 298.257223563


# ---- 1. eccentricity correction ---------------------------------------------
def ecc_correction_kepler(days=10.0, dt=10.0):
    """Simulated clock on the Kepler orbit, then the ICD correction is removed from it."""
    t = np.arange(0.0, days * DAY + dt / 2, dt)
    f_gr, f_sr, o = cs.rate_parts(t, A_GSAT, E_GSAT)
    offset = cs.cumtrap(f_gr + f_sr, t)                       # what the satellite clock does
    drift = (W0 - 3 * GM / (2 * A_GSAT)) / C ** 2 * t         # constant rate (clock model)
    periodic = offset - drift
    dt_r = F_ICD * E_GSAT * np.sqrt(A_GSAT) * np.sin(o["E"])  # receiver formula
    residual = periodic - dt_r
    return t, periodic, dt_r, residual


def ecc_correction_j2(days=6.0, dt=10.0):
    """Same test on an orbit propagated with J2. The receiver uses dt_r = -2 r.v / c^2,
    which is the same formula written with position and velocity."""
    r0, v0 = cs.elements_to_state(A_GSAT, E_GSAT, 49.850, 52.521, 56.198, 0.0)
    t, rs, vs = cs.propagate_rk4(r0, v0, days, dt, use_j2=True)
    v2 = np.sum(vs * vs, axis=1)
    U = np.array([cs.potential_U(x) for x in rs])
    offset = cs.cumtrap((W0 - U - v2 / 2) / C ** 2, t)
    dt_r = -2.0 * np.sum(rs * vs, axis=1) / C ** 2
    corrected = offset - dt_r
    # the ground segment removes a constant rate and a bias (clock model af0, af1)
    p = np.polyfit(t, corrected, 1)
    residual = corrected - np.polyval(p, t)
    before = offset - np.polyval(np.polyfit(t, offset, 1), t)
    return t, before, residual


# ---- 2. drift against orbit radius -----------------------------------------
def drift_us_day(a):
    return (W0 - 3 * GM / (2 * a)) / C ** 2 * DAY * 1e6


def gr_sr_us_day(a):
    vg2 = (OMEGA * RE) ** 2 / 2
    gr = (W0 - vg2 - GM / a) / C ** 2 * DAY * 1e6
    sr = (vg2 - GM / (2 * a)) / C ** 2 * DAY * 1e6
    return gr, sr


# ---- 4. step-size test ------------------------------------------------------
def step_size_test(steps=(1.0, 10.0, 60.0, 300.0, 900.0), days=10.0):
    out = []
    for dt in steps:
        t = np.arange(0.0, days * DAY + dt / 2, dt)
        f_gr, f_sr, o = cs.rate_parts(t, A_GSAT, E_GSAT)
        num = cs.cumtrap(f_gr + f_sr, t)
        K = W0 - 3 * GM / (2 * A_GSAT)
        ana = (K * t - 2 * np.sqrt(GM * A_GSAT) * E_GSAT * (np.sin(o["E"]) - np.sin(o["E"][0]))) / C ** 2
        out.append({"dt_s": dt, "max_error_ns": float(np.max(np.abs(num - ana)) * 1e9)})
    return out


# ---- 5. ground clock at another latitude ----------------------------------
def ground_split(lat_deg, a):
    """Speed and gravity parts for a sea-level clock at latitude lat (total stays W0)."""
    lat = np.radians(lat_deg)
    e2 = WGS84_F * (2 - WGS84_F)
    N = RE / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    v = OMEGA * N * np.cos(lat)                 # speed of the ground clock
    vg2 = v ** 2 / 2
    gr = (W0 - vg2 - GM / a) / C ** 2 * DAY * 1e6
    sr = (vg2 - GM / (2 * a)) / C ** 2 * DAY * 1e6
    return {"lat_deg": lat_deg, "ground_speed_m_s": float(v), "gr_us_day": float(gr),
            "sr_us_day": float(sr), "total_us_day": float(gr + sr)}


# ---- 6. Sagnac effect -------------------------------------------------------
def geodetic_to_ecef(lat_deg, lon_deg, h=0.0):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    e2 = WGS84_F * (2 - WGS84_F)
    N = RE / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.array([(N + h) * np.cos(lat) * np.cos(lon),
                     (N + h) * np.cos(lat) * np.sin(lon),
                     (N * (1 - e2) + h) * np.sin(lat)])


def sagnac_delay(sat, rec):
    """Sagnac term in Earth-fixed coordinates [s]: the receiver moves east while the signal
    travels, so the real travel time is distance/c MINUS this value (positive for a
    satellite to the east of the receiver)."""
    return OMEGA * (rec[..., 0] * sat[..., 1] - rec[..., 1] * sat[..., 0]) / C ** 2


def sagnac_max(lat_deg, radius, incl_deg, min_elev_deg=5.0):
    rec = geodetic_to_ecef(lat_deg, 0.0)
    up = np.array([np.cos(np.radians(lat_deg)), 0.0, np.sin(np.radians(lat_deg))])
    lats = np.radians(np.arange(-incl_deg, incl_deg + 0.01, 0.5))
    lons = np.radians(np.arange(-180.0, 180.0, 0.5))
    LA, LO = np.meshgrid(lats, lons)
    sat = radius * np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], axis=-1)
    los = sat - rec
    elev = np.degrees(np.arcsin(np.sum(los * up, axis=-1) / np.linalg.norm(los, axis=-1)))
    d = np.abs(sagnac_delay(sat, rec))
    d[elev < min_elev_deg] = 0.0
    return float(d.max())


# ---- main ------------------------------------------------------------------
def main():
    os.makedirs(cs.RES, exist_ok=True)
    os.makedirs(cs.FIG, exist_ok=True)
    plt.rcParams.update({"font.size": 10})
    out = {}
    lines = []

    # 1. eccentricity correction
    t, periodic, dt_r, res_k = ecc_correction_kepler()
    tj, before_j, res_j = ecc_correction_j2()
    out["ecc_correction"] = {
        "before_peak_ns": float(np.max(np.abs(periodic)) * 1e9),
        "kepler_after_max_ns": float(np.max(np.abs(res_k)) * 1e9),
        "j2_before_peak_ns": float(np.max(np.abs(before_j)) * 1e9),
        "j2_after_peak_ns": float(np.max(np.abs(res_j)) * 1e9),
        "j2_after_rms_ns": float(np.std(res_j) * 1e9),
        "j2_after_range_error_cm": float(np.max(np.abs(res_j)) * C * 100),
    }
    e = out["ecc_correction"]
    lines += ["1. Eccentricity correction (GSAT0201, a = 27977.6 km, e = 0.162)",
              f"   periodic term before correction: peak {e['before_peak_ns']:.1f} ns",
              f"   Kepler orbit, after dt_r = F e sqrt(A) sin E: max {e['kepler_after_max_ns']:.2e} ns",
              f"   orbit with J2, after dt_r = -2 r.v/c^2 and a fitted clock rate: "
              f"peak {e['j2_after_peak_ns']:.3f} ns, rms {e['j2_after_rms_ns']:.3f} ns "
              f"({e['j2_after_range_error_cm']:.1f} cm of range)", ""]

    fig, ax = plt.subplots(2, 1, figsize=(7, 6))
    m = t <= 2 * DAY
    ax[0].plot(t[m] / 3600, periodic[m] * 1e9, label="simulated clock (drift removed)")
    ax[0].plot(t[m] / 3600, dt_r[m] * 1e9, "k--", lw=1, label="receiver formula $F e \\sqrt{A} \\sin E$")
    ax[0].set_ylabel("Periodic term [ns]")
    ax[0].set_title("GSAT0201: eccentricity term and the correction formula")
    ax[0].set_ylim(-450, 650)
    ax[0].legend(loc="upper right")
    ax[0].grid(alpha=0.3)
    mj = tj <= 2 * DAY
    ax[1].plot(tj[mj] / 3600, res_j[mj] * 1e12, color="C3")
    ax[1].set_ylabel("What is left [ps]")
    ax[1].set_xlabel("Time [h]")
    ax[1].set_title("After the correction, on an orbit with J2 (1 ps = 0.3 mm)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cs.FIG, "fig6_ecc_correction.png"), dpi=150)
    plt.close(fig)

    # 2. drift against radius
    a_zero = 3 * GM / (2 * W0)
    marks = [("ISS", RE + 415e3), ("GPS", A_GPS), ("Galileo", A_GAL), ("Geostationary", 42164e3)]
    out["drift_vs_radius"] = {
        "zero_drift_radius_km": a_zero / 1e3,
        "zero_drift_altitude_km": (a_zero - RE) / 1e3,
        "marks_us_day": {name: float(drift_us_day(a)) for name, a in marks},
    }
    lines += ["2. Drift against orbit radius (circular orbits)",
              f"   speed and gravity cancel at radius {a_zero / 1e3:.0f} km "
              f"(altitude {(a_zero - RE) / 1e3:.0f} km)"]
    for name, a in marks:
        lines.append(f"   {name:14s} a = {a / 1e3:8.0f} km   drift {drift_us_day(a):+8.2f} us/day")
    lines.append("")

    a = np.linspace(RE + 200e3, 45000e3, 600)
    gr, sr = gr_sr_us_day(a)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    alt = (a - RE) / 1e3
    ax.plot(alt, gr, label="gravity (general relativity)")
    ax.plot(alt, sr, label="speed (special relativity)")
    ax.plot(alt, gr + sr, "k", lw=2, label="total")
    ax.axhline(0, color="grey", lw=0.8)
    for name, am in marks:
        ax.plot((am - RE) / 1e3, drift_us_day(am), "o", color="C3")
        ax.annotate(name, ((am - RE) / 1e3, drift_us_day(am)), textcoords="offset points",
                    xytext=(6, -12), fontsize=9)
    ax.plot((a_zero - RE) / 1e3, 0, "s", color="k")
    ax.annotate(f"no drift at {(a_zero - RE) / 1e3:.0f} km", ((a_zero - RE) / 1e3, 0),
                textcoords="offset points", xytext=(8, 8), fontsize=9)
    ax.set_xlabel("Altitude of a circular orbit [km]")
    ax.set_ylabel("Satellite clock rate [µs/day]")
    ax.set_title("Clock drift against altitude (clock on the ground as reference)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cs.FIG, "fig7_drift_vs_altitude.png"), dpi=150)
    plt.close(fig)

    # 3. factory offset
    frac_gps = -(W0 - 3 * GM / (2 * A_GPS)) / C ** 2
    frac_gal = -(W0 - 3 * GM / (2 * A_GAL)) / C ** 2
    out["factory_offset"] = {
        "gps_fraction": frac_gps, "gps_fraction_ICD": -4.4647e-10,
        "gps_frequency_Hz": 10.23e6 * (1 + frac_gps), "gps_frequency_ICD_Hz": 10229999.99543,
        "galileo_fraction": frac_gal, "galileo_fraction_Mudrak2015": -4.7219e-10,
    }
    lines += ["3. Factory frequency offset",
              f"   GPS: fraction {frac_gps:.4e} (IS-GPS-200: -4.4647e-10), "
              f"10.23 MHz becomes {10.23e6 * (1 + frac_gps):.5f} Hz (IS-GPS-200: 10229999.99543 Hz)",
              f"   Galileo: fraction {frac_gal:.4e} (Mudrak et al. 2015: -4.7219e-10), "
              f"not applied on board", ""]

    # 4. step size
    out["step_size"] = step_size_test()
    lines.append("4. Step-size test (GSAT0201, 10 days, numerical sum against closed formula)")
    for s in out["step_size"]:
        lines.append(f"   dt = {s['dt_s']:6.0f} s   max error {s['max_error_ns']:.3e} ns")
    lines.append("")

    # 5. latitude of the ground clock
    out["ground_latitude"] = [ground_split(lat, A_GAL) for lat in (0.0, 48.85, 90.0)]
    lines.append("5. Ground clock latitude (Galileo nominal orbit, sea level)")
    for g in out["ground_latitude"]:
        lines.append(f"   lat {g['lat_deg']:5.2f} deg  ground speed {g['ground_speed_m_s']:6.1f} m/s  "
                     f"gravity {g['gr_us_day']:+.3f}  speed {g['sr_us_day']:+.3f}  "
                     f"total {g['total_us_day']:+.3f} us/day")
    lines.append("")

    # 6. Sagnac
    sag = {}
    for name, radius, incl in [("GPS", A_GPS, 55.0), ("Galileo", A_GAL, 56.0),
                               ("GSAT0201 apogee", A_GSAT * (1 + E_GSAT), 49.85)]:
        for place, lat in [("equator", 0.0), ("Paris", 48.85)]:
            d = sagnac_max(lat, radius, incl)
            sag[f"{name}, {place}"] = {"max_ns": d * 1e9, "max_m": d * C}
    out["sagnac"] = sag
    lines.append("6. Sagnac effect, largest value for a satellite above 5 deg elevation")
    for k, v in sag.items():
        lines.append(f"   {k:26s} {v['max_ns']:6.1f} ns  ({v['max_m']:5.1f} m)")
    lines.append("")

    # figure 8: step size
    fig, ax = plt.subplots(figsize=(6, 3.6))
    dts = [s["dt_s"] for s in out["step_size"]]
    errs = [s["max_error_ns"] for s in out["step_size"]]
    ax.loglog(dts, errs, "o-", label="simulation")
    ax.loglog(dts, errs[-1] * (np.array(dts) / dts[-1]) ** 2, "k--", lw=1, label="slope 2 (trapezoid rule)")
    ax.set_xlabel("Time step [s]")
    ax.set_ylabel("Max error after 10 days [ns]")
    ax.set_title("Step-size test, GSAT0201")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(cs.FIG, "fig8_step_size.png"), dpi=150)
    plt.close(fig)

    text = "\n".join(lines)
    with open(os.path.join(cs.RES, "corrections_summary.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(cs.RES, "corrections_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(text)


if __name__ == "__main__":
    main()
