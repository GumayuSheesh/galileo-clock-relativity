#!/usr/bin/env python3
"""
Group G6C - Numerical Science IF.1204
Position fix with uncorrected clocks.

c x (clock offset) is an error on one distance, not on the position. Here a receiver in Paris
solves the navigation equations (3 position unknowns + its own clock) with the Galileo
reference constellation, and we look at what each uncorrected effect does to the position.

Cases (the receiver knows nothing about the effect in each case):
  A. every satellite clock has the same relativistic drift, one day without correction
  B. same as A, but GSAT0201 is in the fix (its drift is different: other orbit)
  C. only the eccentricity term of GSAT0201 is not corrected
  D. the Sagnac effect is ignored for every satellite

Simplifications: circular reference orbits from the GSC table, Earth orientation at t = 0 chosen
freely (the geometry is a typical one, not a real date), no atmosphere, no noise.

Run:  python nav_fix.py     (needs clock_sim.py and corrections.py in the same folder)
Writes results/nav_summary.txt, results/nav_summary.json, figures/fig9_position_fix.png
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import clock_sim as cs
from clock_sim import GM, C, OMEGA, W0, DAY
from corrections import geodetic_to_ecef, sagnac_delay

A_GAL, INC_GAL = 29599.8e3, 56.0
A_GSAT, E_GSAT, INC_GSAT = 27977.6e3, 0.162, 49.850
RAAN_GSAT, ARGP_GSAT, M0_GSAT = 52.521, 56.198, 316.069
MIN_ELEV = 10.0
PARIS = (48.85, 2.35)

# GSC reference constellation (reference date 2016-11-21): plane RAAN, first mean anomaly
PLANES = [(317.632, 0.153), (77.632, 15.153), (197.632, 30.153)]


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def nominal_sats_ecef(t):
    """24 nominal Galileo satellites, Earth-fixed coordinates at time t [s]."""
    n = np.sqrt(GM / A_GAL ** 3)
    inc = np.radians(INC_GAL)
    out = []
    for raan_deg, m_first in PLANES:
        for k in range(8):
            u = np.radians(m_first + 45.0 * k) + n * t
            raan = np.radians(raan_deg)
            x_orb, y_orb = A_GAL * np.cos(u), A_GAL * np.sin(u)
            eci = np.array([x_orb * np.cos(raan) - y_orb * np.cos(inc) * np.sin(raan),
                            x_orb * np.sin(raan) + y_orb * np.cos(inc) * np.cos(raan),
                            y_orb * np.sin(inc)])
            out.append(rot_z(-OMEGA * t) @ eci)
    return np.array(out)


def gsat0201(t):
    """GSAT0201: Earth-fixed position and eccentric anomaly at time t [s]."""
    n = np.sqrt(GM / A_GSAT ** 3)
    M = np.radians(M0_GSAT) + n * t
    r_eci, _ = cs.elements_to_state(A_GSAT, E_GSAT, INC_GSAT, RAAN_GSAT, ARGP_GSAT, M)
    E = cs.kepler_E(np.array(np.mod(M, 2 * np.pi)), E_GSAT)
    return rot_z(-OMEGA * t) @ r_eci, float(E)


def elevation_deg(sat, rec, up):
    los = sat - rec
    return np.degrees(np.arcsin(los @ up / np.linalg.norm(los, axis=-1)))


def solve_fix(sats, pseudoranges, x0):
    """Least squares on the navigation equations. Unknowns: x, y, z, c*b."""
    x = np.append(x0, 0.0)
    for _ in range(15):
        d = np.linalg.norm(sats - x[:3], axis=1)
        H = np.hstack([-(sats - x[:3]) / d[:, None], np.ones((len(sats), 1))])
        dx = np.linalg.lstsq(H, pseudoranges - (d + x[3]), rcond=None)[0]
        x = x + dx
        if np.linalg.norm(dx) < 1e-6:
            break
    return x[:3], x[3] / C


def main():
    os.makedirs(cs.RES, exist_ok=True)
    os.makedirs(cs.FIG, exist_ok=True)
    rec = geodetic_to_ecef(*PARIS)
    up = rec / np.linalg.norm(rec)              # close enough for a visibility test
    start = rec + np.array([3000.0, -2000.0, 1000.0])

    drift_gal = (W0 - 3 * GM / (2 * A_GAL)) / C ** 2      # s per s
    drift_gsat = (W0 - 3 * GM / (2 * A_GSAT)) / C ** 2
    ecc_amp = 2 * np.sqrt(GM * A_GSAT) * E_GSAT / C ** 2
    elapsed = DAY                                # one day without any clock correction

    times = np.arange(0.0, DAY, 300.0)
    rows = []
    for t in times:
        sats = nominal_sats_ecef(t)
        vis = elevation_deg(sats, rec, up) >= MIN_ELEV
        sats = sats[vis]
        g_pos, g_E = gsat0201(t)
        g_vis = elevation_deg(g_pos[None, :], rec, up)[0] >= MIN_ELEV
        ranges = np.linalg.norm(sats - rec, axis=1)
        row = {"t_h": t / 3600, "n_sats": int(vis.sum()), "gsat_visible": bool(g_vis)}

        # A: the same clock offset on every satellite
        off = drift_gal * elapsed
        pos, b = solve_fix(sats, ranges - C * off, start)
        row["A_m"] = float(np.linalg.norm(pos - rec))
        row["A_clock_us"] = float(b * 1e6)

        # D: Sagnac ignored (the true travel time contains it, the receiver does not model it)
        sag = sagnac_delay(sats, rec)
        pos, b = solve_fix(sats, ranges - C * sag, start)
        row["D_m"] = float(np.linalg.norm(pos - rec))
        row["D_east_m"] = float((pos - rec) @ np.array([-np.sin(np.radians(PARIS[1])),
                                                         np.cos(np.radians(PARIS[1])), 0.0]))

        if g_vis:
            all_sats = np.vstack([sats, g_pos])
            all_ranges = np.append(ranges, np.linalg.norm(g_pos - rec))
            # B: every clock drifts for one day, GSAT0201 at its own rate
            offs = np.append(np.full(len(sats), drift_gal * elapsed), drift_gsat * elapsed)
            pos, b = solve_fix(all_sats, all_ranges - C * offs, start)
            row["B_m"] = float(np.linalg.norm(pos - rec))
            # C: only the eccentricity term of GSAT0201 is left in
            offs = np.append(np.zeros(len(sats)), -ecc_amp * np.sin(g_E))
            pos, b = solve_fix(all_sats, all_ranges - C * offs, start)
            row["C_m"] = float(np.linalg.norm(pos - rec))
            row["C_range_error_m"] = float(abs(C * ecc_amp * np.sin(g_E)))
        rows.append(row)

    def stats(key):
        v = np.array([r[key] for r in rows if key in r])
        return {"mean": float(v.mean()), "max": float(v.max()), "epochs": int(len(v))}

    summary = {
        "receiver": {"lat_deg": PARIS[0], "lon_deg": PARIS[1], "min_elevation_deg": MIN_ELEV},
        "satellites_in_view": {"min": int(min(r["n_sats"] for r in rows)),
                               "max": int(max(r["n_sats"] for r in rows))},
        "gsat0201_visible_fraction": float(np.mean([r["gsat_visible"] for r in rows])),
        "range_error_one_day_km": {"Galileo nominal": C * drift_gal * elapsed / 1e3,
                                   "GSAT0201": C * drift_gsat * elapsed / 1e3,
                                   "difference_m": C * (drift_gal - drift_gsat) * elapsed},
        "A_common_drift_position_m": stats("A_m"),
        "A_receiver_clock_error_us": stats("A_clock_us") | {
            "value_first_epoch": rows[0]["A_clock_us"]},
        "B_gsat0201_in_fix_position_m": stats("B_m"),
        "C_eccentricity_only_position_m": stats("C_m"),
        "C_range_error_m": stats("C_range_error_m"),
        "D_sagnac_ignored_position_m": stats("D_m"),
        "D_sagnac_east_component_m": {"mean": float(np.mean([r["D_east_m"] for r in rows]))},
    }

    s = summary
    lines = [
        "Position fix in Paris, Galileo reference constellation, one day (every 5 min)",
        f"  satellites above {MIN_ELEV:.0f} deg: {s['satellites_in_view']['min']} to "
        f"{s['satellites_in_view']['max']}, GSAT0201 visible {100 * s['gsat0201_visible_fraction']:.0f} % of the time",
        f"  range error after one day: {s['range_error_one_day_km']['Galileo nominal']:.2f} km (nominal), "
        f"{s['range_error_one_day_km']['GSAT0201']:.2f} km (GSAT0201), "
        f"difference {s['range_error_one_day_km']['difference_m']:.0f} m",
        "",
        f"A. same drift on every satellite:   position error mean {s['A_common_drift_position_m']['mean']:.2e} m, "
        f"max {s['A_common_drift_position_m']['max']:.2e} m; receiver clock wrong by "
        f"{s['A_receiver_clock_error_us']['value_first_epoch']:.2f} us",
        f"B. GSAT0201 in the fix (own drift):  position error mean {s['B_gsat0201_in_fix_position_m']['mean']:.0f} m, "
        f"max {s['B_gsat0201_in_fix_position_m']['max']:.0f} m ({s['B_gsat0201_in_fix_position_m']['epochs']} epochs)",
        f"C. eccentricity term only:           position error mean {s['C_eccentricity_only_position_m']['mean']:.1f} m, "
        f"max {s['C_eccentricity_only_position_m']['max']:.1f} m (range error up to "
        f"{s['C_range_error_m']['max']:.0f} m)",
        f"D. Sagnac ignored:                   position error mean {s['D_sagnac_ignored_position_m']['mean']:.1f} m, "
        f"max {s['D_sagnac_ignored_position_m']['max']:.1f} m (east component mean "
        f"{s['D_sagnac_east_component_m']['mean']:+.1f} m)",
    ]
    text = "\n".join(lines)
    with open(os.path.join(cs.RES, "nav_summary.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(cs.RES, "nav_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(text)

    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    th = np.array([r["t_h"] for r in rows])
    for key, label, style in [("B_m", "B: GSAT0201 in the fix, one day of drift", "o"),
                              ("C_m", "C: eccentricity term of GSAT0201 only", "s"),
                              ("D_m", "D: Sagnac ignored", "-")]:
        v = np.array([r.get(key, np.nan) for r in rows])
        ax.semilogy(th, v, style, ms=3, label=label)
    ax.set_xlabel("Time of day [h]")
    ax.set_ylabel("Position error [m]")
    ax.set_title("Position error of a receiver in Paris")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(cs.FIG, "fig9_position_fix.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
