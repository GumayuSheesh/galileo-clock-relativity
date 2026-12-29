#!/usr/bin/env python3
"""
Group G6C - Numerical Science IF.1204
Check of the model with real data for GSAT0201 (E18), 6 to 8 May 2018.

Data: ESA/ESOC final multi-GNSS products (precise orbit every 5 min, clock every 30 s),
      http://navigation-office.esa.int/products/gnss-products/2000/
  1. The real orbit replaces the Kepler orbit: we integrate the same relativistic rate along it
     and compare the drift and the periodic term with our model.
  2. The real clock of the satellite: ESA has already removed the conventional eccentricity
     correction, so what is left shows if the correction works on a real clock.

Run:  python real_orbit.py     (downloads the files into data/ if they are missing; needs SciPy)
Writes results/real_orbit_summary.txt, results/real_orbit_summary.json, figures/fig10_real_data.png
"""

import gzip
import json
import os
import urllib.request

import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import clock_sim as cs
from clock_sim import GM, C, RE, OMEGA, W0, J2, DAY

BASE_URL = "http://navigation-office.esa.int/products/gnss-products/2000/"
SP3_FILES = [f"ESA0MGNFIN_2018{d}0000_01D_05M_ORB.SP3.gz" for d in (126, 127, 128)]
CLK_FILE = "ESA0MGNFIN_20181270000_01D_30S_CLK.CLK.gz"
SAT = "E18"
DATA = os.path.join(cs.HERE, "data")
A_GSC, E_GSC = 27977.6e3, 0.162


def fetch(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(BASE_URL + name, path)
    return path


def read_sp3(sat):
    """Earth-fixed positions [m] of one satellite, time in seconds from the first epoch."""
    t, pos = [], []
    for day, name in enumerate(SP3_FILES):
        k = -1
        with gzip.open(fetch(name), "rt") as f:
            for line in f:
                if line.startswith("*  "):
                    k += 1
                elif line.startswith("P" + sat):
                    x, y, z = (float(line[4:18]), float(line[18:32]), float(line[32:46]))
                    if k < 288:                       # the last epoch belongs to the next day
                        t.append(day * DAY + k * 300.0)
                        pos.append([x * 1e3, y * 1e3, z * 1e3])
    return np.array(t), np.array(pos)


def read_clk(sat):
    """Satellite clock offset [s] every 30 s for one day (seconds of day, value)."""
    t, v = [], []
    with gzip.open(fetch(CLK_FILE), "rt") as f:
        for line in f:
            if line.startswith("AS " + sat):
                p = line.split()
                t.append(int(p[5]) * 3600 + int(p[6]) * 60 + float(p[7]))
                v.append(float(p[9]))
    return np.array(t), np.array(v)


def to_inertial(t, ecef):
    """Rotate Earth-fixed positions into a non-rotating frame (same axes at t = 0)."""
    ang = OMEGA * t
    c, s = np.cos(ang), np.sin(ang)
    return np.column_stack([c * ecef[:, 0] - s * ecef[:, 1], s * ecef[:, 0] + c * ecef[:, 1], ecef[:, 2]])


def main():
    os.makedirs(cs.RES, exist_ok=True)
    os.makedirs(cs.FIG, exist_ok=True)

    # ---- 1. real orbit ------------------------------------------------------
    t5, ecef = read_sp3(SAT)
    spline = CubicSpline(t5, to_inertial(t5, ecef))
    t = np.arange(t5[0] + 1800.0, t5[-1] - 1800.0, 30.0)       # stay away from the spline ends
    r_vec, v_vec = spline(t), spline(t, 1)
    r = np.linalg.norm(r_vec, axis=1)
    v2 = np.sum(v_vec * v_vec, axis=1)

    a_real = float(np.mean(1.0 / (2.0 / r - v2 / GM)))          # from the orbital energy
    e_real = float((r.max() - r.min()) / (r.max() + r.min()))
    period = cs.period_s(a_real)

    rate = (W0 - GM / r - v2 / 2) / C ** 2
    offset = cs.cumtrap(rate, t)
    n_orbits = int((t[-1] - t[0]) // period)
    whole = (t - t[0]) <= n_orbits * period                     # whole number of orbits
    # drift over a whole number of orbits: end minus start, so the periodic term cancels
    # (a straight-line fit would be biased by the sinusoid)
    span = n_orbits * period
    drift_real = (np.interp(t[0] + span, t, offset) - offset[0]) / span
    drift_model_real = (W0 - 3 * GM / (2 * a_real)) / C ** 2
    drift_model_gsc = (W0 - 3 * GM / (2 * A_GSC)) / C ** 2
    periodic_real = -2.0 * np.sum(r_vec * v_vec, axis=1) / C ** 2      # receiver formula on real orbit
    integ = offset - drift_model_real * (t - t[0])
    integ = integ - np.mean(integ[whole])                               # periodic part of the integration
    amp_integ = float((integ[whole].max() - integ[whole].min()) / 2)
    amp_formula = float((periodic_real.max() - periodic_real.min()) / 2)
    amp_model_gsc = 2 * np.sqrt(GM * A_GSC) * E_GSC / C ** 2
    amp_model_real = 2 * np.sqrt(GM * a_real) * e_real / C ** 2

    # same with J2 in the potential, to see what the monopole model misses on the real orbit
    z = r_vec[:, 2]
    U_j2 = GM / r * (1 - J2 * (RE / r) ** 2 * (3 * (z / r) ** 2 - 1) / 2)
    offset_j2 = cs.cumtrap((W0 - U_j2 - v2 / 2) / C ** 2, t)
    drift_j2 = (np.interp(t[0] + span, t, offset_j2) - offset_j2[0]) / span

    # ---- 2. real clock ------------------------------------------------------
    tc, clk = read_clk(SAT)
    quad = np.polyfit(tc, clk, 2)                                # clock model: bias, rate, ageing
    resid = clk - np.polyval(quad, tc)
    apparent_rate_us_day = float(np.polyfit(tc, clk, 1)[0] * DAY * 1e6)
    # the conventional correction that ESA removed, on the same day
    t_day = tc + DAY                                             # day 127 is the second file
    ok = (t_day >= t[0]) & (t_day <= t[-1])
    rv = np.sum(spline(t_day[ok]) * spline(t_day[ok], 1), axis=1)
    removed = -2.0 * rv / C ** 2

    out = {
        "data": {"satellite": SAT, "orbit_files": SP3_FILES, "clock_file": CLK_FILE,
                 "source": BASE_URL, "span_h": float((t[-1] - t[0]) / 3600), "orbits_used": n_orbits},
        "orbit": {"a_real_km": a_real / 1e3, "e_real": e_real, "period_h": period / 3600,
                  "a_gsc_km": A_GSC / 1e3, "e_gsc": E_GSC,
                  "r_min_km": float(r.min() / 1e3), "r_max_km": float(r.max() / 1e3)},
        "drift_us_day": {"real_orbit_integrated": drift_real * DAY * 1e6,
                         "model_with_real_a": drift_model_real * DAY * 1e6,
                         "model_with_gsc_a": drift_model_gsc * DAY * 1e6,
                         "real_orbit_with_J2": drift_j2 * DAY * 1e6},
        "periodic_ns": {"real_orbit_integrated": amp_integ * 1e9,
                        "real_orbit_formula_2rv": amp_formula * 1e9,
                        "model_with_real_a_e": amp_model_real * 1e9,
                        "model_with_gsc_a_e": amp_model_gsc * 1e9},
        "real_clock": {"apparent_rate_us_day": apparent_rate_us_day,
                       "residual_rms_ns": float(np.std(resid) * 1e9),
                       "residual_peak_ns": float(np.max(np.abs(resid)) * 1e9),
                       "correction_removed_by_esa_peak_ns": float(np.max(np.abs(removed)) * 1e9)},
    }
    o = out
    lines = [
        f"Real data for {SAT} (GSAT0201), 6 to 8 May 2018, ESA/ESOC final products",
        f"  orbit: a = {o['orbit']['a_real_km']:.1f} km, e = {o['orbit']['e_real']:.4f}, "
        f"period {o['orbit']['period_h']:.2f} h  (GSC table: 27977.6 km, 0.162)",
        f"  drift:  real orbit {o['drift_us_day']['real_orbit_integrated']:.3f} us/day, "
        f"model with real a {o['drift_us_day']['model_with_real_a']:.3f}, "
        f"model with GSC a {o['drift_us_day']['model_with_gsc_a']:.3f}, "
        f"real orbit with J2 {o['drift_us_day']['real_orbit_with_J2']:.4f}",
        f"  periodic term (half peak to peak): real orbit {o['periodic_ns']['real_orbit_integrated']:.1f} ns, "
        f"2 r.v/c^2 on real orbit {o['periodic_ns']['real_orbit_formula_2rv']:.1f} ns, "
        f"model with real a, e {o['periodic_ns']['model_with_real_a_e']:.1f} ns, "
        f"model with GSC a, e {o['periodic_ns']['model_with_gsc_a_e']:.1f} ns",
        f"  real clock on 7 May 2018: apparent rate {o['real_clock']['apparent_rate_us_day']:.3f} us/day; "
        f"after a quadratic clock model the residual is rms {o['real_clock']['residual_rms_ns']:.3f} ns, "
        f"peak {o['real_clock']['residual_peak_ns']:.3f} ns "
        f"(correction already removed by ESA: peak {o['real_clock']['correction_removed_by_esa_peak_ns']:.1f} ns)",
    ]
    text = "\n".join(lines)
    with open(os.path.join(cs.RES, "real_orbit_summary.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(cs.RES, "real_orbit_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(text)

    # ---- figure -------------------------------------------------------------
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(2, 1, figsize=(7, 6))
    th = (t - t[0]) / 3600
    ax[0].plot(th, integ * 1e9, label="real orbit (ESA), integrated")
    # Kepler model with GSC values, phase set at the first perigee of the data
    k_per = int(np.argmin(r[: int(period / 30) + 1]))
    oK = cs.kepler_orbit(t - t[k_per], A_GSC, E_GSC)
    ax[0].plot(th, -amp_model_gsc * np.sin(oK["E"]) * 1e9, "k--", lw=1, label="our model (GSC table values)")
    ax[0].set_ylabel("Periodic term [ns]")
    ax[0].set_xlabel("Time from 6 May 2018, 00:30 [h]")
    ax[0].set_title("GSAT0201: relativistic periodic term, real orbit and model")
    ax[0].set_ylim(-450, 650)
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(tc / 3600, resid * 1e9, color="C3", lw=0.8, label="real clock, correction applied by ESA")
    ax[1].plot(tc[ok] / 3600, removed * 1e9, color="grey", lw=1, label="correction that was removed")
    ax[1].set_ylabel("Clock [ns]")
    ax[1].set_xlabel("Time on 7 May 2018 [h]")
    ax[1].set_title("Real hydrogen maser clock of GSAT0201")
    ax[1].set_ylim(-450, 650)
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cs.FIG, "fig10_real_data.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
