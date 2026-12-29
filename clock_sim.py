#!/usr/bin/env python3
"""
Group G6C - Numerical Science IF.1204
Simulation checkpoint: how far a Galileo satellite clock drifts from a ground clock
when nobody corrects for relativity.

Model (first order in 1/c^2, coordinate time):
    Delta(t) = tau_sat(t) - tau_ground(t)
    dDelta/dt = [ (U_g + v_g^2/2) - (U_s + v_s^2/2) ] / c^2
        U_s = GM/r         gravitational potential at the satellite (Earth monopole)
        v_s                satellite speed in the Earth-centred inertial frame
        U_g + v_g^2/2 = W0 ground clock on the geoid, equator (W0 = geopotential on the geoid)
Kepler orbit, t = 0 at perigee. Analytic form used as a check:
    Delta(t) = [ K t - 2 sqrt(GM a) e (sin E(t) - sin E(0)) ] / c^2,   K = W0 - 3GM/(2a)
c x Delta is the error on one measured distance (range), not directly on the position:
see nav_fix.py for the position.

Sign: Delta > 0 means the satellite clock is ahead of the ground clock.

Run:  python clock_sim.py     (writes results/ and figures/ next to this file)
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- constants -------------------------------------------------------------
GM = 3.986004418e14        # m^3 s^-2, Earth (WGS84)
C = 299792458.0            # m/s
RE = 6378137.0             # m, WGS84 equatorial radius
OMEGA = 7.2921150e-5       # rad/s, Earth rotation rate
W0 = 62636856.0            # m^2 s^-2, geopotential on the geoid (IERS 2010)
J2 = 1.08262668e-3         # Earth oblateness
DAY = 86400.0
VG2 = (OMEGA * RE) ** 2 / 2.0   # v_g^2/2 for a ground clock on the equator

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")


# ---- orbit -----------------------------------------------------------------
def kepler_E(M, e):
    """Solve Kepler's equation E - e sin E = M (Newton)."""
    E = M + e * np.sin(M)
    for _ in range(60):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E = E - dE
        if np.max(np.abs(dE)) < 1e-14:
            break
    return E


def kepler_orbit(t, a, e, M0=0.0):
    n = np.sqrt(GM / a ** 3)
    M = np.mod(M0 + n * t, 2 * np.pi)
    E = kepler_E(M, e)
    r = a * (1.0 - e * np.cos(E))
    v2_visviva = GM * (2.0 / r - 1.0 / a)
    v2_components = GM * a / r ** 2 * (np.sin(E) ** 2 + (1 - e ** 2) * np.cos(E) ** 2)
    return {"n": n, "E": E, "r": r, "v2": v2_visviva, "v2_comp": v2_components}


def period_s(a):
    return 2 * np.pi * np.sqrt(a ** 3 / GM)


# ---- clock rates -----------------------------------------------------------
def ground_total(ground):
    """U_g + v_g^2/2 for the ground clock (what the satellite is compared against)."""
    if ground == "W0":
        return W0
    if ground == "monopole":   # simple GM/R_E, no J2 bulge
        return GM / RE + VG2
    raise ValueError(ground)


def rate_parts(t, a, e, ground="W0"):
    """Fractional rate contributions (dimensionless) for the satellite minus ground."""
    o = kepler_orbit(t, a, e)
    U_g = ground_total(ground) - VG2          # gravitational part of the ground potential
    f_gr = (U_g - GM / o["r"]) / C ** 2       # general relativity: potential difference
    f_sr = (VG2 - o["v2"] / 2.0) / C ** 2     # special relativity: velocity difference
    return f_gr, f_sr, o


def cumtrap(y, x):
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def slope_us_per_day(t, y):
    p = np.polyfit(t, y, 1)[0]
    return p * DAY * 1e6


# ---- scenarios -------------------------------------------------------------
SCENARIOS = [
    # name, semi-major axis (m), eccentricity, source
    ("GPS (course check)", 26560e3, 0.0, "navipedia GPS space segment"),
    ("Galileo nominal", 29599.8e3, 0.0, "GSC orbital parameters"),
    ("GSAT0201 (E18)", 27977.6e3, 0.162, "GSC orbital parameters"),
    ("GSAT0201, e=0.170", 27977.6e3, 0.170, "CelesTrak TLE, Dec 2026 (sensitivity)"),
]


def run_scenario(name, a, e, source, days=10.0, dt=10.0, ground="W0"):
    t = np.arange(0.0, days * DAY + dt / 2, dt)
    f_gr, f_sr, o = rate_parts(t, a, e, ground)
    num = cumtrap(f_gr + f_sr, t)
    G = ground_total(ground)
    K = G - 3 * GM / (2 * a)
    ana = (K * t - 2 * np.sqrt(GM * a) * e * (np.sin(o["E"]) - np.sin(o["E"][0]))) / C ** 2
    amp_ana = 2 * np.sqrt(GM * a) * e / C ** 2
    drift = slope_us_per_day(t, num)
    res = {
        "name": name,
        "source": source,
        "a_km": a / 1e3,
        "e": e,
        "period_h": period_s(a) / 3600.0,
        "drift_us_per_day_analytic": K / C ** 2 * DAY * 1e6,
        "drift_us_per_day_numeric": drift,
        "gr_us_per_day": slope_us_per_day(t, cumtrap(f_gr, t)),
        "sr_us_per_day": slope_us_per_day(t, cumtrap(f_sr, t)),
        "ecc_amplitude_ns": amp_ana * 1e9,
        "max_numeric_vs_analytic_ns": float(np.max(np.abs(num - ana)) * 1e9),
        "vis_viva_vs_components_rel": float(np.max(np.abs(o["v2"] - o["v2_comp"]) / o["v2"])),
        "pos_error_drift_km_per_day": C * K / C ** 2 * DAY / 1e3,
        "pos_error_amplitude_m": C * amp_ana,
    }
    return res, t, num, ana, o


# ---- J2 sensitivity: propagate the orbit with oblateness -----------------
def accel(r_vec, use_j2):
    x, y, z = r_vec
    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    base = -GM / r ** 3
    if not use_j2:
        return base * r_vec
    fac = 1.5 * J2 * (RE / r) ** 2
    z2 = z * z / r2
    return np.array([
        base * x * (1 + fac * (1 - 5 * z2)),
        base * y * (1 + fac * (1 - 5 * z2)),
        base * z * (1 + fac * (3 - 5 * z2)),
    ])


def potential_U(r_vec):
    """Gravitational potential U = GM/r [1 - J2 (RE/r)^2 P2(sin lat)] (positive convention)."""
    r = np.linalg.norm(r_vec)
    s = r_vec[2] / r
    P2 = (3 * s * s - 1) / 2
    return GM / r * (1 - J2 * (RE / r) ** 2 * P2)


def elements_to_state(a, e, i_deg, raan_deg, argp_deg, M0=0.0):
    """Perifocal -> inertial position and velocity at mean anomaly M0."""
    E = kepler_E(np.array(M0), e)
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    p = a * (1 - e ** 2)
    r = p / (1 + e * np.cos(nu))
    r_pf = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    v_pf = np.sqrt(GM / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])
    i, O, w = np.radians([i_deg, raan_deg, argp_deg])
    def Rz(t):
        return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    def Rx(t):
        return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    R = Rz(O) @ Rx(i) @ Rz(w)
    return R @ r_pf, R @ v_pf


def propagate_rk4(r0, v0, days, dt, use_j2):
    n = int(round(days * DAY / dt))
    rs = np.zeros((n + 1, 3))
    vs = np.zeros((n + 1, 3))
    rs[0], vs[0] = r0, v0
    r, v = r0.copy(), v0.copy()
    for k in range(n):
        k1r, k1v = v, accel(r, use_j2)
        k2r, k2v = v + dt / 2 * k1v, accel(r + dt / 2 * k1r, use_j2)
        k3r, k3v = v + dt / 2 * k2v, accel(r + dt / 2 * k2r, use_j2)
        k4r, k4v = v + dt * k3v, accel(r + dt * k3r, use_j2)
        r = r + dt / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        rs[k + 1], vs[k + 1] = r, v
    t = np.arange(n + 1) * dt
    return t, rs, vs


def j2_check(a, e, i_deg=49.850, raan_deg=52.521, argp_deg=56.198, days=3.0, dt=10.0):
    # Validation of the integrator first: without J2 it must reproduce the Kepler orbit.
    r0, v0 = elements_to_state(a, e, i_deg, raan_deg, argp_deg, 0.0)
    t, rs, vs = propagate_rk4(r0, v0, days, dt, use_j2=False)
    r_kep = kepler_orbit(t, a, e)["r"]
    integrator_err_m = float(np.max(np.abs(np.linalg.norm(rs, axis=1) - r_kep)))

    # Clock comparison with J2 (potential and orbit), same ground reference W0.
    t, rs, vs = propagate_rk4(r0, v0, days, dt, use_j2=True)
    r = np.linalg.norm(rs, axis=1)
    v2 = np.sum(vs * vs, axis=1)
    U_s = np.array([potential_U(x) for x in rs])
    f_j2 = (W0 - U_s - v2 / 2) / C ** 2
    off_j2 = cumtrap(f_j2, t)
    o = kepler_orbit(t, a, e)
    K = W0 - 3 * GM / (2 * a)
    off_kep = (K * t - 2 * np.sqrt(GM * a) * e * (np.sin(o["E"]) - np.sin(o["E"][0]))) / C ** 2
    diff = off_j2 - off_kep
    slope = np.polyfit(t, diff, 1)
    resid = diff - np.polyval(slope, t)
    return {
        "integrator_check_max_r_err_m": integrator_err_m,
        "j2_minus_kepler_slope_ns_per_day": float(slope[0] * DAY * 1e9),
        "j2_minus_kepler_residual_p2p_ns": float((resid.max() - resid.min()) * 1e9),
        "orbit_r_min_km": float(r.min() / 1e3),
        "orbit_r_max_km": float(r.max() / 1e3),
    }, t, diff


# ---- figures ---------------------------------------------------------------
def make_figures(results, traces, j2_t, j2_diff):
    os.makedirs(FIG, exist_ok=True)
    plt.rcParams.update({"font.size": 10})

    # Fig 1: one day, GSAT0201 vs Galileo nominal, and the eccentric residual
    r_g, t_all, num_all, ana_g, o_g = traces["GSAT0201 (E18)"]
    _, t_n_all, num_n_all, _, _ = traces["Galileo nominal"]
    one_day = t_all <= DAY + 1e-6          # figure 1 and 3 show the first day only
    t = t_all[one_day]
    num_g = num_all[one_day]
    num_n = num_n_all[one_day]
    h = t / 3600
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax[0].plot(h, num_g * 1e6, label="GSAT0201 (e = 0.162)")
    ax[0].plot(h, num_n * 1e6, "--", label="Galileo nominal (circular)")
    ax[0].set_ylabel("Satellite minus ground clock [µs]")
    ax[0].set_title("Clock offset over one day, no ground correction")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    K_g = W0 - 3 * GM / (2 * 27977.6e3)              # exact secular rate, not a fit
    drift_line = K_g * t / C ** 2
    ax[1].plot(h, (num_g - drift_line) * 1e9, color="C3")
    ax[1].set_ylabel("GSAT0201 minus linear drift [ns]")
    ax[1].set_xlabel("Time [h]")
    ax[1].set_title("Eccentricity term (periodic at the orbital period)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_offset_1day.png"), dpi=150)
    plt.close(fig)

    # Fig 2: ten days, three orbits compared
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, style in [("GPS (course check)", ":"), ("Galileo nominal", "--"), ("GSAT0201 (E18)", "-")]:
        _, tt, nn, _, _ = traces[key]
        ax.plot(tt / DAY, nn * 1e6, style, label=key)
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Satellite minus ground clock [µs]")
    ax.set_title("Clock offset over ten days (no correction)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_offset_10days.png"), dpi=150)
    plt.close(fig)

    # Fig 3: special relativity and general relativity separately, one day
    f_gr, f_sr, _ = rate_parts(t, 27977.6e3, 0.162)   # same one-day window as figure 1
    cg = cumtrap(f_gr, t) * 1e6
    cs = cumtrap(f_sr, t) * 1e6
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(h, cg, label="general relativity (gravity)")
    ax.plot(h, cs, label="special relativity (speed)")
    ax.plot(h, cg + cs, "k", label="total")
    ax.set_xlabel("Time [h]")
    ax.set_ylabel("Offset contribution [µs]")
    ax.set_title("GSAT0201: separate contributions over one day")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_sr_gr_1day.png"), dpi=150)
    plt.close(fig)

    # Fig 4: range error = c x offset, ten days
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, style in [("Galileo nominal", "--"), ("GSAT0201 (E18)", "-")]:
        _, tt, nn, _, _ = traces[key]
        ax.plot(tt / DAY, C * nn / 1e3, style, label=key)
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Range error c x offset [km]")
    ax.set_title("Error on the measured distance if the clock is not corrected")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_range_error.png"), dpi=150)
    plt.close(fig)

    # Fig 5: J2 sensitivity
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(j2_t / 3600, j2_diff * 1e9, color="C2")
    ax.set_xlabel("Time [h]")
    ax.set_ylabel("J2 minus Kepler offset [ns]")
    ax.set_title("Sensitivity: effect of Earth's oblateness (J2), GSAT0201")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_j2_sensitivity.png"), dpi=150)
    plt.close(fig)


# ---- main ------------------------------------------------------------------
def main():
    os.makedirs(RES, exist_ok=True)
    results, traces = [], {}
    for name, a, e, src in SCENARIOS:
        res, t, num, ana, o = run_scenario(name, a, e, src)
        results.append(res)
        traces[name] = (res, t, num, ana, o)

    # Ground reference sensitivity: W0 (used) vs simple monopole GM/R_E
    mono, _, _, _, _ = run_scenario("Galileo nominal, monopole ground", 29599.8e3, 0.0,
                                    "sensitivity", ground="monopole")
    results.append(mono)

    j2_res, j2_t, j2_diff = j2_check(27977.6e3, 0.162)

    # Save numbers
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump({"scenarios": results, "j2_check": j2_res}, f, indent=2)

    lines = []
    lines.append(f"{'scenario':34s} {'a[km]':>9s} {'e':>6s} {'T[h]':>6s} {'drift[us/d]':>12s} "
                 f"{'GR':>7s} {'SR':>7s} {'ecc amp[ns]':>12s} {'range err[km/d]':>15s}")
    for r in results:
        lines.append(f"{r['name']:34s} {r['a_km']:9.1f} {r['e']:6.3f} {r['period_h']:6.2f} "
                     f"{r['drift_us_per_day_analytic']:12.3f} {r['gr_us_per_day']:7.2f} "
                     f"{r['sr_us_per_day']:7.2f} {r['ecc_amplitude_ns']:12.1f} "
                     f"{r['pos_error_drift_km_per_day']:15.2f}")
    lines.append("")
    lines.append("Checks (per scenario):")
    for r in results:
        lines.append(f"  {r['name']:34s} numeric drift {r['drift_us_per_day_numeric']:.3f} us/d, "
                     f"max |numeric - analytic| {r['max_numeric_vs_analytic_ns']:.2e} ns, "
                     f"vis-viva vs components {r['vis_viva_vs_components_rel']:.1e}")
    lines.append("")
    lines.append("J2 sensitivity (GSAT0201, 3 days):")
    for k, v in j2_res.items():
        lines.append(f"  {k}: {v:.4g}")
    text = "\n".join(lines)
    with open(os.path.join(RES, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)

    # Time series for the group (GSAT0201 and Galileo nominal, 10 days, every 10 min)
    _, t, num_g, ana_g, _ = traces["GSAT0201 (E18)"]
    _, _, num_n, _, _ = traces["Galileo nominal"]
    idx = np.arange(0, len(t), 60)
    arr = np.column_stack([t[idx] / 3600, num_g[idx] * 1e6, num_n[idx] * 1e6, C * num_g[idx] / 1e3])
    np.savetxt(os.path.join(RES, "offset_10days.csv"), arr, delimiter=",",
               header="t_hours,GSAT0201_offset_us,Galileo_nominal_offset_us,GSAT0201_range_error_km",
               comments="", fmt="%.6f")

    make_figures(results, traces, j2_t, j2_diff)
    print("\nWritten: results/summary.json, results/summary.txt, results/offset_10days.csv, figures/*.png")


if __name__ == "__main__":
    main()
