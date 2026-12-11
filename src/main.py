"""
droplet_crossover_rh.py
=======================

Condensation vs. collision-coalescence "crossover" study with PySDM's
1-D kinematic (KiD-type) framework, sweeping:
    (1) updraft velocity w
    (2) initial ambient relative humidity  (via a scale factor on the vapour profile)
    (3) collision efficiency E
and plotting W&H Fig. 6.15-style radius-vs-time curves for each sweep.

Changes from droplet_crossover.py
---------------------------------
* The p0 / air-density sweep is replaced by an initial-humidity sweep.  With
  the RICO potential-temperature and vapour profiles held fixed, changing p0
  mostly moved cloud base and could make the initial air supersaturated
  (RH up to ~114-119 % at 960-970 hPa).  Scaling the vapour profile changes RH
  cleanly, with temperature and pressure unchanged.
* Only the sweep figure (fig2_sweeps_fig6_15.png) is produced.
* The cache key now includes every input that changes the simulation.
* A radius statistic is only plotted when enough super-droplets are activated,
  which removes the misleading single-super-droplet points at t = 0.

How it works, in one paragraph
------------------------------
For every parameter combination it runs PySDM's Shipway & Hill (2012) "warm1"
kinematic column TWICE:
    (a) precip=False  -> condensation only (no collisions, no sedimentation)
    (b) precip=True   -> condensation + collision/coalescence + sedimentation
Super-droplet attributes (radius, multiplicity, position) are saved every
SAVE_EVERY seconds.  From them it builds radius-vs-time curves (analogues of
W&H Fig. 6.15 curves (a) and (b)), detects when the collision run departs from
the condensation-only run, and reads off the crossover radius.  A summary CSV
also lists an analytic crossover radius from setting W&H eq. 6.21 equal to
eq. 6.28.

Requirements:  pip install PySDM-examples    (tested with PySDM 3.1.1, Dec 2026)

Usage
-----
    python droplet_crossover_rh.py            # full resolution (slow)
    python droplet_crossover_rh.py --quick    # coarse, short runs for debugging
    python droplet_crossover_rh.py --clear    # delete cached runs and recompute

!!! Judgement calls you may want to revisit are tagged with "CHOICE:" !!!
"""

import argparse
import hashlib
import json
import os
import pickle
import shutil

# PySDM & PyMPDATA don't work with Intel TBB threading; 'workqueue' is the safe layer.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import matplotlib
import numpy as np

matplotlib.use("Agg")  # write files, no GUI needed; remove if running interactively
import matplotlib.pyplot as plt
from PySDM.dynamics.collisions.collision_kernels import Geometric, Hydrodynamic
from PySDM.physics import si
from PySDM_examples.featured.Shipway_and_Hill_2012 import Settings, Simulation

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

OUT_DIR = "output_crossover_rh"

# ---- baseline case ----------------------------------------------------------
# CHOICE: qv_scale = 0.95 so that even the baseline starts below saturation.
# (Unscaled RICO profiles at p0 = 990 hPa start at ~104 % RH near 750 m.)
BASELINE = {
    "w": 2.0,  # [m/s] peak updraft at z = 0 (half-sine, ends at t = 600 s)
    "qv_scale": 0.925,  # multiplies the RICO vapour mixing ratio profile -> initial RH
    "E": "0.75",  # collision efficiency: a number as a string, or "hydrodynamic"
}

# ---- one-at-a-time sweeps around the baseline ----------------------------------
# CHOICE: one-at-a-time sweeps rather than a full grid (5 condensation-only +
# 7 collision runs in total; the condensation-only runs are shared across E).
SWEEPS = {
    "w": [1.0, 2.0, 3.0],  # m/s
    # Peak initial RH ~94 / ~97 / ~99 %.  In testing, qv_scale = 0.85 (RH0 ~89 %)
    # never reached saturation within the 600 s updraft at w = 2 m/s: no cloud.
    # Drier cases need a longer or stronger updraft (see t_1 in the PySDM Settings).
    "qv_scale": [0.90, 0.925, 0.95],
    "E": ["0.5", "0.75", "1.0"],  # add "hydrodynamic" for Berry (1967) size-dependent E
}

# ---- fixed inputs ---------------------------------------------------------------
P0 = 990 * si.hPa  # surface pressure (not swept any more)
N_CCN_STP = 50 / si.cm**3  # aerosol concentration at STP (marine, RICO-like).
# Probably controls the crossover more than any swept
# parameter -- held fixed; say so in the write-up.
KAPPA = 0.9  # aerosol hygroscopicity (same as PySDM notebook)

# ---- numerics ---------------------------------------------------------------------
FULL_NUMERICS = {
    "n_sd_per_gridbox": 128,
    "dt": 5 * si.s,
    "dz": 50 * si.m,
    "t_max": 60 * si.minutes,
}
QUICK_NUMERICS = {
    "n_sd_per_gridbox": 24,
    "dt": 10 * si.s,
    "dz": 100 * si.m,
    "t_max": 40 * si.minutes,
}
SAVE_EVERY = 60 * si.s  # how often super-droplet attributes are stored

# ---- diagnostics (applied AFTER loading results, so not part of the cache key) ----
R_ACTIVATED = 1 * si.um  # CHOICE: particles larger than this count as "cloud droplets"
Z_MIN = 0 * si.m  # ignore the particle reservoir below z = 0 (inflow region)
MIN_SD = 5  # CHOICE: need at least this many activated super-droplets
# before a radius statistic is plotted (avoids noisy
# single-super-droplet points, e.g. at t = 0)

# CHOICE: operational crossover definition (see `crossover_from_model`).
#   r_a(t): 99th number-percentile radius of cloud droplets, condensation-only
#           run  -> curve (a), the biggest "typical" droplets (the collectors).
#   r_b(t): mass-weighted 90th percentile radius (90 % of liquid mass is in
#           smaller drops).  Rain is rare by number but dominates mass once
#           collection starts, so this statistic reacts early -> curve (b).
#   t*:     first save time with r_b(collision run) > DEPARTURE_FACTOR * r_b(cond. run)
#   r_x:    r_a(t*), the radius condensation has reached when collection takes over
#           (the dotted lines in Fig. 6.15).
# CAVEAT: the updraft stops at t = 600 s, so condensation growth stops and r_a
# goes flat after ~10 min.  Onsets later than that all give the same r_x, so
# also report t* (it is in the CSV).
DEPARTURE_FACTOR = 1.1

# ---- constants for the analytic estimate (W&H Ch. 6) ------------------------------
RHO_L = 1000.0  # liquid water density [kg m^-3]
D_VAP = 2.4e-5  # vapour diffusion coefficient in air [m^2 s^-1]
ETA_AIR = 1.8e-5  # dynamic viscosity of air [kg m^-1 s^-1]
G_ACC = 9.81  # [m s^-2]
K_STOKES = 2.0 / 9.0 * G_ACC * RHO_L / ETA_AIR  # v = k r^2 (eq. 6.24), ~1.2e8 m^-1 s^-1

UM = 1e6  # m -> um


# =============================================================================
# 2. SETTINGS WITH A SCALABLE HUMIDITY PROFILE
# =============================================================================


class ScaledHumiditySettings(Settings):
    """Shipway & Hill Settings with the vapour mixing ratio profile scaled.

    Why a subclass instead of editing the profile afterwards?
    `Settings.__init__` builds the vapour profile (`water_vapour_mixing_ratio`)
    and IMMEDIATELY uses it to solve for the dry-air density profile rhod(z).
    If we scaled the profile after construction, rhod(z) would be inconsistent
    with the new moisture.  So we intercept the assignment instead: the parent
    does `self.water_vapour_mixing_ratio = interp1d(...)`, and the property
    setter below stores a SCALED version of that function.  Everything the
    parent computes afterwards (rhod, the initial MPDATA vapour field, ...)
    then sees the scaled moisture.

    Temperature (via the potential temperature profile) and p0 are untouched,
    so the scale factor changes RH(z) and nothing else in the initial state.
    """

    def __init__(self, *, qv_scale=1.0, **kwargs):
        self.qv_scale = qv_scale  # must exist before the parent assigns the profile
        super().__init__(**kwargs)

    @property
    def water_vapour_mixing_ratio(self):
        return self._scaled_qv

    @water_vapour_mixing_ratio.setter
    def water_vapour_mixing_ratio(self, profile):
        scale = self.qv_scale
        self._scaled_qv = lambda z: scale * profile(z)


# =============================================================================
# 3. BUILDING AND RUNNING ONE SIMULATION
# =============================================================================


def collision_kernel_from(E):
    """'0.5' -> Geometric(E=0.5) (constant E for all drop pairs);
    'hydrodynamic' -> Berry (1967) size-dependent collection efficiency."""
    if str(E).lower() == "hydrodynamic":
        return Hydrodynamic()
    return Geometric(collection_efficiency=float(E))


def make_settings(*, w, qv_scale, E, precip, numerics):
    """Build settings for a given w, qv_scale, E.

    PySDM's kinematic forcing is a MOMENTUM FLUX rho*w (`rho_times_w_1`), not
    a velocity.  We build a throwaway Settings first to read the dry-air
    density at z = 0 (`rhod0`), then set rho*w = rhod0 * w so that "w" really
    is the updraft speed at z = 0.  (rho*w is constant with height, so w
    increases slightly upward as density decreases.)
    """
    common = {
        "n_sd_per_gridbox": numerics["n_sd_per_gridbox"],
        "dt": numerics["dt"],
        "dz": numerics["dz"],
        "t_max": numerics["t_max"],
        "p0": P0,
        "kappa": KAPPA,
        "particles_per_volume_STP": N_CCN_STP,
        "qv_scale": qv_scale,
    }
    rhod0 = ScaledHumiditySettings(**common, precip=False).rhod0

    save_times = np.arange(0, numerics["t_max"] + 1e-9, SAVE_EVERY)
    settings = ScaledHumiditySettings(
        **common,
        rho_times_w_1=rhod0 * w * si.m / si.s * si.kg / si.m**3,
        precip=precip,
        collision_kernel=collision_kernel_from(E),
        save_spec_and_attr_times=tuple(save_times),
    )
    return settings, rhod0


def cache_key(**kw):
    """Hash of all inputs -> filename.  Same inputs => same file => no re-run."""
    blob = json.dumps(kw, sort_keys=True, default=str).encode()
    return hashlib.md5(blob).hexdigest()[:12]


def run_case(*, w, qv_scale, E, precip, numerics):
    """Run one simulation (or load it from cache) and return a compact dict:
    t_save    save times [s]
    attrs     list (one per save time) of dicts with 'r' [m], 'n', 'z' [m]
    products  selected Eulerian products, arrays (nz, nt+1)
    z, t      grid-centre heights [m], all time steps [s]
    rhod0     dry-air density at z = 0 [kg m^-3]
    """
    # The condensation-only run does not depend on E -> share it across E values.
    key_E = E if precip else "n/a"
    # Every input that changes the SIMULATION goes in the key (fixes the stale-
    # cache gotcha in the previous script).
    key = cache_key(
        w=w,
        qv_scale=qv_scale,
        E=key_E,
        precip=precip,
        p0=P0,
        n_ccn=N_CCN_STP,
        kappa=KAPPA,
        save_every=SAVE_EVERY,
        **numerics,
    )
    path = os.path.join(OUT_DIR, "cache", f"{key}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    print(
        f"  running  w={w} m/s, qv_scale={qv_scale}, E={key_E}, precip={precip} ...",
        flush=True,
    )
    settings, rhod0 = make_settings(
        w=w, qv_scale=qv_scale, E=E, precip=precip, numerics=numerics
    )
    out = Simulation(settings).run()

    # 'cell origin' = grid-cell index, 'position in cell' = fraction in [0, 1)
    z0 = -settings.particle_reservoir_depth
    attrs = []
    for r, n, cell, pos in zip(
        out.attributes["radius"],
        out.attributes["multiplicity"],
        out.attributes["cell origin"],
        out.attributes["position in cell"],
    ):
        cell = np.asarray(cell).reshape(-1)
        pos = np.asarray(pos).reshape(-1)
        attrs.append(
            {
                "r": np.asarray(r, dtype=float),
                "n": np.asarray(n, dtype=float),
                "z": z0 + (cell + pos) * settings.dz,
            }
        )

    keep = ["cloud water mixing ratio", "rain water mixing ratio", "RH", "rhod"]
    missing = [k for k in keep if k not in out.products]
    if missing:
        print(
            f"  WARNING: products {missing} not found. Available: {sorted(out.products)}"
        )
    products = {k: out.products[k] for k in keep if k in out.products}

    # The vapour mixing ratio product has been named differently across
    # PySDM-examples versions; take the first name that exists and store it
    # under one canonical key so the rest of the script doesn't care.
    vapour_names = ["water_vapour_mixing_ratio", "water vapour mixing ratio", "qv"]
    vapour_names += [
        k for k in out.products if "vapour" in k.lower() or "vapor" in k.lower()
    ]
    found = next((k for k in vapour_names if k in out.products), None)
    if found is None:
        print(
            f"  WARNING: no vapour mixing ratio product found; analytic r_x will be NaN.\n"
            f"  Available products: {sorted(out.products)}"
        )
    else:
        products["water_vapour_mixing_ratio"] = out.products[found]

    result = {
        "t_save": np.asarray(settings.save_spec_and_attr_times),
        "attrs": attrs,
        "products": products,
        "z": out.products["z"],
        "t": out.products["t"],
        "rhod0": rhod0,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(result, f)
    return result


# =============================================================================
# 4. DIAGNOSTICS
# =============================================================================


def weighted_percentile(values, weights, q):
    """q-th percentile (0-100) of `values` with `weights`."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cdf = np.cumsum(w) / w.sum()
    return float(np.interp(q / 100.0, cdf, v))


def radius_curves(run):
    """Radius statistics of activated drops at each save time.

    Each super-droplet stands for many real droplets (its multiplicity n), so
    statistics are weighted by n (number) or n*r^3 (mass).  Drops from all
    heights z > Z_MIN are pooled.  CHOICE: restrict to a height band if you
    want something closer to following a parcel.
    Returns NaN where fewer than MIN_SD super-droplets are activated.
    """
    out = {k: [] for k in ("r_num99", "r_mass90")}
    for a in run["attrs"]:
        sel = (a["r"] > R_ACTIVATED) & (a["z"] > Z_MIN) & (a["n"] > 0)
        if sel.sum() < MIN_SD:
            out["r_num99"].append(np.nan)
            out["r_mass90"].append(np.nan)
            continue
        r, n = a["r"][sel], a["n"][sel]
        out["r_num99"].append(weighted_percentile(r, n, 99))
        out["r_mass90"].append(weighted_percentile(r, n * r**3, 90))
    return {k: np.asarray(v) for k, v in out.items()}


def crossover_from_model(cond_curves, coll_curves, t):
    """Return (t*, r_x) per the CHOICE block above; NaN if no crossover by t_max."""
    ratio = coll_curves["r_mass90"] / cond_curves["r_mass90"]
    hits = np.where(np.isfinite(ratio) & (ratio > DEPARTURE_FACTOR))[0]
    if hits.size == 0:
        return np.nan, np.nan
    i = hits[0]
    return t[i], cond_curves["r_num99"][i]


def initial_rh_max(run):
    """Peak relative humidity [%] above z = 0 at t = 0 (what the humidity sweep sets)."""
    return float(run["products"]["RH"][run["z"] > Z_MIN, 0].max())


def diagnose_environment(cond_run, t_window=(0.0, 600.0), qc_min=0.05):
    """Median supersaturation S, liquid water content w_l [kg m^-3] and vapour
    density rho_v [kg m^-3] in cloudy cells (q_c > qc_min g/kg) while forced."""
    p, t, z = cond_run["products"], cond_run["t"], cond_run["z"]
    qc = p["cloud water mixing ratio"]
    tmask = (t >= t_window[0]) & (t <= t_window[1])
    mask = (qc > qc_min) & (z[:, None] > Z_MIN) & tmask[None, :]
    if not mask.any():
        return {"S": np.nan, "w_l": np.nan, "rho_v": np.nan}
    # rho_v only feeds the ANALYTIC estimate; if the vapour product is missing
    # (e.g. a run cached by an older version of this script), return NaN for it
    # instead of crashing.  Re-run with --clear to fill it in.
    qv = p.get("water_vapour_mixing_ratio")
    return {
        "S": np.median(p["RH"][mask] / 100.0 - 1.0),
        "w_l": np.median(qc[mask] * 1e-3 * p["rhod"][mask]),
        "rho_v": np.median(qv[mask] * p["rhod"][mask]) if qv is not None else np.nan,
    }


def analytic_crossover(env, E):
    """Radius where eq. 6.21 (G_l S / r) equals eq. 6.28 (E w_l k r^2 / 4 rho_l):
        r_x^3 = 4 rho_l G_l S / (E w_l k),   G_l = D rho_v / rho_l
    G_l is an upper bound (neglects latent heating of the droplet, W&H footnote 18).
    CHOICE: for 'hydrodynamic' use E ~ 0.1 (small-collector value, W&H Fig. 6.20)."""
    E_num = 0.1 if str(E).lower() == "hydrodynamic" else float(E)
    if not (env["S"] > 0 and env["w_l"] > 0):
        return np.nan
    G_l = D_VAP * env["rho_v"] / RHO_L
    return (4 * RHO_L * G_l * env["S"] / (E_num * env["w_l"] * K_STOKES)) ** (1 / 3)


# =============================================================================
# 5. MAIN: RUN SWEEPS, WRITE SUMMARY, PLOT FIG 2
# =============================================================================


def label_for(param, val, rh0=None):
    # Symbols (w, E) keep their physics case; words are capitalized.
    if param == "w":
        return f"w = {val} m/s"
    if param == "qv_scale":
        # "Mixing ratio" rather than q_v: W&H use q for specific humidity.
        return f"Mixing ratio × {val} (RH$_0$ ≈ {rh0:.0f} %)"
    return f"E = {val}"


def main(numerics, clear=False):
    if clear and os.path.isdir(os.path.join(OUT_DIR, "cache")):
        shutil.rmtree(os.path.join(OUT_DIR, "cache"))
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---------------------------------------------------------------- run everything
    cases = {}
    for param, values in SWEEPS.items():
        for val in values:
            cfg = {**BASELINE}
            cfg[param] = val
            cond = run_case(**cfg, precip=False, numerics=numerics)
            coll = run_case(**cfg, precip=True, numerics=numerics)
            cc, kc = radius_curves(cond), radius_curves(coll)
            t_star, r_x = crossover_from_model(cc, kc, cond["t_save"])
            env = diagnose_environment(cond)
            cases[(param, val)] = {
                "t": cond["t_save"],
                "cc": cc,
                "kc": kc,
                "t_star": t_star,
                "r_x": r_x,
                "rh0": initial_rh_max(cond),
                "env": env,
                # super-droplet counts at t = 0: model domain (z > 0) vs reservoir (z <= 0)
                "n_sd_domain": int((cond["attrs"][0]["z"] > 0).sum()),
                "n_sd_reservoir": int((cond["attrs"][0]["z"] <= 0).sum()),
                "r_x_an": analytic_crossover(env, cfg["E"]),
            }

    # ---------------------------------------------------------------- summary table
    header = [
        "param",
        "value",
        "RH0_max_percent",
        "S_percent",
        "w_l_g_m3",
        "t_star_min",
        "r_x_model_um",
        "r_x_analytic_um",
    ]
    rows = []
    print("\n" + "  ".join(f"{h:>15}" for h in header))
    for (param, val), c in cases.items():
        row = [
            param,
            str(val),
            f"{c['rh0']:.1f}",
            f"{c['env']['S'] * 100:.3f}",
            f"{c['env']['w_l'] * 1e3:.3f}",
            f"{c['t_star'] / 60:.1f}",
            f"{c['r_x'] * UM:.1f}",
            f"{c['r_x_an'] * UM:.1f}",
        ]
        rows.append(row)
        print("  ".join(f"{x:>15}" for x in row))
    with open(os.path.join(OUT_DIR, "crossover_summary.csv"), "w") as f:
        f.write(",".join(header) + "\n")
        f.writelines(",".join(r) + "\n" for r in rows)

    # ---------------------------------------------------------------- Fig 2: sweeps
    # One panel per swept parameter; one colour per value.
    #   solid  = condensation-only run, 99th number-percentile radius  -> curve (a)
    #   dashed = collision run, mass-weighted 90th percentile radius   -> curve (b)
    #   circle = crossover (t*, r_x)
    #   faint vertical line = crossover time t*, passing through the circle
    # The two lines use different statistics, so a small gap before t* does not
    # by itself mean collection has started (t* compares r_mass90 to r_mass90).
    fig, axes = plt.subplots(1, 3, figsize=(15, 7), sharey=True)
    for ax, (param, values) in zip(axes, SWEEPS.items()):
        cmap = plt.get_cmap("viridis", len(values) + 1)
        for i, val in enumerate(values):
            c, col = cases[(param, val)], cmap(i)
            ax.plot(c["t"] / 60, c["cc"]["r_num99"] * UM, color=col, lw=1.5)
            ax.plot(
                c["t"] / 60,
                c["kc"]["r_mass90"] * UM,
                color=col,
                lw=1.5,
                ls="--",
                label=label_for(param, val, c["rh0"]),
            )
            if np.isfinite(c["t_star"]):
                # semi-transparent vertical line at t*, same colour as its case
                ax.axvline(c["t_star"] / 60, color=col, lw=1.5, alpha=0.35, zorder=1)
                ax.plot(
                    c["t_star"] / 60, c["r_x"] * UM, "o", color=col, mec="k", zorder=3
                )
        # W&H Fig. 6.15 reference: collection takes over at ~20 um
        ax.axhline(
            20, color="0.3", lw=1.0, ls="-.", zorder=2, label="20 µm (W&H Fig. 6.15)"
        )
        ax.set_yscale("log")
        # background grid: major lines plus fainter minor lines on the log axis
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color="0.85", lw=0.8)
        ax.grid(True, which="minor", axis="y", color="0.93", lw=0.5)
        ax.set_xlabel("Time [min]")
        title = {
            "w": "Varying Updraft Velocity w",
            "qv_scale": "Varying Initial Humidity",
            "E": "Varying Collision Efficiency E",
        }[param]
        ax.set_title(
            f"{title}\nSolid: Condensation Only, Dashed: With Collection, ○: Crossover",
            fontsize=9,
        )
        ax.legend(
            fontsize=8, loc="lower right"
        )  # fixed spot: lower right holds the conditions box
    axes[0].set_ylabel("Droplet Radius [µm]")
    # Extra "20" label on the far-left y axis, level with the 20 um reference line.
    # Drawn as text (x in axes units, y in data units) rather than as an added tick,
    # so the log axis keeps its automatic 10^1, 10^2 ticks.
    axes[0].text(
        -0.012,
        20,
        "20",
        transform=axes[0].get_yaxis_transform(),
        ha="right",
        va="center",
        fontsize=10,
        color="0.3",
    )
    axes[0].plot(
        [-0.008, 0],
        [20, 20],
        transform=axes[0].get_yaxis_transform(),
        color="0.3",
        lw=1,
        clip_on=False,  # small tick mark at 20 um
        scalex=False,
        scaley=False,
    )  # don't let it change the axis limits

    # ---- initial-conditions box, lower right of the last panel ----
    # Each panel varies one parameter; the others stay at these baseline values.
    # Super-droplet counts are for the baseline run at t = 0.  The reservoir
    # depth (and so these counts) depends on w: deeper reservoir for stronger
    # updrafts.  Over the run, super-droplets move from the reservoir into the
    # domain, and with collection some leave through the bottom as rain.
    base = cases[("w", BASELINE["w"])]
    n_dom, n_res = base["n_sd_domain"], base["n_sd_reservoir"]
    info = "\n".join(
        [
            f"Super-droplets at t = 0 (baseline run): {n_dom + n_res} total",
            f"{n_dom} in domain (0–3000 m), {n_res} in reservoir (z < 0)",
            f"{numerics['n_sd_per_gridbox']} super-droplets per grid cell;",
            f"Δz = {numerics['dz']:.0f} m, Δt = {numerics['dt']:.0f} s",
        ]
    )
    axes[0].text(
        0.02,
        0.98,
        info,
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        linespacing=1.3,
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "white",
            "edgecolor": "0.6",
            "alpha": 0.9,
        },
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_sweeps_fig6_15.png"), dpi=150)
    plt.close(fig)

    print(
        f"\nfig2_sweeps_fig6_15.png and crossover_summary.csv written to ./{OUT_DIR}/"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Condensation vs. collection crossover sweeps"
    )
    parser.add_argument(
        "--quick", action="store_true", help="coarse/short runs for testing"
    )
    parser.add_argument("--clear", action="store_true", help="delete cached runs first")
    args = parser.parse_args()
    if args.quick:
        OUT_DIR = OUT_DIR + "_quick"
    main(QUICK_NUMERICS if args.quick else FULL_NUMERICS, clear=args.clear)
