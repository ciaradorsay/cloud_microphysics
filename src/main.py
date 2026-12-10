"""

Condensation vs. collision-coalescence "crossover" study using PySDM's 1-D kinematic (KiD-type) framework.

Project goal (from the ME I0200 abstract):
    * Compute the crossover radius and growth rates of warm-cloud droplets
    * Vary (1) updraft velocity w, (2) air density rho, (3) collision efficiency E
    * Reproduce Wallace & Hobbs (2006) Fig. 6.15 for each set of inputs

How this script works
---------------------------------------
For every parameter combination it runs PySDM's Shipway & Hill (2012) "warm1" kinematic column 2x:
    (a) With precip=False  -> condensation only (no collisions, no sedimentation i.e. all particles remain suspended in cloud)
    (b) With precip=True   -> condensation + collision/coalescence + sedimentation i.e. some particles fall out of cloud

The super-droplet attributes (radius, multiplicity, position) are saved every
SAVE_EVERY seconds.  From the attributes it builds Lagrangian-style radius-vs-time curves
(the analogue of Wallace & Hobbs Fig. 6.15 curves (a) and (b)), detects the moment the
collision run starts to depart from the condensation-only run, and reads off
the crossover radius.  It also computes an independent ANALYTIC crossover
radius by setting the condensation growth rate (Wallace & Hobbs eq. 6.21) equal to the
continuous-collection growth rate (Wallace & Hobbs eq. 6.28), using the supersaturation
and liquid water content diagnosed from the model.

Usage
-----
    python droplet_crossover.py            # full resolution (slow: minutes per run)
    python droplet_crossover.py --quick    # coarse, short runs for debugging
    python droplet_crossover.py --clear    # delete cached runs and recompute

Results are cached in OUT_DIR/cache, so re-running only re-does the plotting
unless you change a parameter.  Figures are written to OUT_DIR as PNGs.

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

from src.constants import (
    BASELINE,
    D_VAP,
    DEPARTURE_FACTOR,
    ETA_AIR,
    FULL_NUMERICS,
    G_ACC,
    KAPPA,
    N_CCN_STP,
    OUT_DIR,
    QUICK_NUMERICS,
    R_ACTIVATED,
    RHO_L,
    SAVE_EVERY,
    SWEEPS,
    Z_MIN,
)


def collision_kernel_from(E):
    """Turn the E entry ('0.5', '1.0', 'hydrodynamic', ...) into a PySDM kernel.

    Geometric(collection_efficiency=E): K = E * pi (r1 + r2)^2 |v1 - v2|.
        Constant E for every pair of drops.  Simple to sweep, but in reality
        E depends strongly on r1 and r2 (W&H Fig. 6.20: E is tiny for
        collectors < ~20 um).
    Hydrodynamic(): Berry (1967) size-dependent collection efficiency.
        More realistic, cannot be tuned with a single number.
    """
    if str(E).lower() == "hydrodynamic":
        return Hydrodynamic()
    return Geometric(collection_efficiency=float(E))


def make_settings(*, w, p0, E, precip, numerics):
    """Create a Shipway & Hill (2012) Settings object for a given w, p0, E.

    IMPORTANT: PySDM's kinematic forcing is a MOMENTUM FLUX rho*w
    (`rho_times_w_1`, kg m^-2 s^-1), constant in height, not a velocity.
    If you changed p0 (and hence rho) while holding rho*w fixed, you would
    silently change w as well.  To vary w and rho independently we first
    build a throwaway Settings to read the dry-air density at z = 0
    (`rhod0`), then set rho*w = rhod0 * w.
    Note: because rho*w is constant with height and rho decreases upward,
    w itself increases slightly with height.  "w" here means w at z = 0.
    """
    common = {
        "n_sd_per_gridbox": numerics["n_sd_per_gridbox"],
        "dt": numerics["dt"],
        "dz": numerics["dz"],
        "t_max": numerics["t_max"],
        "p0": p0 * si.hPa,
        "kappa": KAPPA,
        "particles_per_volume_STP": N_CCN_STP,
    }
    probe = Settings(**common, precip=False)  # cheap: only solves rho(z)
    rhod0 = probe.rhod0  # dry-air density at z = 0 [kg m^-3]

    save_times = np.arange(0, numerics["t_max"] + 1e-9, SAVE_EVERY)
    settings = Settings(
        **common,
        rho_times_w_1=rhod0 * w * si.m / si.s * si.kg / si.m**3,
        precip=precip,
        collision_kernel=collision_kernel_from(E),
        save_spec_and_attr_times=tuple(save_times),
    )
    return settings, rhod0


def cache_key(**kw):
    blob = json.dumps(kw, sort_keys=True, default=str).encode()
    return hashlib.md5(blob).hexdigest()[:12]


def run_case(*, w, p0, E, precip, numerics):
    """Run one simulation (or load it from cache) and return a compact dict.

    Returned dict:
        t_save          save times [s]
        attrs           list (one per save time) of dicts with
                        'r' [m], 'n' (multiplicity), 'z' [m]
        products        selected Eulerian products, arrays (nz, nt+1)
        z, t            grid-centre heights [m] and all time steps [s]
        rhod0           dry-air density at z = 0 [kg m^-3]
    """
    # The condensation-only run does not depend on E -> drop it from the key
    # so it is computed once and reused for every E.
    key_E = E if precip else "n/a"
    key = cache_key(w=w, p0=p0, E=key_E, precip=precip, **numerics)
    path = os.path.join(OUT_DIR, "cache", f"{key}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    label = f"w={w} m/s, p0={p0} hPa, E={key_E}, precip={precip}"
    print(f"  running  {label} ...", flush=True)
    settings, rhod0 = make_settings(w=w, p0=p0, E=E, precip=precip, numerics=numerics)
    sim = Simulation(settings)
    out = sim.run()

    # --- super-droplet attributes -> physical height of every super-droplet ---
    # 'cell origin' = integer grid-cell index, 'position in cell' = fraction in [0, 1)
    z0 = -settings.particle_reservoir_depth  # bottom of the domain (reservoir)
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

    keep = [
        "cloud water mixing ratio",
        "rain water mixing ratio",
        "RH",
        "rhod",
        "water_vapour_mixing_ratio",
        "T",
    ]
    result = {
        "t_save": np.asarray(settings.save_spec_and_attr_times),
        "attrs": attrs,
        "products": {k: out.products[k] for k in keep if k in out.products},
        "z": out.products["z"],
        "t": out.products["t"],
        "rhod0": rhod0,
        "settings_summary": {
            "w": w,
            "p0": p0,
            "E": key_E,
            "precip": precip,
            "rho_times_w_1": settings.rho_times_w_1,
            **numerics,
        },
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(result, f)
    return result


# =============================================================================
# 3. DIAGNOSTICS: FROM SUPER-DROPLETS TO "A DROPLET'S RADIUS VS TIME"
# =============================================================================


def weighted_percentile(values, weights, q):
    """q-th percentile (0-100) of `values` with weights.  NaN if empty."""
    if values.size == 0 or weights.sum() <= 0:
        return np.nan
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cdf = np.cumsum(w) / w.sum()
    return float(np.interp(q / 100.0, cdf, v))


def radius_curves(run):
    """Radius statistics of activated cloud/rain drops at every save time.

    Why statistics instead of literally following one droplet?
    In the super-droplet method each "super-droplet" represents many real
    droplets (multiplicity n).  Following a single super-droplet is possible,
    but noisy, and coalescence changes identities.  A percentile of the
    population is a robust stand-in for "a typical droplet" (Fig. 6.15 is
    schematic anyway).
    Also note: the column is Eulerian.  Droplets move up with the updraft and
    (with precip=True) fall out of the bottom.  We pool all heights z > Z_MIN.
    CHOICE: you could instead restrict to a height band (e.g. 500-1500 m)
    to mimic following a parcel.
    """
    out = {k: [] for k in ("r_num50", "r_num99", "r_mass90", "r_max", "N_drops")}
    for a in run["attrs"]:
        sel = (a["r"] > R_ACTIVATED) & (a["z"] > Z_MIN) & (a["n"] > 0)
        r, n = a["r"][sel], a["n"][sel]
        out["r_num50"].append(weighted_percentile(r, n, 50))  # number-median
        out["r_num99"].append(weighted_percentile(r, n, 99))  # big end, by number
        out["r_mass90"].append(weighted_percentile(r, n * r**3, 90))  # by mass
        out["r_max"].append(r.max() if r.size else np.nan)
        out["N_drops"].append(n.sum())
    return {k: np.asarray(v) for k, v in out.items()}


def crossover_from_model(cond_curves, coll_curves, t):
    """Model-based crossover (see the CHOICE block in the configuration).

    Returns (t_star, r_cross).  NaN if collection never takes over within t_max.
    """
    ra = cond_curves["r_num99"]  # curve (a): condensation-only collectors
    rb_cond = cond_curves["r_mass90"]
    rb_coll = coll_curves["r_mass90"]  # curve (b): collision run, big drops
    ratio = rb_coll / rb_cond
    hits = np.where((ratio > DEPARTURE_FACTOR) & np.isfinite(ratio))[0]
    if hits.size == 0:
        return np.nan, np.nan
    i = hits[0]
    return t[i], ra[i]


def growth_rate(t, r):
    """dr/dt by centred differences [m/s]; NaN-safe."""
    r = np.asarray(r, dtype=float)
    return np.gradient(r, t)


# =============================================================================
# 4. ANALYTIC CROSSOVER (Wallace & Hobbs Ch. 6)
# =============================================================================
#
# Condensation (eq. 6.21):   r dr/dt = G_l S        ->  dr/dt = G_l S / r
#                            G_l = D rho_v / rho_l  (an upper bound: neglects
#                            latent-heat warming of the droplet, footnote 18)
# Collection   (eq. 6.28):   dr/dt = v(r) w_l E / (4 rho_l)
# Stokes fall speed (6.24):  v = (2/9) g rho_l r^2 / eta = k r^2   (ok below ~30-40 um)
#
# Setting the two equal:     G_l S / r = E w_l k r^2 / (4 rho_l)
#                       ->   r_x^3 = 4 rho_l G_l S / (E w_l k)
#
# S (supersaturation, as a fraction), w_l (liquid water content, kg m^-3) and
# rho_v (vapour density) are diagnosed from the condensation-only run inside
# cloudy cells during the forced period, so the analytic estimate "sees" the
# same environment as the model.

K_STOKES = 2.0 / 9.0 * G_ACC * RHO_L / ETA_AIR  # [m^-1 s^-1], ~1.2e8


def diagnose_environment(cond_run, t_window=(0.0, 600.0), qc_min=0.05):
    """Median S, w_l, rho_v in cloudy cells (q_c > qc_min g/kg, z > 0)."""
    p = cond_run["products"]
    t, z = cond_run["t"], cond_run["z"]
    qc = p["cloud water mixing ratio"]  # g/kg, shape (nz, nt+1)
    tmask = (t >= t_window[0]) & (t <= t_window[1])
    mask = (qc > qc_min) & (z[:, None] > Z_MIN) & tmask[None, :]
    if not mask.any():
        return {"S": np.nan, "w_l": np.nan, "rho_v": np.nan}
    S = np.median(p["RH"][mask] / 100.0 - 1.0)
    w_l = np.median(qc[mask] * 1e-3 * p["rhod"][mask])  # kg m^-3
    rho_v = np.median(p["water_vapour_mixing_ratio"][mask] * p["rhod"][mask])
    return {"S": S, "w_l": w_l, "rho_v": rho_v}


def analytic_crossover(env, E):
    """r_x from eq. 6.21 = eq. 6.28.  For 'hydrodynamic' E, use E ~ 0.1 as a
    rough small-collector value (W&H Fig. 6.20) -- CHOICE, edit as needed."""
    E_num = 0.1 if str(E).lower() == "hydrodynamic" else float(E)
    G_l = D_VAP * env["rho_v"] / RHO_L
    if not (env["S"] > 0 and env["w_l"] > 0):
        return np.nan
    return (4 * RHO_L * G_l * env["S"] / (E_num * env["w_l"] * K_STOKES)) ** (1 / 3)


def analytic_rates(r, env, E):
    """Return (dr/dt condensation, dr/dt collection) on a radius grid r [m]."""
    E_num = 0.1 if str(E).lower() == "hydrodynamic" else float(E)
    G_l = D_VAP * env["rho_v"] / RHO_L
    cond = G_l * env["S"] / r
    coll = K_STOKES * r**2 * env["w_l"] * E_num / (4 * RHO_L)
    return cond, coll


# =============================================================================
# 5. PLOTTING
# =============================================================================

UM = 1e6  # m -> um


def plot_fig615(
    ax,
    t,
    cond,
    coll,
    t_star,
    r_x,
    color_a="tab:blue",
    color_b="tab:red",
    label_suffix="",
):
    """W&H Fig. 6.15 analogue on one axis.

    blue  = curve (a): condensation-only collectors (99th number-percentile)
    red   = curve (b): collision run, mass-weighted 90th percentile radius
            (dashed before t*, solid after)
    dotted lines = crossover time and radius
    """
    ax.plot(
        t / 60,
        cond["r_num99"] * UM,
        color=color_a,
        lw=2,
        label=f"(a) condensation only{label_suffix}",
    )
    rb = coll["r_mass90"] * UM
    if np.isfinite(t_star):
        pre = t <= t_star
        ax.plot(t[pre] / 60, rb[pre], color=color_b, lw=1, ls="--")
        ax.plot(
            t[~pre] / 60,
            rb[~pre],
            color=color_b,
            lw=2,
            label=f"(b) with collection{label_suffix}",
        )
        ax.plot([t_star / 60, t_star / 60], [0, r_x * UM], color="k", ls=":", lw=1)
        ax.plot([0, t_star / 60], [r_x * UM, r_x * UM], color="k", ls=":", lw=1)
        ax.annotate(
            f"r$_x$ ≈ {r_x * UM:.1f} µm",
            (t_star / 60, r_x * UM),
            textcoords="offset points",
            xytext=(5, -12),
            fontsize=8,
        )
    else:
        ax.plot(
            t / 60,
            rb,
            color=color_b,
            lw=2,
            label=f"(b) with collection{label_suffix} (no crossover)",
        )


def label_for(param, val):
    units = {"w": " m/s", "p0": " hPa", "E": ""}
    return f"{param} = {val}{units[param]}"


def main(numerics, clear=False):
    if clear and os.path.isdir(os.path.join(OUT_DIR, "cache")):
        shutil.rmtree(os.path.join(OUT_DIR, "cache"))
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---------------------------------------------------------------- run everything
    cases = {}  # (param, value) -> dict(cond, coll, ...)
    for param, values in SWEEPS.items():
        for val in values:
            cfg = {**BASELINE}
            cfg[param] = val
            cond = run_case(**cfg, precip=False, numerics=numerics)
            coll = run_case(**cfg, precip=True, numerics=numerics)
            t = cond["t_save"]
            cc, kc = radius_curves(cond), radius_curves(coll)
            t_star, r_x = crossover_from_model(cc, kc, t)
            env = diagnose_environment(cond)
            r_x_an = analytic_crossover(env, cfg["E"])
            cases[(param, val)] = {
                "cfg": cfg,
                "cond": cond,
                "coll": coll,
                "t": t,
                "cc": cc,
                "kc": kc,
                "t_star": t_star,
                "r_x": r_x,
                "env": env,
                "r_x_an": r_x_an,
            }

    # ---------------------------------------------------------------- summary table
    lines = [
        "param,value,rhod0_kg_m3,S_percent,w_l_g_m3,t_star_min,r_x_model_um,r_x_analytic_um"
    ]
    print("\nSummary")
    print(
        f"{'case':<22}{'rho0':>8}{'S[%]':>8}{'w_l[g/m3]':>11}{'t*[min]':>9}"
        f"{'r_x model':>11}{'r_x analytic':>14}"
    )
    for (param, val), c in cases.items():
        e = c["env"]
        print(
            f"{label_for(param, val):<22}{c['cond']['rhod0']:8.3f}{e['S'] * 100:8.3f}"
            f"{e['w_l'] * 1e3:11.3f}{c['t_star'] / 60:9.1f}{c['r_x'] * UM:11.1f}"
            f"{c['r_x_an'] * UM:14.1f}"
        )
        lines.append(
            f"{param},{val},{c['cond']['rhod0']:.4f},{e['S'] * 100:.4f},"
            f"{e['w_l'] * 1e3:.4f},{c['t_star'] / 60:.2f},{c['r_x'] * UM:.2f},"
            f"{c['r_x_an'] * UM:.2f}"
        )
    with open(os.path.join(OUT_DIR, "crossover_summary.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    base_key = ("w", BASELINE["w"])
    b = cases[base_key]

    # ---------------------------------------------------------------- Fig 1: baseline 6.15
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_fig615(ax, b["t"], b["cc"], b["kc"], b["t_star"], b["r_x"])
    ax.axhline(20, color="grey", lw=0.5, ls="-.")
    ax.text(
        0.98,
        20,
        "W&H ~20 µm ",
        color="grey",
        fontsize=8,
        ha="right",
        va="bottom",
        transform=ax.get_yaxis_transform(),
    )
    ax.set_xlabel("time [min]")
    ax.set_ylabel("droplet radius [µm]")
    ax.set_yscale("log")
    ax.set_title(
        f"Baseline (W&H Fig. 6.15 analogue)\n"
        f"w={BASELINE['w']} m/s, p0={BASELINE['p0']} hPa, E={BASELINE['E']}"
    )
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_baseline_fig6_15.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- Fig 2: sweeps
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (param, values) in zip(axes, SWEEPS.items()):
        cmap = plt.get_cmap("viridis", len(values) + 1)
        for i, val in enumerate(values):
            c = cases[(param, val)]
            col = cmap(i)
            ax.plot(c["t"] / 60, c["cc"]["r_num99"] * UM, color=col, lw=1.5, ls="-")
            ax.plot(
                c["t"] / 60,
                c["kc"]["r_mass90"] * UM,
                color=col,
                lw=1.5,
                ls="--",
                label=label_for(param, val),
            )
            if np.isfinite(c["t_star"]):
                ax.plot(c["t_star"] / 60, c["r_x"] * UM, "o", color=col, mec="k")
        ax.set_yscale("log")
        ax.set_xlabel("time [min]")
        ax.set_title(
            f"varying {param}\nsolid: condensation only, dashed: with collection,"
            f" o: crossover",
            fontsize=9,
        )
        ax.legend(fontsize=8)
    axes[0].set_ylabel("droplet radius [µm]")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_sweeps_fig6_15.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- Fig 3: r_x vs param
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (param, values) in zip(axes, SWEEPS.items()):
        xs = list(range(len(values)))
        ax.plot(
            xs,
            [cases[(param, v)]["r_x"] * UM for v in values],
            "o-",
            label="model (PySDM)",
        )
        ax.plot(
            xs,
            [cases[(param, v)]["r_x_an"] * UM for v in values],
            "s--",
            label="analytic (6.21 = 6.28)",
        )
        ax.set_xticks(xs)
        if param == "p0":  # show the resulting air density too
            ax.set_xticklabels(
                [f"{v}\nρ0={cases[(param, v)]['cond']['rhod0']:.2f}" for v in values]
            )
        else:
            ax.set_xticklabels([str(v) for v in values])
        ax.set_xlabel({"w": "w [m/s]", "p0": "p0 [hPa]", "E": "E"}[param])
        ax.axhline(20, color="grey", lw=0.5, ls="-.")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("crossover radius r$_x$ [µm]")
    fig.suptitle("Crossover radius vs. swept parameter")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_crossover_vs_params.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- Fig 4: growth rates
    # Model: dr/dt of the condensation-only collector curve vs its radius, and
    # of the collision-run big-drop curve vs its radius.  Analytic lines from
    # eqs. 6.21 and 6.28 with the diagnosed environment.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    t = b["t"]
    ra, rb = b["cc"]["r_num99"], b["kc"]["r_mass90"]
    ok_a = t <= 600  # condensation growth is only meaningful while forced (S > 0)
    ax.plot(
        ra[ok_a] * UM,
        growth_rate(t, ra)[ok_a] * UM,
        "o",
        color="tab:blue",
        ms=4,
        label="model: condensation-only curve (a)",
    )
    ax.plot(
        rb * UM,
        growth_rate(t, rb) * UM,
        "^",
        color="tab:red",
        ms=4,
        label="model: collision-run curve (b)",
    )
    rr = np.logspace(np.log10(2e-6), np.log10(100e-6), 200)
    cond_an, coll_an = analytic_rates(rr, b["env"], BASELINE["E"])
    ax.plot(rr * UM, cond_an * UM, color="tab:blue", label="eq. 6.21 (condensation)")
    ax.plot(
        rr * UM, coll_an * UM, color="tab:red", label="eq. 6.28 (collection, Stokes v)"
    )
    if np.isfinite(b["r_x_an"]):
        ax.axvline(b["r_x_an"] * UM, color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("radius [µm]")
    ax.set_ylabel("dr/dt [µm/s]")
    ax.set_title(
        "Growth rates, baseline\n"
        f"S={b['env']['S'] * 100:.2f} %, w$_l$={b['env']['w_l'] * 1e3:.2f} g/m³"
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_growth_rates.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- Fig 5: sanity check
    # Height-time cloud/rain water for the baseline, like the PySDM notebook.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    tt, zz = b["cond"]["t"] / 60, b["cond"]["z"]
    panels = [
        (
            b["cond"]["products"]["cloud water mixing ratio"],
            "q$_c$ [g/kg], condensation only",
        ),
        (
            b["coll"]["products"]["cloud water mixing ratio"],
            "q$_c$ [g/kg], with collection",
        ),
        (
            b["coll"]["products"]["rain water mixing ratio"],
            "q$_r$ [g/kg], with collection",
        ),
    ]
    for ax, (field, title) in zip(axes, panels):
        m = ax.pcolormesh(tt, zz, field, shading="auto", cmap="Blues")
        fig.colorbar(m, ax=ax)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("time [min]")
        ax.axhline(0, color="k", lw=0.5)
    axes[0].set_ylabel("z [m]  (below 0 = particle reservoir)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig5_baseline_height_time.png"), dpi=150)
    plt.close(fig)

    print(f"\nFigures and crossover_summary.csv written to ./{OUT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--quick", action="store_true", help="coarse/short runs for testing"
    )
    parser.add_argument("--clear", action="store_true", help="delete cached runs first")
    args = parser.parse_args()
    if args.quick:
        OUT_DIR = OUT_DIR + "_quick"
    main(QUICK_NUMERICS if args.quick else FULL_NUMERICS, clear=args.clear)
