"""Step 6: make all Part 2 figures from the saved results.

Reads results/dna-damage/*.json (and results/pk-pd/parameters.csv for the θ bar chart)
and writes PNG files to figures/dna-damage/. A figure is skipped, with a message, if its inputs are missing.

  fig1_model_comparison.png      total SSE and ΔAICc for every model
  fig2_key_panels.png            fitted curves for conditions d, f, g, h
  fig3_plateau_vs_exposure.png   final cell count vs dose × duration (data only)
  fig4_panel_sse.png             SSE per condition
  fig5_threshold_mechanism.png   U2's persistent death rate vs cumulative bound drug
  fig6_theta_by_condition.png    Part 1's nine fitted carrying capacities
  fig7_parameter_sensitivity.png U2 sensitivity (±10% per parameter)
  all_panels_damage_models.png   fitted curves for all nine conditions
  baseline_variants.png          effect of start point and θ handling (step 1)
  cb_vs_u_panel_d.png            bound drug C_B vs cumulative binding U for condition d
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import core

plt.rcParams.update({"font.size": 12})
os.makedirs(core.FIG, exist_ok=True)
panels = core.load_panels()
byp = {c["panel"]: c for c in panels}
M = core.n_scored(panels)
TC = core.THETA_CONTROL


def save(fig, name):
    path = os.path.join(core.FIG, name)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)


def damage_curve(model, fit, c, tt):
    return core.simulate(model, fit["params"], c, tt, 1)


def nine_theta_curve(ref, c, tt, start=1):
    return core.simulate("B0", ref, c, tt, start, theta=ref["theta"][c["panel"]], track_u=False)


def figure(fn):
    try:
        fn()
    except FileNotFoundError as e:
        print(f"skipped {fn.__name__}: {e}")


def fig1_model_comparison():
    rows = [(m, core.load_json(f"damage_{m}.json")) for m in ["B0", "U1", "S1", "C1", "U2"]]
    ref = core.load_json("baseline_variants.json")["P-free"]
    b0 = core.aicc(rows[0][1]["SSE"], rows[0][1]["q"], M)
    items = [(core.MODEL_LABELS[m], r["SSE"], r["q"], "C7" if m == "B0" else "C1") for m, r in rows]
    items.append(("Nine free θ (Part 1 structure)", ref["SSE"], ref["n_free"], "C0"))
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(items))[::-1]
    for yi, (lab, s, q, col) in zip(y, items):
        ax.barh(yi, s, height=0.6, color=col)
        d = core.aicc(s, q, M) - b0
        ax.text(s + 0.03, yi, f"{s:.3f} (q={q}, ΔAICc={d:+.0f})", va="center", fontsize=11)
    ax.set_yticks(y)
    ax.set_yticklabels([i[0] for i in items])
    ax.set_xlabel(f"SSE ({M} points)")
    ax.set_xlim(0, max(i[1] for i in items) * 1.55)
    ax.set_title("Model comparison (ΔAICc vs. no-damage, one θ)")
    save(fig, "fig1_model_comparison.png")


def fig2_key_panels():
    b0, u2 = core.load_json("damage_B0.json"), core.load_json("damage_U2.json")
    ref = core.load_json("baseline_variants.json")["P-free"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, p in zip(axes.flat, "dfgh"):
        c = byp[p]
        tt = np.linspace(c["t"][1], c["t"][-1], 300)
        ax.axvspan(0, c["wash"], color="0.9", zorder=0, lw=0)
        ax.axhline(TC, color="k", lw=0.8, ls="--")
        ax.plot(tt, damage_curve("B0", b0, c, tt), color="C7", lw=1.5, ls="--", label="B0 (one θ, no damage)")
        ax.plot(tt, nine_theta_curve(ref, c, tt), color="C0", lw=2, label="9 free θ")
        ax.plot(tt, damage_curve("U2", u2, c, tt), color="C1", lw=2, label="U2 (one θ + threshold damage)")
        ax.plot(c["t"], c["y"], "ko", ms=4, label="Data", zorder=5)
        ax.set_title(f"({p}) {c['dose']:g} nM, {c['wash']:g} h")
        ax.set_ylim(0, 4.2e4)
    for ax in axes[1]:
        ax.set_xlabel("Time since dosing (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cell count")
    axes[0, 0].legend(fontsize=9, loc="lower right")
    save(fig, "fig2_key_panels.png")


def fig3_plateau_vs_exposure():
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for c in panels:
        auc, plat = c["dose"] * c["wash"], np.mean(c["y"][-3:])
        reached = c["panel"] in "abcdefg"          # h and i are still changing at the end
        ax.plot(auc, plat, "o", color="C0", mfc="C0" if reached else "white", ms=8)
        ax.annotate(c["panel"], (auc, plat), xytext=(6, 5), textcoords="offset points", fontsize=12)
    ax.axhline(TC, color="k", lw=0.8, ls="--", label=f"Control θ = {TC:,.0f}")
    ax.plot([], [], "o", color="C0", ms=8, label="Plateau reached")
    ax.plot([], [], "o", color="C0", mfc="white", ms=8, label="Not plateaued (h, i)")
    ax.set_xscale("log")
    ax.set_xlabel("Drug exposure, dose × duration (nM·h, log scale)")
    ax.set_ylabel("Final cell count (mean of last 3 points)")
    ax.set_ylim(0, 4.2e4)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_title("Final plateau vs. drug exposure")
    save(fig, "fig3_plateau_vs_exposure.png")


def fig4_panel_sse():
    b0, u2 = core.load_json("damage_B0.json"), core.load_json("damage_U2.json")
    ref = core.load_json("baseline_variants.json")["P-free"]
    series = [("B0 (one θ, no damage)", b0["per_panel"], "C7"),
              ("U2 (one θ + threshold damage)", u2["per_panel"], "C1"),
              ("9 free θ", ref["per_panel"], "C0")]
    fig, ax = plt.subplots(figsize=(11, 5))
    x, w = np.arange(9), 0.26
    for i, (lab, per, col) in enumerate(series):
        ax.bar(x + (i - 1) * w, [per[p] for p in core.PANELS], width=w, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}\n{round(byp[p]['dose'], 1):g} nM\n{byp[p]['wash']:g} h" for p in core.PANELS],
                       fontsize=11)
    ax.set_ylabel("SSE per panel")
    ax.legend(fontsize=10, loc="upper left")
    ax.set_title("SSE by panel")
    save(fig, "fig4_panel_sse.png")


def fig5_threshold_mechanism():
    v = core.load_json("damage_U2.json")["params"]
    g = lambda u: v["Gmax"] * u ** v["m"] / (v["KU"] ** v["m"] + u ** v["m"])
    u_final = {c["panel"]: core.pk_trajectory(c, v["kBF"], np.array([0.0, c["t"][-1]]))[2, -1] for c in panels}
    uu = np.logspace(-0.5, 3, 400)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(uu, g(uu) * 1e3, color="C1", lw=2)
    for p, u in u_final.items():
        ax.plot(u, g(u) * 1e3, "ko", ms=5, zorder=5)
        ax.annotate(p, (u, g(u) * 1e3), xytext=(8, -4) if p == "c" else (-4, 7), textcoords="offset points",
                    fontsize=11)
    ax.axvline(v["KU"], color="k", ls="--", lw=0.8, label=f"K_U = {v['KU']:.1f} nM")
    ax.legend(loc="center right", fontsize=10)
    ax.set_ylim(-0.5, v["Gmax"] * 1e3 * 1.15)
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative bound drug U (nM, log scale)")
    ax.set_ylabel("Persistent death rate (×10⁻³ h⁻¹)")
    ax.set_title("U2: fitted persistent death rate vs. cumulative bound drug")
    save(fig, "fig5_threshold_mechanism.png")
    print("   final U per condition:", {p: round(float(u), 1) for p, u in u_final.items()})


def fig6_theta_by_condition():
    dp = core.load_part1_params()
    th = [dp[f"theta_{p}"] for p in core.PANELS]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(9)
    bars = ax.bar(x, th, color="C0", width=0.65)
    for b, p in zip(bars, core.PANELS):
        if p in "hi":
            b.set_facecolor("white")
            b.set_edgecolor("C0")
            b.set_hatch("//")
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 500, f"{b.get_height():,.0f}", ha="center",
                fontsize=10)
    ax.axhline(TC, color="k", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}\n{round(byp[p]['dose'], 1):g} nM\n{byp[p]['wash']:g} h" for p in core.PANELS],
                       fontsize=10.5)
    ax.set_ylabel("Carrying capacity θ (cells)")
    ax.set_ylim(0, 42000)
    ax.set_title("Condition-specific carrying capacity θ")
    ax.legend(handles=[Patch(facecolor="C0", label="Fitted θ (nine free θ, Part 1)"),
                       Patch(facecolor="white", edgecolor="C0", hatch="//", label="Not identifiable (h, i: no plateau)"),
                       Line2D([], [], color="k", ls="--", label=f"Control θ = {TC:,.0f} (fixed in Part 2)")],
              loc="upper right", bbox_to_anchor=(1, 0.86), fontsize=9.5)
    save(fig, "fig6_theta_by_condition.png")


def fig7_parameter_sensitivity():
    s = core.load_json("sensitivity_U2.json")
    d = s["delta_SSE"]
    lab = {"kp": "k_p (growth rate)", "Kmax": "K_max (max direct kill)", "Khalf": "K_half (direct-kill half point)",
           "n": "n (direct-kill steepness)", "kBF": "k_BF (unbinding rate)", "Gmax": "G_max (max persistent kill)",
           "KU": "K_U (damage threshold)", "m": "m (threshold steepness)"}
    order = sorted(d, key=lambda k: max(d[k]["plus10"], d[k]["minus10"]))
    top = max(max(v["plus10"], v["minus10"]) for v in d.values())
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y, h = np.arange(len(order)), 0.38
    for off, key, col, l in [(h / 2, "plus10", "C0", "+10%"), (-h / 2, "minus10", "C1", "−10%")]:
        vals = [d[k][key] for k in order]
        ax.barh(y + off, vals, height=h, color=col, label=f"Parameter {l}")
        for yy, vv in zip(y + off, vals):
            ax.text(max(vv, 0) + top * 0.008, yy, f"{vv:+.3f}", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([lab.get(k, k) for k in order])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"Increase in SSE (best-fit SSE = {s['base_SSE']:.3f})")
    ax.set_xlim(-top * 0.015, top * 1.12)
    ax.set_title("U2 parameter sensitivity: each parameter changed by ±10%, others fixed")
    ax.legend(loc="lower right", fontsize=10)
    save(fig, "fig7_parameter_sensitivity.png")


def all_panels_damage_models():
    fits = {m: core.load_json(f"damage_{m}.json") for m in ["B0", "U2", "S1"]}
    ref = core.load_json("baseline_variants.json")["P-free"]
    sty = [("B0", "C7", ":", "B0: one θ, no damage"), ("U2", "C3", "-", "U2: one θ + threshold damage"),
           ("S1", "C2", "--", "S1: one θ + arrested cells")]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    for ax, c in zip(axes.flat, panels):
        tt = np.linspace(c["t"][1], c["t"][-1], 250)
        ax.axvspan(0, c["wash"], color="0.9", zorder=0)
        ax.plot(c["t"], c["y"], "ko", ms=3.5, zorder=5)
        ax.plot(tt, nine_theta_curve(ref, c, tt), color="C0", lw=2, label="9 free θ (reference)")
        for m, col, ls, lab in sty:
            ax.plot(tt, damage_curve(m, fits[m], c, tt), color=col, ls=ls, lw=2, label=lab)
        ax.axhline(TC, color="0.6", lw=0.7)
        ax.set_title(f"({c['panel']}) {c['dose']:g} nM, {c['wash']:g} h", fontsize=10)
        ax.set_ylim(0, 4.2e4)
    axes.flat[0].legend(fontsize=7, loc="lower right")
    for ax in axes[-1]:
        ax.set_xlabel("Time since dosing (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cell count")
    fig.suptitle(f"SSE ({M} pts): 9 free θ {ref['SSE']:.3f} | one θ: B0 {fits['B0']['SSE']:.3f}, "
                 f"S1 {fits['S1']['SSE']:.3f}, U2 {fits['U2']['SSE']:.3f}   (grey line = θ {TC:,.0f})")
    save(fig, "all_panels_damage_models.png")


def baseline_variants():
    R = core.load_json("baseline_variants.json")
    sty = {"G1": ("C0", "-", "Start t = 0, 9 free θ (Part 1)"),
           "P-free": ("C2", "-", "Start ~24 h, 9 free θ"),
           "P-one": ("C3", "--", "Start ~24 h, one shared θ")}
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    for ax, c in zip(axes.flat, panels):
        ax.axvspan(0, c["wash"], color="0.9", zorder=0)
        ax.plot(c["t"], c["y"], "ko", ms=3.5, zorder=5)
        for k, (col, ls, lab) in sty.items():
            if k not in R:
                continue
            s = R[k]["start_index"]
            tt = np.unique(np.r_[c["t"][s], np.linspace(c["t"][s], c["t"][-1], 300)])
            ax.plot(tt, nine_theta_curve(R[k], c, tt, s), color=col, ls=ls, lw=2, label=lab)
        ax.set_title(f"({c['panel']}) {c['dose']:g} nM, {c['wash']:g} h", fontsize=10)
        ax.set_ylim(0, 4e4)
    axes.flat[0].legend(fontsize=8, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("Time since dosing (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cell count")
    fig.suptitle("SSE on the same points: " + " | ".join(f"{k} {R[k]['SSE']:.3f}" for k in sty if k in R))
    save(fig, "baseline_variants.png")


def cb_vs_u_panel_d():
    v = core.load_json("damage_U2.json")["params"]
    c = byp["d"]
    t = np.linspace(0, 450, 2000)
    Z = core.pk_trajectory(c, v["kBF"], t)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axvspan(0, c["wash"], color="0.9", label=f"Drug on (0–{c['wash']:g} h)")
    ax.plot(t, Z[1], color="C0", lw=2, label="C_B: drug bound right now")
    ax.plot(t, Z[2], color="C1", lw=2, label="U: total drug ever bound (cumulative)")
    ax.axhline(v["KU"], color="k", ls="--", lw=0.8, label=f"Damage threshold K_U = {v['KU']:.1f} nM")
    ax.set_xlabel("Time since dosing (h)")
    ax.set_ylabel("Concentration (nM)")
    ax.set_ylim(0, max(Z[2]) * 1.15)
    ax.set_title(f"Condition d ({c['dose']:g} nM, {c['wash']:g} h): C_B rises then falls, U only rises")
    ax.legend(loc="center right", fontsize=10)
    save(fig, "cb_vs_u_panel_d.png")


for f in [fig1_model_comparison, fig2_key_panels, fig3_plateau_vs_exposure, fig4_panel_sse,
          fig5_threshold_mechanism, fig6_theta_by_condition, fig7_parameter_sensitivity,
          all_panels_damage_models, baseline_variants, cb_vs_u_panel_d]:
    figure(f)
