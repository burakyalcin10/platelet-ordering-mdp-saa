"""Paper figures, drawn only from files in results/ (validated palette, no dual axes)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.config import Config, cli_config

# Categorical slots (validated: CVD separation passes; contrast WARN -> markers + direct labels).
# BS-WD-L is a darker step of the BS-WD blue (same levels, rescaled): normal-vision dE 17.5 to BS-WD, 16.9 to
# OPT-DP; its lightness sits just under the band, so it also gets its own marker and legend entry.
COLOR = {"BS-WD": "#257de0", "BS-WD-L": "#0f4a96", "RULE": "#f47230", "TEXTBOOK": "#00b894", "OPT-DP": "#333333"}
MARKER = {"BS-WD": "o", "BS-WD-L": "D", "RULE": "s", "TEXTBOOK": "^", "OPT-DP": None}
LINE = {"OPT-DP": "--", "BS-WD-L": "-."}                       # BS-WD and BS-WD-L also apart in grey
LABEL = {"BS-WD": "BS-WD (SAA)", "BS-WD-L": "BS-WD-L", "RULE": "RULE", "TEXTBOOK": "TEXTBOOK",
         "OPT-DP": "OPT-DP (exact)"}
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e3e3e3"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.2, "lines.markersize": 3, "savefig.bbox": "tight", "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
    })


def _save(fig, name: str, cfg: Config) -> None:
    cfg.fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.fig_dir / f"{name}.pdf")
    fig.savefig(cfg.fig_dir / f"{name}.png", dpi=200)
    plt.close(fig)


def fig_data(cfg: Config) -> None:
    s = json.loads((cfg.out_dir / "data_summary.json").read_text())
    """Two panels stacked, so each spans the full column width."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 3.3))
    x = np.arange(7)
    a.bar(x - 0.2, s["weekday_mean"]["2008-2018"], 0.38, color="#84b9f3", label="2008–2018")
    a.bar(x + 0.2, s["weekday_mean"]["2016-2018"], 0.38, color="#257de0", label="2016–2018")
    a.set_xticks(x, WEEKDAYS)
    a.set_ylabel("Mean units per day")
    a.set_title("(a) Demand by weekday")
    a.set_ylim(0, max(s["weekday_mean"]["2016-2018"]) * 1.4)
    a.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.0, columnspacing=1.0)
    yrs = sorted(int(y) for y in s["hospital"]["by_year"])
    w = [100 * s["hospital"]["by_year"][str(y)]["waste_rate"] for y in yrs]
    e = [100 * s["hospital"]["by_year"][str(y)]["shortage_rate"] for y in yrs]
    b.plot(yrs, w, color=INK, marker="o", label="outdated")
    b.plot(yrs, e, color=INK, marker="s", linestyle="--", label="emergency")
    b.axvspan(2015.5, 2018.5, color=GRID, alpha=0.6, lw=0)
    b.text(2017, 0.6, "test years", ha="center", va="bottom", color=MUTED, fontsize=7)
    b.set_ylabel("% of demand")
    b.set_title("(b) Hospital record")
    b.set_xticks(yrs, [str(y) for y in yrs])
    b.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.8, columnspacing=1.2)
    b.set_ylim(0, max(w) * 1.45)
    fig.tight_layout(h_pad=0.8)
    _save(fig, "fig_data", cfg)


def _frontiers(cfg: Config, m: int) -> dict:
    wf = pd.read_csv(cfg.out_dir / "walkforward.csv")
    wf = wf[wf.m == m]
    g = wf.groupby(["family", "param"])[["waste", "shortage", "demand"]].sum().reset_index()
    g["s"] = 100 * g.shortage / g.demand
    g["w"] = 100 * g.waste / g.demand
    return {f: d.sort_values("s") for f, d in g.groupby("family")}


def fig_frontier(cfg: Config) -> None:
    """Full-width figure, one panel per shelf life; log waste axis so the hospital and the frontiers both show."""
    from matplotlib.ticker import FuncFormatter
    s = json.loads((cfg.out_dir / "data_summary.json").read_text())
    ms = [m for m in cfg.M_LIST if _frontiers(cfg, m)]
    fig, axes = plt.subplots(1, len(ms), figsize=(7.16, 2.35), sharey=True, squeeze=False)
    axes = axes[0]
    h = s["hospital"]["2016-2018"]
    for ax, m in zip(axes, ms):
        fr = _frontiers(cfg, m)
        for a in (*cfg.ALPHAS_FIXED, h["shortage_rate"]):
            ax.axvline(100 * a, color=MUTED, linestyle=":", linewidth=0.7, zorder=1)
        notes = 0                                            # zero-waste notes in this panel, stacked
        for fam in ("OPT-DP", "BS-WD", "BS-WD-L", "TEXTBOOK", "RULE"):
            if fam not in fr:
                continue
            d = fr[fam][fr[fam].w > 0]                       # zero waste cannot sit on a log axis
            ax.plot(d.s, d.w, color=COLOR[fam], marker=MARKER[fam], label=LABEL[fam],
                    linestyle=LINE.get(fam, "-"), markeredgecolor="white",
                    markeredgewidth=0.5, zorder=3 if fam == "OPT-DP" else 2)
            zero = fr[fam][fr[fam].w <= 0]
            if len(zero) and zero.s.min() < 12:              # say so, or the line just leaves the panel
                s0 = float(zero.s.min())
                ax.annotate(f"{fam}: no waste from\n{s0:.1f} % shortage on", xy=(s0, 0.01),
                            xytext=(0.2, 0.64 - 0.19 * notes),   # above the curves
                            textcoords="axes fraction", fontsize=6.5, color=COLOR[fam], va="center",
                            arrowprops=dict(arrowstyle="-|>", color=COLOR[fam], lw=0.6, mutation_scale=6,
                                            shrinkA=1, shrinkB=2))
                notes += 1
        ax.plot(100 * h["shortage_rate"], 100 * h["waste_rate"], marker="*", color="black", markersize=9,
                linestyle="none", zorder=4, label="Hospital record 2016–18")
        for y in ("2016", "2017", "2018"):
            r = s["hospital"]["by_year"][y]
            ax.plot(100 * r["shortage_rate"], 100 * r["waste_rate"], marker="x", color="black",
                    markersize=3.5, linestyle="none", zorder=4)
            if ax is axes[0]:
                ax.annotate(y, (100 * r["shortage_rate"], 100 * r["waste_rate"]), xytext=(3, -8),
                            textcoords="offset points", fontsize=5.5, color=MUTED)
        ax.set_yscale("log")
        ax.set_ylim(0.01, 30)
        ax.set_xlim(0, 12)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(f"m = {m} days" + (" (base case)" if m == cfg.M_BASE else ""))
        ax.set_xlabel("Shortage rate (% of demand)")
    axes[0].set_ylabel("Waste rate (% of demand, log)")
    hand, lab = axes[list(ms).index(cfg.M_BASE) if cfg.M_BASE in ms else 0].get_legend_handles_labels()
    fig.legend(hand, lab, loc="upper center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.8)
    _save(fig, "fig_frontier", cfg)


def fig_scaling(cfg: Config) -> None:
    sc = pd.read_csv(cfg.out_dir / "scaling.csv").sort_values("m")
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    ax.plot(sc.m, sc.n_states, color=INK, linewidth=1.0, zorder=1)
    for status, mk, face in (("solved", "o", INK), ("timeout", "o", "white"), ("count_only", "x", INK)):
        d = sc[sc.status == status]
        if d.empty:                                  # no legend entry for a status nothing has
            continue
        style = dict(color=INK) if mk == "x" else dict(facecolor=face, edgecolor=INK)
        ax.scatter(d.m, d.n_states, marker=mk, s=22, zorder=2, **style,
                   label={"solved": "solved", "timeout": "time limit reached", "count_only": "size only"}[status])
        for _, r in d.iterrows():
            if status != "count_only":
                txt = (f"stopped after {r.seconds / 60:.0f} min" if status == "timeout"
                       else f"{r.seconds:.0f} s" if r.seconds >= 1 else f"{r.seconds:.2f} s")
                ax.annotate(txt,
                            (r.m, r.n_states), xytext=(4, -9), textcoords="offset points",
                            fontsize=6.5, color=MUTED)
    ax.set_yscale("log")
    ax.set_xticks(sc.m)
    ax.set_xlabel("Remaining shelf life on arrival, m (days)")
    ax.set_ylabel("States (stationary MDP)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig_scaling", cfg)


def fig_lp(cfg: Config) -> None:
    path = cfg.out_dir / "lp_frontier.csv"
    if not path.exists():
        return
    fr = pd.read_csv(path)
    dp = fr[fr.source == "dp_penalty"].sort_values("shortage_rate")
    lp = fr[fr.source == "lp_constrained"].sort_values("shortage_rate")
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.plot(100 * lp.shortage_rate, 100 * lp.waste_rate, color=COLOR["BS-WD"], marker="o", markersize=5,
            linestyle="none", label="LP, one solve per shortage target")   # no line: the frontier between
    #                                                                          targets is not computed
    ax.plot(100 * dp.shortage_rate, 100 * dp.waste_rate, color=INK, marker="x", markersize=5,
            linestyle="none", label="DP, one solve per penalty $p$")
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Shortage rate (% of demand)")
    ax.set_ylabel("Waste rate (%, log)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    _save(fig, "fig_lp", cfg)


def run(cfg: Config) -> None:
    _style()
    fig_data(cfg)
    if (cfg.out_dir / "walkforward.csv").exists():
        fig_frontier(cfg)
    if (cfg.out_dir / "scaling.csv").exists():
        fig_scaling(cfg)
    fig_lp(cfg)


if __name__ == "__main__":
    run(cli_config())
