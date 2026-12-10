"""Graphical abstract, three panels: aging lots -> two methods -> result. 1600 x 800 px PNG plus PDF."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

from experiments.config import Config, cli_config
from experiments.make_figures import COLOR, INK, MUTED, _style

LIFE = {3: "#1c5cab", 2: "#5598e7", 1: "#b7d5f8"}   # one blue ramp: darker = more days left


def _arrow(ax, a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=color, linewidth=0.9))


def _panel_lots(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("1  Aging lots", loc="left", fontsize=10, weight="bold", color=INK)
    w, h, y = 0.2, 0.2, 0.52
    for i, life in enumerate((3, 2, 1)):
        x = 0.14 + i * 0.25
        ax.add_patch(Rectangle((x, y), w, h, facecolor=LIFE[life], edgecolor="white", linewidth=1.5))
        ax.text(x + w / 2, y + h / 2, f"{life} day{'s' if life > 1 else ''}\nleft", ha="center", va="center",
                fontsize=7.5, color="white" if life > 1 else INK)
    _arrow(ax, (0.03, y + h / 2), (0.13, y + h / 2))
    ax.text(0.03, y + h + 0.04, "order\narrives", fontsize=7, color=INK, va="bottom")
    _arrow(ax, (0.83, y + h / 2), (0.97, y + h / 2))
    ax.text(0.98, y + h + 0.04, "unused:\noutdated", fontsize=7, color=INK, va="bottom", ha="right")
    ax.text(0.5, y + h + 0.13, "each day the stock ages by one day", ha="center", fontsize=7, color=MUTED)
    _arrow(ax, (0.74, y - 0.02), (0.74, 0.30))
    ax.text(0.74, 0.26, "demand is served\noldest first", ha="center", va="top", fontsize=7, color=INK)
    ax.text(0.27, 0.26, "too little stock:\nemergency delivery", ha="center", va="top", fontsize=7, color=INK)
    _arrow(ax, (0.27, 0.30), (0.27, y - 0.02))
    ax.text(0.5, 0.02, "Trade-off: waste versus shortage", ha="center", fontsize=7.5, color=INK,
            weight="bold")


def _panel_methods(ax, cfg: Config) -> None:
    sc = pd.read_csv(cfg.out_dir / "scaling.csv").sort_values("m")
    gap = pd.read_csv(cfg.out_dir / "gap.csv")
    ax.plot(sc.m, sc.n_states, color=INK, linewidth=1.0, zorder=1)
    solved = sc[sc.status == "solved"]
    other = sc[sc.status != "solved"]
    ax.scatter(solved.m, solved.n_states, color=INK, s=20, zorder=2)
    ax.scatter(other.m, other.n_states, facecolor="white", edgecolor=INK, s=20, zorder=2)
    for _, r in solved.iterrows():
        ax.annotate(f"{r.seconds:.0f} s" if r.seconds >= 1 else "<1 s", (r.m, r.n_states),
                    xytext=(5, -8), textcoords="offset points", fontsize=6.5, color=MUTED)
    ax.set_yscale("log")
    ax.set_xticks(sc.m)
    ax.set_xlabel("Shelf life on arrival, m (days)")
    ax.set_ylabel("States of the exact model")
    ax.set_title("2  Two methods", loc="left", fontsize=10, weight="bold", color=INK)
    m_exact = int(solved.m.max()) if len(solved) else int(cfg.M_BASE)
    ax.axvspan(sc.m.min() - 0.4, m_exact + 0.5, color=LIFE[1], alpha=0.35, lw=0)
    ax.text(sc.m.min() - 0.3, sc.n_states.max() * 0.6, "exact DP / LP\n(the optimum)", fontsize=7, color=INK,
            va="top")
    ax.text(sc.m.max() + 0.3, sc.n_states.min() * 3, "simulation +\nweekday base stock",
            fontsize=7, color=INK, ha="right", va="bottom")
    ax.set_xlim(sc.m.min() - 0.4, sc.m.max() + 0.4)
    ax.text(0.5, -0.33, f"Base stock with weekday levels stays\n{gap.gap_bswd_crn_pct.min():.1f}–"
            f"{gap.gap_bswd_crn_pct.max():.1f} % above the optimal cost (m = 3)", transform=ax.transAxes,
            ha="center", va="top", fontsize=7, color=INK)


def _panel_result(ax, cfg: Config, s: dict) -> None:
    h = s["hospital"]["2016-2018"]
    md = pd.read_csv(cfg.out_dir / "matched.csv")
    hosp = md.alpha.max()
    sel = md[(md.m == cfg.M_BASE) & (md.alpha == hosp)].set_index("family").waste_at_alpha
    rows = [("Hospital record", 100 * h["waste_rate"], "#555555"),
            ("RULE (order-up-to\nk × 7-day mean)", 100 * float(sel.get("RULE", np.nan)), COLOR["RULE"]),
            ("BS-WD (this paper)", 100 * float(sel.get("BS-WD", np.nan)), COLOR["BS-WD"])]
    y = np.arange(len(rows))[::-1]
    vals = [r[1] for r in rows]
    ax.barh(y, vals, 0.55, color=[r[2] for r in rows])
    for yi, v in zip(y, vals):
        ax.text(v + 0.2, yi, "n/a" if np.isnan(v) else f"{v:.1f} %", va="center", fontsize=8, color=INK,
                weight="bold")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax.set_xlim(0, np.nanmax(vals) * 1.3)
    ax.set_xlabel("Waste rate, % of demand")
    ax.grid(axis="y", visible=False)
    ax.set_title("3  Result, 2016–2018", loc="left", fontsize=10, weight="bold", color=INK)
    ax.text(0.5, -0.33, f"All at the hospital's own shortage rate ({100 * h['shortage_rate']:.1f} %),\n"
            "policies fitted on the previous year only", transform=ax.transAxes, ha="center", va="top",
            fontsize=7, color=INK)


def run(cfg: Config) -> None:
    _style()
    s = json.loads((cfg.out_dir / "data_summary.json").read_text())
    with plt.rc_context({"savefig.bbox": "standard"}):          # keep the exact 1600 x 800 canvas
        fig = plt.figure(figsize=(8, 4))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.55, left=0.03, right=0.985,
                              top=0.78, bottom=0.2)
        fig.text(0.5, 0.95, "Ordering perishable platelets: exact optimization versus simple policies",
                 ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        fig.text(0.5, 0.885, f"Real daily demand of Aachen University Hospital, {s['days']:,} days "
                 "(2008–2018)", ha="center", va="center", fontsize=8.5, color=MUTED)
        _panel_lots(fig.add_subplot(gs[0]))
        _panel_methods(fig.add_subplot(gs[1]), cfg)
        _panel_result(fig.add_subplot(gs[2]), cfg, s)
        cfg.fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(cfg.fig_dir / "graphical_abstract.png", dpi=200)
        fig.savefig(cfg.fig_dir / "graphical_abstract.pdf")
        plt.close(fig)


if __name__ == "__main__":
    run(cli_config())
