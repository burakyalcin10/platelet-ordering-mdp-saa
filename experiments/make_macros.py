"""Every number quoted in the paper: paper/macros.tex plus two generated tables."""
from __future__ import annotations

import json
import math

import pandas as pd

from experiments.config import Config, cli_config
from perishable.evaluate import frontier_value, split_pooled_gain, yearly_at

NA = "n/a"
NUM_WORDS = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen twenty").split()
ALPHA_WORDS = {1.0: "One", 2.5: "TwoHalf", 5.0: "Five"}
FAM_KEY = {"OPT-DP": "OptDP", "BS-WD": "BSWD", "BS-WD-L": "BSWDL", "RULE": "Rule", "TEXTBOOK": "Textbook"}
YEAR_WORDS = {8: "Eight", 9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve", 13: "Thirteen", 14: "Fourteen",
              15: "Fifteen", 16: "Sixteen", 17: "Seventeen", 18: "Eighteen"}   # data cover 2008-2018


def pct(x: float, nd: int = 1) -> str:
    return NA if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{nd}f}\\%"


def num(x: float, nd: int = 1) -> str:
    return NA if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def tex_num(x: float, nd: int = 1) -> str:
    """Like num, with a typeset minus sign."""
    t = num(float(x), nd)
    if t.startswith("-") and float(t) == 0:             # -0.04 at one decimal is 0.0, not "-0.0"
        t = t[1:]
    return "$-$" + t[1:] if t.startswith("-") else t


def big(n: float) -> str:
    n = int(n)
    if n < 1_000_000:
        return f"{n:,}".replace(",", "{,}")
    e = int(math.floor(math.log10(n)))
    return f"${n / 10**e:.1f}\\times10^{{{e}}}$"


def signed_pct(x: float) -> str:
    v = 100 * x
    return f"{'+' if v > 0 else '$-$' if v < 0 else ''}{abs(v):.0f}\\%"


def signed_pp(x: float) -> str:
    """Difference of two rates in percentage points, with an explicit sign."""
    if x is None or math.isnan(x):
        return NA
    v = 100 * x
    if abs(v) < 1e-9:
        return "0.00"
    nd = 3 if abs(v) < 0.005 else 2            # -0.003 must not print like an exact zero
    return f"{'+' if v > 0 else '$-$'}{abs(v):.{nd}f}"


def _frac(p: float) -> str:
    """Penalties on the 2^k grid as $1/64$ ... $64$."""
    return f"$1/{1 / p:.0f}$" if p < 1 and float(1 / p).is_integer() else f"{p:g}"


def _rescaling_macros(cfg: Config, wf: pd.DataFrame, md: pd.DataFrame, alphas, a_tag) -> dict[str, str]:
    """Where BS-WD-L's pooled gain over BS-WD comes from: yearly shortage rates at each target and
    the split of the gain into spreading shortage differently over the years and deciding better within one."""
    mac, shares, cells = {}, [], 0
    for m in sorted(set(wf[wf.family == "BS-WD-L"].m)):
        m_tag = "" if int(m) == cfg.M_BASE else f"M{NUM_WORDS[int(m)]}"
        ref, new = (wf[(wf.m == m) & (wf.family == f)] for f in ("BS-WD", "BS-WD-L"))
        for a in alphas:
            for fam, rows in (("BS-WD", ref), ("BS-WD-L", new)):
                yearly = yearly_at(rows, a)
                for y, rate in ([] if yearly is None else yearly[1].items()):
                    mac[f"Short{FAM_KEY[fam]}{a_tag(a)}{m_tag}Y{YEAR_WORDS[int(y) % 100]}"] = pct(float(rate), 2)
            total, between, within = split_pooled_gain(ref, new, a)
            cells += 1
            if math.isnan(between):
                continue
            ref_waste = float(md[(md.m == m) & (md.family == "BS-WD") & (md.alpha == a)].waste_at_alpha.iloc[0])
            mac[f"BSWDLMoved{a_tag(a)}{m_tag}"] = pct(ref_waste - between, 2)
            mac[f"BSWDLGain{a_tag(a)}{m_tag}"] = num(100 * total, 2)          # points saved, read as gains
            mac[f"BSWDLBetween{a_tag(a)}{m_tag}"] = num(100 * between, 2)
            mac[f"BSWDLWithin{a_tag(a)}{m_tag}"] = signed_pp(within)
            if total > 0:
                shares.append(between / total)
    if shares:
        mac.update(BSWDLBetweenShareMin=f"{math.floor(100 * min(shares))}\\%", BSWDLSplitCases=WORDS[len(shares)],
                   BSWDLSplitAll=WORDS[cells])
    return mac


def _validation_macros(cfg: Config, va: pd.DataFrame) -> dict[str, str]:
    """BS-WD-L on the validation years, and in how many (window, m, target) cases each window beats BS-WD."""
    def waste_at(g: pd.DataFrame, a: float) -> float:
        tot = g.groupby("param")[["demand", "waste", "shortage"]].sum()
        return frontier_value((tot.shortage / tot.demand).to_numpy(), (tot.waste / tot.demand).to_numpy(), a)

    mac = {}
    for split, tag in (("validation", "Val"), ("test", "Test")):
        wins = cells = 0
        for m, g in va[va.split == split].groupby("m"):
            m_tag = "" if int(m) == cfg.M_BASE else f"M{NUM_WORDS[int(m)]}"
            for a in cfg.ALPHAS_FIXED:
                ref = waste_at(g[g.family == "BS-WD"], a)
                scaled = {w: waste_at(g[(g.family == "BS-WD-L") & (g.window == w)], a) for w in cfg.SCALE_WINDOWS}
                if split == "validation":
                    a_tag = "Alpha" + ALPHA_WORDS[round(100 * a, 1)]
                    mac[f"ValWasteBSWD{a_tag}{m_tag}"] = pct(ref, 2)
                    mac[f"ValWasteBSWDL{a_tag}{m_tag}"] = pct(scaled[cfg.SCALE_WINDOW], 2)
                for v in scaled.values():
                    if not (math.isnan(v) or math.isnan(ref)):
                        cells, wins = cells + 1, wins + (v < ref)
        mac.update({f"{tag}WindowWins": str(wins), f"{tag}WindowCells": str(cells)})
    return mac


def run(cfg: Config) -> None:
    out, paper = cfg.out_dir, cfg.paper_dir
    paper.mkdir(parents=True, exist_ok=True)
    mac: dict[str, str] = {}
    s = json.loads((out / "data_summary.json").read_text())
    tr, te = s["hospital"]["2008-2015"], s["hospital"]["2016-2018"]
    mac.update(NDays=f"{s['days']:,}".replace(",", "{,}"), MeanDemandTrain=num(tr["mean_demand"]),
               MeanDemandTest=num(te["mean_demand"]), HospWasteTest=pct(te["waste_rate"]),
               HospShortTest=pct(te["shortage_rate"]), HospWasteTrain=pct(tr["waste_rate"]),
               HospShortTrain=pct(tr["shortage_rate"]),
               DispersionTest=num(te["var_demand"] / te["mean_demand"]))
    by = s["hospital"]["by_year"]
    yoy = [by[str(y)]["mean_demand"] / by[str(y - 1)]["mean_demand"] - 1 for y in cfg.TEST_YEARS]
    mac.update(DemandChangeMin=signed_pct(min(yoy)), DemandChangeMax=signed_pct(max(yoy)))
    hw = s["hardware"]
    ram = f", {hw['ram_gb']:.0f} GB RAM" if hw.get("ram_gb") else ""
    cpu = (hw.get("cpu_name") or hw.get("processor") or "x86-64").replace("_", "\\_")
    mac["Hardware"] = f"a computer ({cpu}, {hw['cpu_count']} logical cores{ram}; Python {hw['python']}, NumPy {hw['numpy']})"
    mac.update(NBoot=f"{cfg.N_BOOT:,}".replace(",", "{,}"), NPaths=str(cfg.N_PATHS), NEval=str(cfg.N_EVAL))

    rt = out / "runtimes.json"
    if rt.exists():
        times = json.loads(rt.read_text())
        mac["RuntimeMinutes"] = str(max(1, round(sum(times.values()) / 60)))
        longest = max(times, key=times.get)              # which step dominates depends on the machine
        mac["RuntimeLongestStep"] = longest
        mac["RuntimeLongestShare"] = f"{round(100 * times[longest] / sum(times.values()))}\\%"
    gap_all = pd.read_csv(out / "gap.csv")
    if "m" not in gap_all:                               # files written before the gap covered several m
        gap_all = gap_all.assign(m=cfg.M_BASE)
    gap = gap_all[gap_all.m == cfg.M_BASE]               # Table I and the base-case macros
    mac.update(GapBSMin=num(gap.gap_bs_pct.min(), 0), GapBSMax=num(gap.gap_bs_pct.max(), 0),
               GapBSWDMin=tex_num(gap.gap_bswd_crn_pct.min(), 2), GapBSWDMax=tex_num(gap.gap_bswd_crn_pct.max(), 1),
               GapBSWDInMin=tex_num(gap.gap_bswd_in_pct.min(), 2), GapBSWDInMax=tex_num(gap.gap_bswd_in_pct.max(), 2),
               DPSecondsMThree=num(gap.dp_seconds.median()), DPStatesMThree=big(gap.dp_states.iloc[0]),
               DPSimMaxZ=num(((gap.j_dp_sim - gap.g_dp).abs() / gap.j_dp_sim_se).max()),
               GapPMin=num(gap.p.min(), 3), GapPMax=num(gap.p.max(), 0), NPGrid=str(len(gap)),
               GapBSWDInMean=tex_num(gap.gap_bswd_in_pct.mean(), 2),
               GapBSWDOutMean=tex_num(gap.gap_bswd_crn_pct.mean(), 2),
               GapBSWDMaxHi=tex_num((gap.gap_bswd_crn_pct + 1.96 * gap.gap_bswd_crn_se_pct).max(), 1))
    if "dp_cycles" in gap:
        mac["DPCyclesMax"] = str(int(gap.dp_cycles.max()))
    for m, g in gap_all.groupby("m"):                    # every shelf life of the gap experiment
        w = NUM_WORDS[int(m)]
        mac.update({f"GapBSWDMaxM{w}": tex_num(g.gap_bswd_crn_pct.max(), 1),
                    f"GapBSWDOutMeanM{w}": tex_num(g.gap_bswd_crn_pct.mean(), 2),
                    f"GapBSWDInMinM{w}": tex_num(g.gap_bswd_in_pct.min(), 1),
                    f"GapBSWDInMinM{w}Abs": num(abs(g.gap_bswd_in_pct.min()), 1),
                    f"GapBSWDMaxHiM{w}": tex_num((g.gap_bswd_crn_pct + 1.96 * g.gap_bswd_crn_se_pct).max(), 1),
                    f"GapBSMinM{w}": num(g.gap_bs_pct.min(), 0), f"GapBSMaxM{w}": num(g.gap_bs_pct.max(), 0)})
    mac.update(GapBSWDMaxAll=tex_num(gap_all.gap_bswd_crn_pct.max(), 1),
               GapBSWDMaxHiAll=tex_num((gap_all.gap_bswd_crn_pct + 1.96 * gap_all.gap_bswd_crn_se_pct).max(), 1),
               GapBSMinAll=num(gap_all.gap_bs_pct.min(), 0), GapBSMaxAll=num(gap_all.gap_bs_pct.max(), 0),
               GapMMin=str(int(gap_all.m.min())), GapMMax=str(int(gap_all.m.max())))
    show = [v for v in (2.0 ** -6, 2.0 ** -3, 1.0, 8.0, 64.0) if v in set(gap.p)]
    rows = gap[gap.p.isin(show)] if show else gap
    lines = [r"\begin{tabular}{@{}rrrrr@{}}", r"\toprule",
             r"$p$ & $g^*$ & BS & \multicolumn{2}{c}{BS-WD gap (\%)} \\",
             r" & & gap (\%) & in sample & out of sample \\", r"\midrule"]
    for _, r in rows.iterrows():
        lines.append(f"{_frac(r.p)} & {r.g_dp:.3f} & {r.gap_bs_pct:.1f} & {tex_num(r.gap_bswd_in_pct, 2)} & "
                     f"{tex_num(r.gap_bswd_crn_pct, 2)} $\\pm$ {1.96 * r.gap_bswd_crn_se_pct:.2f} \\\\")
    if gap_all.m.nunique() > 1:                          # largest gap over all penalties, per shelf life
        lines += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Largest over all penalties}} \\"]
        for m, g in gap_all.groupby("m"):
            top = g.loc[g.gap_bswd_crn_pct.idxmax()]
            lines.append(f"$m={int(m)}$ & & {g.gap_bs_pct.max():.1f} & {tex_num(g.gap_bswd_in_pct.max(), 2)} & "
                         f"{tex_num(top.gap_bswd_crn_pct, 2)} $\\pm$ {1.96 * top.gap_bswd_crn_se_pct:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (paper / "table_gap.tex").write_text("\n".join(lines) + "\n")

    sc = pd.read_csv(out / "scaling.csv").set_index("m")
    for m, word in NUM_WORDS.items():
        if m in sc.index:
            mac[f"ScaleStatesM{word}"] = big(sc.loc[m, "n_states"])
            mac[f"ScaleActionsM{word}"] = big(sc.loc[m, "n_state_actions"])
            if sc.loc[m, "status"] != "count_only":
                mac[f"ScaleSecM{word}"] = num(sc.loc[m, "seconds"], 1 if sc.loc[m, "seconds"] < 100 else 0)
                mac[f"ScaleCyclesM{word}"] = str(int(sc.loc[m, "cycles"]))
    mac["ScaleLevels"] = str(int(sc.loc[2, "n_states"])) if 2 in sc.index else NA
    mac["ScaleLevelsApprox"] = str(int(round(int(sc.loc[2, "n_states"]), -1))) if 2 in sc.index else NA
    for a, b in ((2, 3), (3, 4), (4, 5), (5, 6)):  # state growth per extra day; not constant for the pruned model
        if a in sc.index and b in sc.index:
            mac[f"ScaleGrowthM{NUM_WORDS[a]}M{NUM_WORDS[b]}"] = str(round(sc.loc[b, "n_states"] / sc.loc[a, "n_states"]))
    mac["ScaleStatusMFour"] = ("solved" if 4 in sc.index and sc.loc[4, "status"] == "solved"
                               else "stopped at the 30-minute limit")

    lp_path = out / "lp_frontier.csv"
    if lp_path.exists():
        lp = pd.read_csv(lp_path)
        lpc = lp[lp.source == "lp_constrained"]
        lpd = lp[lp.source == "dp_penalty"]
        ends = []                                   # LP targets placed exactly at a penalty solution's shortage
        for _, r in lpc.iterrows():
            same = lpd[(lpd.shortage_rate - r.param).abs() < 1e-12]
            if len(same):
                ends.append(abs(r.objective - same.objective.iloc[0]) / same.objective.iloc[0])
        mac.update(LPVars=big(lpc.n_vars.iloc[0]), LPCons=big(lpc.n_cons.iloc[0]),
                   LPSecondsMax=num(lpc.seconds.max(), 0), LPSecondsMin=num(lpc.seconds.min(), 0),
                   LPDPSeconds=num(lpd.seconds.median()), LPNTargets=str(len(lpc)),
                   LPEndRelDiff=(f"$10^{{{int(math.floor(math.log10(max(ends))))}}}$" if ends and max(ends) > 0
                                 else "machine precision"))

    md_path = out / "matched.csv"
    if md_path.exists():
        md, dd = pd.read_csv(md_path), pd.read_csv(out / "matched_diffs.csv")
        alphas = sorted(md.alpha.unique())
        hosp = max(alphas)
        def a_tag(a: float) -> str:
            if a == hosp:
                return "AlphaHosp"
            return "Alpha" + ALPHA_WORDS.get(round(100 * a, 1), "ABCDEFGH"[alphas.index(a)])

        for m in sorted(md.m.unique()):
            m_tag = "" if int(m) == cfg.M_BASE else f"M{NUM_WORDS[int(m)]}"
            for a in alphas:
                for fam, key in FAM_KEY.items():
                    v = md[(md.m == m) & (md.family == fam) & (md.alpha == a)].waste_at_alpha
                    if len(v):
                        mac[f"Waste{key}{a_tag(a)}{m_tag}"] = pct(float(v.iloc[0]), 2)
        by_path = out / "matched_by_year.csv"
        if by_path.exists():                       # e.g. WasteRuleAlphaTwoHalfMFourYSixteen
            for _, r in pd.read_csv(by_path).iterrows():
                m_tag = "" if int(r.m) == cfg.M_BASE else f"M{NUM_WORDS[int(r.m)]}"
                y_tag = "Y" + YEAR_WORDS[int(r.year) % 100]
                mac[f"Waste{FAM_KEY[r.family]}{a_tag(float(r.alpha))}{m_tag}{y_tag}"] = pct(float(r.waste_at_alpha), 2)
        wf_path = out / "walkforward.csv"
        if wf_path.exists():                       # lowest pooled shortage at which RULE outdates nothing
            wf = pd.read_csv(wf_path)
            for (fam, m), g in wf[wf.family.isin(["RULE", "BS-WD-L"])].groupby(["family", "m"]):
                pooled = g.groupby("param")[["waste", "shortage", "demand"]].sum()
                zero = pooled[pooled.waste == 0]
                m_tag = "" if int(m) == cfg.M_BASE else f"M{NUM_WORDS[int(m)]}"
                mac[f"{FAM_KEY[fam]}ZeroWasteShort{m_tag}"] = (pct(float((zero.shortage / zero.demand).min()), 1)
                                                               if len(zero) else NA)
            mac.update(_rescaling_macros(cfg, wf, md, alphas, a_tag))
            if "fit_seconds" in wf:                # what SAA costs per penalty and year, by shelf life
                for m, g in wf[(wf.family == "BS-WD") & wf.fit_seconds.notna()].groupby("m"):
                    mac[f"SAASecM{NUM_WORDS[int(m)]}"] = num(g.fit_seconds.median(), 1)
                    mac[f"SAAEvalsM{NUM_WORDS[int(m)]}"] = str(int(round(g.fit_iterations.median())))
        ld = dd[(dd.a == "BS-WD-L") & (dd.b == "BS-WD")]       # in how many (m, target) cells it is lower, and surely so
        mac.update(BSWDLvsBSWDCells=WORDS[len(ld)], BSWDLvsBSWDLowerCount=WORDS[int((ld["diff"] < 0).sum())],
                   BSWDLvsBSWDSigCount=WORDS[int((ld["hi"] < 0).sum())])
        if by_path.exists():                       # within single years: who wastes less, where either wastes at all
            by = pd.read_csv(by_path).pivot_table(index=["m", "year", "alpha"], columns="family", values="waste_at_alpha")
            if {"BS-WD", "BS-WD-L"} <= set(by.columns):
                pair = by[["BS-WD", "BS-WD-L"]].dropna()
                live = pair[pair.max(axis=1) > 1e-12]
                mac.update(BSWDLYearCases=str(len(live)),
                           BSWDLYearWins=str(int((live["BS-WD-L"] < live["BS-WD"] - 1e-12).sum())))
        for _, r in dd.iterrows():
            m_tag = "" if int(r.m) == cfg.M_BASE else f"M{NUM_WORDS[int(r.m)]}"
            name = f"{FAM_KEY[r.a]}vs{FAM_KEY[r.b]}Diff{a_tag(float(r.alpha))}{m_tag}"
            mac[name] = signed_pp(float(r["diff"]))
            mac[name + "Lo"] = signed_pp(float(r["lo"]))
            mac[name + "Hi"] = signed_pp(float(r["hi"]))
        for (fa, fb, m), g in dd.groupby(["a", "b", "m"]):    # largest difference over all targets, no sign
            largest = 100 * g["diff"].abs().max()
            m_tag = "" if int(m) == cfg.M_BASE else f"M{NUM_WORDS[int(m)]}"
            mac[f"{FAM_KEY[fa]}vs{FAM_KEY[fb]}MaxAbsDiff{m_tag}"] = (
                NA if math.isnan(largest) else f"{largest:.{3 if largest < 0.005 else 2}f}")
        head = " & ".join([f"{100 * a:g}\\%" if a != hosp else f"{100 * a:.1f}\\% (hospital)" for a in alphas])
        ncol = len(alphas) + 1
        lines = [r"\begin{tabular}{@{}l" + "r" * len(alphas) + "@{}}", r"\toprule",
                 r"Shortage target & " + head + r" \\", r"\midrule",
                 r"\multicolumn{" + str(ncol) + r"}{@{}l}{\emph{Waste rate at the target (\%)}}\\"]
        for fam in ("OPT-DP", "BS-WD", "BS-WD-L", "RULE", "TEXTBOOK"):
            vals = [md[(md.m == cfg.M_BASE) & (md.family == fam) & (md.alpha == a)].waste_at_alpha for a in alphas]
            lines.append(fam + " & " + " & ".join(num(100 * float(v.iloc[0]), 2) if len(v) else NA for v in vals) + r" \\")
        lines += [r"\midrule", r"\multicolumn{" + str(ncol) + r"}{@{}l}{\emph{Difference in points, 95\% interval below}}\\"]
        for a_f, b_f in (("BS-WD", "RULE"), ("BS-WD", "TEXTBOOK"), ("OPT-DP", "BS-WD"), ("BS-WD-L", "BS-WD")):
            est, ci = [], []
            for a in alphas:
                sel = dd.loc[(dd.m == cfg.M_BASE) & (dd.a == a_f) & (dd.b == b_f) & (dd.alpha == a)]
                vals = sel[["diff", "lo", "hi"]].to_numpy(dtype=float)
                if not len(vals) or math.isnan(vals[0, 0]):
                    est.append(NA)
                    ci.append("")
                else:
                    d, lo, hi = (signed_pp(float(v)) for v in vals[0])
                    est.append(d)
                    ci.append(f"\\scriptsize[{lo}, {hi}]")
            lines.append(f"{a_f} $-$ {b_f} & " + " & ".join(est) + r" \\")
            lines.append(" & " + " & ".join(ci) + r" \\[1pt]")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (paper / "table_matched.tex").write_text("\n".join(lines) + "\n")

    va_path = out / "validation.csv"
    if va_path.exists():
        mac.update(_validation_macros(cfg, pd.read_csv(va_path)))

    body = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(mac.items()))
    (paper / "macros.tex").write_text("% generated by experiments/make_macros.py - do not edit\n" + body + "\n")


if __name__ == "__main__":
    run(cli_config())
