"""Re-create every number, table and figure in the paper from the raw data.

    python reproduce.py            # full run (about 15 min on a laptop; DP scaling up to m = 3)
    python reproduce.py --all      # also solve the m = 4 DP for the scaling figure (up to 30 min more)
    python reproduce.py --quick    # smoke run (about 2 min), written to results/quick/ only

Each step reads only data/ and what earlier steps wrote to results/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from experiments import (exp_data, exp_gap, exp_lp, exp_matched, exp_walkforward,  # noqa: E402
                         make_figures, make_graphical_abstract, make_macros, scaling)
from experiments.config import get_config  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small grids and sample sizes; results/quick/")
    ap.add_argument("--all", action="store_true", help="include the m = 4 DP in the scaling experiment")
    ap.add_argument("--out", type=Path, help="write everything under this folder instead (used by the tests)")
    args = ap.parse_args(argv)
    cfg = get_config(args.quick, **({"out_dir": args.out} if args.out else {}))
    steps = [
        ("data summary", lambda: exp_data.run(cfg)),
        ("optimality gap (DP vs SAA)", lambda: exp_gap.run(cfg)),
        ("DP scaling", lambda: scaling.run(cfg, m_list=(2, 3, 4) if args.all else (2, 3))),
        ("constrained LP frontier", lambda: exp_lp.run(cfg, m=2, n_alpha=3) if args.quick else exp_lp.run(cfg)),
        ("walk-forward replay", lambda: exp_walkforward.run(cfg)),
        ("matched-service comparison", lambda: exp_matched.run(cfg)),
        ("figures", lambda: make_figures.run(cfg)),
        ("paper macros and tables", lambda: make_macros.run(cfg)),
        ("graphical abstract", lambda: make_graphical_abstract.run(cfg)),
    ]
    t_all = time.perf_counter()
    times: dict[str, float] = {}
    for name, step in steps:
        t = time.perf_counter()
        print(f"[{name}] ...", flush=True)
        step()
        times[name] = round(time.perf_counter() - t, 1)
        print(f"[{name}] done in {times[name]:.1f} s", flush=True)
        (cfg.out_dir / "runtimes.json").write_text(json.dumps(times, indent=1))   # read by the macros step
    print(f"all steps done in {time.perf_counter() - t_all:.1f} s; results in {cfg.out_dir}, "
          f"figures in {cfg.fig_dir}, paper inputs in {cfg.paper_dir}")


if __name__ == "__main__":
    main()
