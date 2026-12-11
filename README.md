# Ordering perishable platelets: exact DP versus simulation-optimized base stock

Code and data for the term paper *"Ordering Perishable Platelets Under Weekly Demand: Exact Dynamic
Programming Versus Simulation-Optimized Base-Stock Policies"* (IEEE format, `paper/main.pdf`).

A hospital blood bank orders platelets every day. A unit can be used for only a few days after it
arrives, so ordering too much means outdated units (waste) and ordering too little means an
emergency delivery (shortage). We write the daily ordering decision as an average-cost Markov
decision process with a weekly cycle, solve it exactly by relative value iteration (and, with a
service constraint, as a linear program), and compare it with a weekday base-stock policy whose
seven levels are tuned by sample average approximation with common random numbers. All policies
are fitted on one year of real demand and replayed on the next year's real demand.

## Data

`data/aachen_platelets_2008_2018.csv`: daily platelet demand, outdated units and orders of the
University Hospital Aachen, 1 January 2008 to 31 December 2018 (4,018 days). Source: Schilling,
Rickmann, Hutschenreuter and Spreckelsen, *JMIR Medical Informatics* 10(2):e29978, 2022,
doi:[10.2196/29978](https://doi.org/10.2196/29978), published under the Creative Commons
Attribution 4.0 licence. The file is an unchanged copy; `src/perishable/data.py` checks its
SHA-256 on every load. See `data/README.md`.

## Setup

Python 3.13 (tested with 3.13.5 on Windows 11); package versions are pinned in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m pytest              # unit tests and quick end-to-end checks
```

## Reproduce the paper

```bash
python reproduce.py           # every number, table and figure in the paper
python reproduce.py --all     # also solves the m = 4 DP for the scaling figure
python reproduce.py --quick   # small smoke run, written to results/quick/ only
cd paper && latexmk -pdf main.tex
```

`reproduce.py` prints the wall time of each step. Runtimes measured on the machine used for the
paper (a laptop with an AMD processor, family 23 model 96, 16 logical cores, 15.4 GB RAM, Windows 11, Python 3.13.5; the code runs on one core):

| Step | Time |
|---|---|
| data summary | 0.2 s |
| optimality gap (DP vs SAA) | 121 s (2 min) |
| DP scaling | 8.7 s |
| constrained LP frontier | 1,626 s (27 min) |
| walk-forward replay | 302 s (5 min) |
| matched-service comparison | 8.8 s |
| figures | 3.6 s |
| paper macros and tables | 0.1 s |
| graphical abstract | 1.5 s |
| **total** | **2,073 s (35 min)** |

`python reproduce.py --all` adds about 32 min for the m = 4 DP, which stops at its
30-minute budget. Times vary between runs on the same laptop (the gap step took 74 s in an earlier run and
121 s in this one); the results do not.

All randomness comes from one seed (`experiments/config.py`, `SEED`), split into independent
streams per experiment, so two runs give identical results; only the recorded run times
(timing columns, `results/runtimes.json`) and file dates inside the PDF figures change.

## Where things are

| Path | Contents |
|---|---|
| `src/perishable/data.py` | loading and checking the data set |
| `src/perishable/demand.py` | weekday negative binomial demand model, sampling |
| `src/perishable/sim.py` | day-by-day simulator (oldest first, expiry, emergency orders) |
| `src/perishable/policies.py` | base-stock, weekday base-stock, textbook and RULE policies |
| `src/perishable/dp.py` | exact MDP: transition tables, relative value iteration |
| `src/perishable/lp.py` | constrained MDP as a linear program; exact stationary metrics |
| `src/perishable/saa.py` | sample average approximation search for base-stock levels |
| `src/perishable/evaluate.py` | walk-forward replay, frontier interpolation, block bootstrap |
| `experiments/` | one script per experiment, figures, paper macros, graphical abstract |
| `results/` | experiment outputs (CSV, JSON) |
| `figures/` | paper figures and the graphical abstract |
| `paper/` | LaTeX source; `macros.tex` and `table_*.tex` are generated |
| `tests/` | unit tests and quick end-to-end tests |

## Authorship

Burak Yalçın and Serhat Buğra Tana. The RULE baseline (`Rule.order` in
`src/perishable/policies.py`) was planned as Burak Yalçın's part of the code; at his request it was
written by Claude, an AI coding assistant, and checked against `tests/test_rule.py`.
