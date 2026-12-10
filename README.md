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
paper (%HARDWARE%):

| Step | Time |
|---|---|
| %RUNTIMES% | |

All randomness comes from one seed (`experiments/config.py`, `SEED`), split into independent
streams per experiment, so two runs give identical files.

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

%RULE_NOTE%
