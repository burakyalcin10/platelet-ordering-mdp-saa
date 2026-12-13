"""All experiment constants."""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    M_BASE: int = 3
    M_LIST: tuple = (2, 3, 4)
    H: float = 0.01
    P_GRID: tuple = tuple(float(2.0 ** k) for k in range(-6, 7))   # 1/64 .. 64; low end reaches 7 % shortage at m = 3, 4
    K_GRID: tuple = tuple(float(v) for v in np.arange(1.0, 3.0001, 0.125))
    Z_GRID: tuple = tuple(float(v) for v in np.linspace(-1.0, 3.0, 17))
    N_PATHS: int = 100
    N_EVAL: int = 500
    WARMUP: int = 28
    SCALE_WINDOW: int = 28                                         # days of demand that rescale BS-WD-L
    SCALE_WINDOWS: tuple = (7, 14, 21, 28)                         # windows compared after the fact
    VALID_YEARS: tuple = (2013, 2014, 2015)                        # where BS-WD-L was checked before the test
    HORIZON: int = 364
    SEED: int = 20261210
    TEST_YEARS: tuple = (2016, 2017, 2018)
    GAP_FIT_YEAR: int = 2015
    GAP_M_LIST: tuple = (2, 3, 4)                                  # shelf lives of the gap experiment
    ALPHAS_FIXED: tuple = (0.01, 0.025, 0.05)
    N_BOOT: int = 2000
    BLOCK: int = 7
    out_dir: Path = ROOT / "results"

    @property
    def fig_dir(self) -> Path:
        """figures/ for the full run; a private folder for a quick run so it never overwrites the paper's."""
        return ROOT / "figures" if self.out_dir == ROOT / "results" else self.out_dir / "figures"

    @property
    def paper_dir(self) -> Path:
        return ROOT / "paper" if self.out_dir == ROOT / "results" else self.out_dir / "paper"


def get_config(quick: bool = False, **overrides) -> Config:
    cfg = Config()
    if quick:
        cfg = dataclasses.replace(cfg, P_GRID=(0.5, 2.0, 8.0, 32.0), N_PATHS=20, N_EVAL=50, GAP_M_LIST=(2, 3),
                                  K_GRID=(1.0, 1.5, 2.0, 2.5, 3.0), Z_GRID=(-1.0, 0.0, 1.0, 2.0, 3.0),
                                  N_BOOT=200, out_dir=ROOT / "results" / "quick")
    return dataclasses.replace(cfg, **overrides) if overrides else cfg


def cli_config() -> Config:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args, _ = ap.parse_known_args()
    return get_config(args.quick)


def rng(cfg: Config, *tags: int) -> np.random.Generator:
    """Independent, reproducible stream per (tags)."""
    return np.random.default_rng([cfg.SEED, *tags])
