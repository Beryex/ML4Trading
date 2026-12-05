"""Run configuration: every knob a train or backtest run reads, with its default.

A run is resolved from three layers, later ones winning: the class defaults below, the method's
block in ``METHOD_DEFAULTS``, and explicit overrides (a hyperparameter grid, or a test). Unknown
keys are refused by name, so a typo can never silently fall back to a default.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

SESSION_MINUTES = 390  # one regular US equity session, 09:30-16:00 ET
BAR_MINUTES = 30  # the dataset's bar width
TRADING_DAYS_PER_YEAR = 252
TIMEZONE = "America/New_York"
BENCHMARK = "VOO"  # the market every book's alpha and beta are measured against


@dataclass(frozen=True)
class FoldConfig:
    """The walk-forward calendar (see ``ml4trading.folds``)."""

    train_months: int = 36
    val_months: int = 12
    step_months: int = 1
    path_start: str = "2020-01-01"  # first test month
    path_end: str = "2026-08-31"  # last test month must end on or before this day
    embargo_days: int = 5  # sessions dropped between a fit window and what it is scored on


@dataclass(frozen=True)
class CostConfig:
    """Transaction costs. The spread is ONE fixed quoted spread for every symbol and period; a
    leg that grows |position| (entry) pays ``entry_spread_fraction`` of it and a leg that
    shrinks |position| (exit) pays ``exit_spread_fraction`` of it -- entries are modelled as
    passive limit orders, exits as market orders. Commission is a tiered per-share schedule
    with a per-order minimum."""

    spread_bps: float = 4.0
    entry_spread_fraction: float = 0.0
    exit_spread_fraction: float = 0.5
    commission_per_share: float = 0.0035
    commission_min_per_order: float = 0.35
    borrow_rate_annual: float = 0.01  # charged on short notional, per held session
    # square-root price impact when N users follow the same orders (ml4trading/impact.py): N
    # (0 = off), the coefficient Y, each user's account, and whether the users' accounts grow
    # with the simulated one (then Q = N x the order) instead of staying at impact_account
    impact_users: float = 0.0
    impact_coef: float = 1.0
    impact_account: float = 20000.0
    impact_compounding: bool = False

    @property
    def spread(self) -> float:
        return self.spread_bps * 1e-4


@dataclass(frozen=True)
class SelectorConfig:
    """``liquidity``: over the selection window, keep a symbol iff it has realized labels on
    enough sessions and its median per-period dollar volume clears the floor; keep the
    ``selection_cap`` most liquid."""

    name: str = "liquidity"
    selection_cap: int = 100
    min_dollar_volume: float = 1_000_000.0
    min_coverage_sessions: int = 20


@dataclass(frozen=True)
class TraderConfig:
    """``proportional``: per period, the top ``number_of_symbols_to_buy`` names by
    |decision metric| under the selection strategy, weighted proportionally to it, capped,
    then cost-gated (see ``ml4trading.trader``)."""

    name: str = "proportional"
    number_of_symbols_to_buy: int = 10
    max_symbol_weight: float = 0.7
    symbol_selection_strategy: str = "BOTH"  # BOTH | BUY_LONG | SELL_SHORT
    sizing_friction_theta: float = 2.0
    gross_exposure_cap: float = 1.0
    cost_safety_factor: float = 1.0
    # impact-aware order rules (ml4trading/impact.py; both off by default). impact_aware: the
    # cost gate and the sizing friction add each planned order's expected impact (rule A).
    # participation_cap: every order is scaled down until its users' total Q is at most this
    # fraction of the name's ADV (rule B; 0 = off)
    impact_aware: bool = False
    participation_cap: float = 0.0


@dataclass(frozen=True)
class RunConfig:
    method: str
    K: int  # period minutes: a multiple of BAR_MINUTES; 390 = a session; 390 x N = N sessions
    model: dict[str, Any] = field(default_factory=dict)
    selector: SelectorConfig = field(default_factory=SelectorConfig)
    trader: TraderConfig = field(default_factory=TraderConfig)
    folds: FoldConfig = field(default_factory=FoldConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    capital: float = 20000.0  # the starting cash
    # True: every period sizes against the whole equity, so gains are reinvested. False: against
    # min(capital, equity) -- a fixed capital basis whose gains above it stay in cash.
    reinvest: bool = True

    @property
    def hold_overnight(self) -> bool:
        return bool(self.model["hold_overnight"])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> RunConfig:
        return cls(
            method=d["method"],
            K=int(d["K"]),
            model=dict(d["model"]),
            selector=_build(SelectorConfig, d["selector"]),
            trader=_build(TraderConfig, d["trader"]),
            folds=_build(FoldConfig, d["folds"]),
            costs=_build(CostConfig, d["costs"]),
            capital=float(d["capital"]),
            reinvest=bool(d["reinvest"]),
        )


#: A single-ETF buy-and-hold: one name, the whole (1.0-capped) book, held overnight.
_SINGLE_ETF_HOLD: dict[str, Any] = {
    "K": 390,
    "model": {"hold_overnight": True},
    "selector": {"name": "liquidity"},
    "trader": {"name": "proportional", "number_of_symbols_to_buy": 1, "max_symbol_weight": 1.0},
}

#: Each method's own defaults over the class defaults above.
METHOD_DEFAULTS: dict[str, dict[str, Any]] = {
    # 100 % VOO (S&P 500): the buy-and-hold baseline every learned model is compared to.
    "investment": _SINGLE_ETF_HOLD,
    # 100 % QQQ (Nasdaq-100): the technology-heavy buy-and-hold baseline.
    "investment_tech": _SINGLE_ETF_HOLD,
    # Last week's change as the forecast (reverse: its negative), rebalanced once per 5-session
    # block, the default trader on top. ``--set K=390`` is the daily version.
    "momentum": {"K": 1950, "model": {"hold_overnight": True, "reverse": False}},
    # An elastic net on the ML4Investment features (ml4trading.models.learned.linear).
    "linear": {
        "K": 390,
        "model": {
            "hold_overnight": True,
            "alpha_ratio": 0.01,  # a point of grids/linear.yaml
            "l1_ratio": 0.5,  # scikit-learn ElasticNet's default
            # the next session's return, as before; a longer label looks that many sessions ahead
            # (Jegadeesh & Titman 1993 and Gu, Kelly & Xiu 2020 predict at monthly horizons)
            "horizon": 1,
            # the label is the sum of the horizon's returns; "mean": their average, per-session
            # units (the units a cost gate sees: Gârleanu & Pedersen 2013)
            "horizon_scale": "sum",
            # the half-life, in sessions, of the exponential average the traded predictions are
            # smoothed by over each symbol's recent rows; 0 = off, the predictions as they are
            # (ml4trading/models/learned/smoothing.py)
            "smooth_halflife": 0,
            # False: ML4Investment's features alone; True adds the slow cross-sectional features
            # from the literature (ml4trading/features/slow.py). Fixed for a run: it cannot be
            # searched in a grid
            "extra_features": False,
            # what the fit's label is divided by: "none", the symbol's trailing volatility ("vol":
            # predictions come back times the period's median volatility, so the trader ranks by
            # the risk-adjusted forecast; "vol_return": times each name's own), over vol_window
            # rows, ending two rows before the row (LABEL_LAG in models/learned/risk_adjust.py).
            # Moskowitz, Ooi & Pedersen 2012 scale by an ex-ante volatility estimate of about 60
            # days; Ang, Hodrick, Xing & Zhang 2006 measure it over a short trailing window; 63 =
            # a quarter, as the slow features' ivol_63
            "risk_adjust": "none",
            "vol_window": 63,
            "feature_set": "all",  # every column; or a name in ml4trading/features/feature_sets/
            # a convergence cap, not a model choice: scikit-learn's default 1000 stops short at the
            # grid's smallest alpha_ratio, which took 59,010 iterations (0.4 s) on a full fit slice
            # and up to 241,123 on the synthetic test data
            "max_iter": 1_000_000,
        },
    },
    # LightGBM on the same features (ml4trading.models.learned.nonlinear): LightGBM 4's own
    # defaults for every boosting parameter.
    "nonlinear": {
        "K": 390,
        "model": {
            "hold_overnight": True,
            "loss": "l1",  # ML4Investment's TRAIN_OBJECTIVE, regression_l1
            "label": "raw",  # the realized return as it is; the variants: models.learned.labels
            "feature_transform": "none",  # the features as they are; "cs_rank": ranked per period
            "stock_id": "categorical",  # the stock code as a categorical feature; "drop": unused
            "feature_set": "all",  # every column; or a name in ml4trading/features/feature_sets/
            # the next session's return, as before; a longer label looks that many sessions ahead
            # (Jegadeesh & Titman 1993 and Gu, Kelly & Xiu 2020 predict at monthly horizons)
            "horizon": 1,
            # the label is the sum of the horizon's returns; "mean": their average, per-session
            # units (the units a cost gate sees: Gârleanu & Pedersen 2013)
            "horizon_scale": "sum",
            # the half-life, in sessions, of the exponential average the traded predictions are
            # smoothed by over each symbol's recent rows; 0 = off, the predictions as they are
            # (ml4trading/models/learned/smoothing.py)
            "smooth_halflife": 0,
            # False: ML4Investment's features alone; True adds the slow cross-sectional features
            # from the literature (ml4trading/features/slow.py). Fixed for a run: it cannot be
            # searched in a grid
            "extra_features": False,
            # what the fit's label is divided by: "none", the symbol's trailing volatility ("vol":
            # predictions come back times the period's median volatility, so the trader ranks by
            # the risk-adjusted forecast; "vol_return": times each name's own), over vol_window
            # rows, ending two rows before the row (LABEL_LAG in models/learned/risk_adjust.py).
            # Moskowitz, Ooi & Pedersen 2012 scale by an ex-ante volatility estimate of about 60
            # days; Ang, Hodrick, Xing & Zhang 2006 measure it over a short trailing window; 63 =
            # a quarter, as the slow features' ivol_63
            "risk_adjust": "none",
            "vol_window": 63,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "learning_rate": 0.1,
            "n_estimators": 100,
            "feature_fraction": 1.0,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "lambda_l1": 0.0,
            "lambda_l2": 0.0,
            "max_depth": -1,
            "min_gain_to_split": 0.0,
            "min_sum_hessian_in_leaf": 0.001,
            "max_bin": 255,
            # categorical splits on stock_id: LightGBM 4's defaults (Parameters, "Learning
            # Control Parameters": cat_smooth, min_data_per_group, max_cat_threshold, cat_l2)
            "cat_smooth": 10.0,
            "min_data_per_group": 100,
            "max_cat_threshold": 32,
            "cat_l2": 10.0,
            # piece-wise linear trees: off, and the ridge penalty on a leaf's coefficients;
            # LightGBM 4's defaults (Parameters: linear_tree is under "IO Parameters", "Dataset
            # Parameters", linear_lambda under "Learning Control Parameters"; method: Shi, Li & Li
            # 2019, "Gradient Boosting With Piece-Wise Linear Regression Trees", IJCAI). Needs
            # loss "mse"
            "linear_tree": False,
            "linear_lambda": 0.0,
            # noise-robust splits, all under "Learning Control Parameters" and all at LightGBM 4's
            # defaults: extra_trees (off; Geurts, Ernst & Wehenkel 2006, "Extremely randomized
            # trees": LightGBM then checks one randomly drawn threshold per feature at a node),
            # path_smooth (0.0: no smoothing applied to tree nodes, which guards leaves with few
            # rows; above 0 LightGBM silently raises a min_data_in_leaf below 2 to 2),
            # feature_fraction_bynode (1.0: every feature is a candidate at each node; below 1 it
            # multiplies feature_fraction)
            "extra_trees": False,
            "path_smooth": 0.0,
            "feature_fraction_bynode": 1.0,
            # a feature -> sign (-1, 0 or +1) mapping: the booster's output is non-increasing /
            # unconstrained / non-decreasing in that feature. LightGBM's monotone_constraints
            # ("Learning Control Parameters"; default none), translated per fit to its per-column
            # list; {} passes nothing. monotone_constraints_method (basic, intermediate or
            # advanced; "Learning Control Parameters", default basic) applies only to a non-empty
            # mapping
            "monotone_constraints": {},
            "monotone_constraints_method": "basic",
            # boosting from an initial estimate F0 (Friedman 2001, "Greedy Function
            # Approximation: A Gradient Boosting Machine", Annals of Statistics): "none" (today's
            # model) starts from LightGBM's own constant; "linear" first fits linear's elastic net
            # on the same fit rows and labels and hands its prediction to LightGBM as the
            # Dataset's init_score (LightGBM's Python API, lightgbm.Dataset), so the trees fit
            # what it leaves. The net's penalty and columns are linear's defaults above:
            # alpha_ratio 0.01, l1_ratio 0.5 (scikit-learn ElasticNet's default) and every column
            # (stock_id is never used by the net)
            "init_model": "none",
            "init_alpha_ratio": 0.01,
            "init_l1_ratio": 0.5,
            "init_feature_set": "all",
        },
    },
}


def _build(cls, values: dict):
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} key(s): {unknown}")
    return cls(**values)


def resolve(method: str, overrides: dict[str, Any] | None = None) -> RunConfig:
    """The method's RunConfig: class defaults < ``METHOD_DEFAULTS[method]`` < ``overrides``.

    ``overrides`` uses dotted keys (``"trader.number_of_symbols_to_buy"``, ``"model.alpha"``,
    ``"K"``); a ``model.*`` key may be new (models declare their own parameters), every other
    key must already exist."""
    if method not in METHOD_DEFAULTS:
        raise ValueError(f"unknown method {method!r}; known: {sorted(METHOD_DEFAULTS)}")
    base = METHOD_DEFAULTS[method]
    cfg = RunConfig(
        method=method,
        K=int(base["K"]),
        model=dict(base.get("model", {})),
        selector=_build(SelectorConfig, base.get("selector", {})),
        trader=_build(TraderConfig, base.get("trader", {})),
    )
    return apply_overrides(cfg, overrides or {})


def apply_overrides(cfg: RunConfig, overrides: dict[str, Any]) -> RunConfig:
    for key, value in overrides.items():
        section, _, name = key.partition(".")
        if not name:
            if section not in ("K", "capital", "reinvest"):
                raise ValueError(f"unknown top-level key {key!r}")
            cfg = replace(cfg, **{section: value})
        elif section == "model":
            cfg = replace(cfg, model={**cfg.model, name: value})
        elif section in ("selector", "trader", "folds", "costs"):
            sub = getattr(cfg, section)
            if name not in {f.name for f in fields(sub)}:
                raise ValueError(f"unknown key {key!r}")
            cfg = replace(cfg, **{section: replace(sub, **{name: value})})
        else:
            raise ValueError(f"unknown section in {key!r}")
    validate(cfg)
    return cfg


def expand_grid(cfg: RunConfig, grid: dict[str, list] | None) -> list[RunConfig]:
    """Every combination of ``grid`` (dotted key -> list of values) applied to ``cfg``, in
    the grid's own order; no grid -> ``[cfg]``. A one-element list is a pin."""
    if not grid:
        return [cfg]
    keys = list(grid)
    for k in keys:
        if not isinstance(grid[k], list) or not grid[k]:
            raise ValueError(f"grid key {k!r} needs a non-empty list")
    return [
        apply_overrides(cfg, dict(zip(keys, combo, strict=True)))
        for combo in itertools.product(*(grid[k] for k in keys))
    ]


def validate(cfg: RunConfig) -> None:
    from ml4trading.periods import check_k

    check_k(cfg.K)
    if "hold_overnight" not in cfg.model:
        raise ValueError("model.hold_overnight is required")
    if cfg.K > SESSION_MINUTES and not cfg.model["hold_overnight"]:
        raise ValueError(f"K={cfg.K} spans several sessions: it needs model.hold_overnight")
    if cfg.trader.symbol_selection_strategy not in ("BOTH", "BUY_LONG", "SELL_SHORT"):
        raise ValueError(f"unknown strategy {cfg.trader.symbol_selection_strategy!r}")
    if cfg.folds.step_months != 1:
        raise ValueError("folds.step_months must be 1: every fold is one monthly refit")
