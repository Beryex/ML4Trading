"""scripts/final/r7_results.py's pure helpers on synthetic frames: the position runs a row belongs
to, the trailing dollar volume, the within-day liquidity thirds, the top names and a subset split
that reconciles to the account."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "final"))
import r7_results as r7  # noqa: E402

D = pd.to_datetime(["2021-03-01", "2021-03-02", "2021-03-03", "2021-03-04", "2021-03-05"])


def positions(rows) -> pd.DataFrame:
    """(period index, symbol, prev_shares, shares, gross, spread, commission, borrow) rows."""
    out = pd.DataFrame(
        rows,
        columns=[
            "i",
            "symbol",
            "prev_shares",
            "shares",
            "gross",
            "entry_spread",
            "entry_commission",
            "borrow",
        ],
    )
    out.insert(0, "period", D[out.pop("i")])
    for c in ("exit_spread", "exit_commission", "close_spread", "close_commission"):
        out[c] = 0.0
    return out


def test_entry_periods_follow_each_position_from_its_opening_row():
    pos = positions(
        [
            (0, "AAA", 0, 10, 1.0, 0.1, 0.35, 0.0),  # opens long
            (0, "BBB", 0, -5, 2.0, 0.1, 0.35, 0.01),  # opens short
            (1, "AAA", 10, 12, 1.0, 0.1, 0.35, 0.0),  # resized: same position
            (1, "BBB", -5, 4, -1.0, 0.1, 0.35, 0.0),  # flips: a new (long) position
            (2, "AAA", 12, 0, 0.0, 0.1, 0.35, 0.0),  # closes: still the day-0 position
            (2, "BBB", 4, 4, 0.5, 0.0, 0.0, 0.0),
            (3, "AAA", 0, -3, 0.2, 0.1, 0.35, 0.01),  # reopens short
            (4, "BBB", 4, 0, 0.0, 0.1, 0.35, 0.0),
        ]
    )
    got = r7.entry_periods(pos.sample(frac=1, random_state=0)).reindex(pos.index)
    want = D[[0, 0, 0, 1, 0, 1, 3, 1]]
    assert list(got) == list(want)


def test_session_and_trailing_dollar_volume():
    ts = pd.DatetimeIndex(
        [
            "2021-03-01 09:30",
            "2021-03-01 15:30",
            "2021-03-02 09:30",
            "2021-03-03 09:30",
            "2021-03-04 09:30",
        ]
    ).tz_localize("America/New_York")
    bars = pd.DataFrame({"ts": ts, "symbol": "AAA", "close": [10.0, 20.0, 10.0, 10.0, 10.0]})
    bars["volume"] = [1.0, 2.0, 3.0, 5.0, 7.0]
    daily = r7.session_dollar_volume(bars)
    assert daily["dollar_volume"].tolist() == [50.0, 30.0, 50.0, 70.0]  # 10 + 40 on day one
    other = daily.assign(symbol="BBB", dollar_volume=daily["dollar_volume"] * 2)
    dv = r7.trailing_dollar_volume(pd.concat([other, daily]), sessions=2)
    aaa = dv[dv["symbol"] == "AAA"]["dv"].tolist()
    assert np.isnan(aaa[0]) and np.isnan(aaa[1])  # known only after two sessions of data
    assert aaa[2:] == [40.0, 40.0]  # the two sessions before, never the session itself
    assert dv[dv["symbol"] == "BBB"]["dv"].tolist()[2:] == [80.0, 80.0]


def test_within_day_thirds_rank_each_period_on_its_own():
    names = [f"S{i}" for i in range(9)]
    uni = pd.DataFrame(
        {
            "period": [D[0]] * 9 + [D[1]] * 4,
            "symbol": names + ["A", "B", "C", "D"],
            "dv": [9, 8, 7, 6, 5, 4, 3, 2, 1] + [1.0, 1.0, np.nan, 3.0],
        }
    )
    got = r7.within_day_thirds(uni.sample(frac=1, random_state=1)).set_index(["period", "symbol"])
    day0 = got.loc[D[0]].loc[names]
    assert day0["third"].tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    day1 = got.loc[D[1]]
    # D first; A before B on the tie; C has no dollar volume, so three names are ranked
    assert day1["rank"].tolist()[:2] == [2.0, 3.0] and day1.loc["D", "rank"] == 1.0
    assert day1["third"].to_dict() == {"A": 2, "B": 3, "C": 0, "D": 1}


def test_hundred_names_split_at_33_and_66():
    uni = pd.DataFrame({"period": D[0], "symbol": [f"S{i:03d}" for i in range(100)]})
    uni["dv"] = np.arange(100, 0, -1, dtype=float)
    thirds = r7.within_day_thirds(uni)["third"].to_numpy()
    assert (thirds[:33] == 1).all() and (thirds[33:66] == 2).all() and (thirds[66:] == 3).all()


def test_top_names_ties_go_to_the_earlier_name():
    net = pd.Series({"ZZ": 5.0, "AA": 5.0, "MM": 9.0, "BB": -1.0})
    assert list(r7.top_names(net, 3).index) == ["MM", "AA", "ZZ"]


def test_row_costs_with_and_without_impact():
    pos = positions([(0, "AAA", 0, 10, 5.0, 0.5, 0.35, 0.25)])
    c = r7.row_costs(pos)
    assert c.loc[0, "net"] == pytest.approx(5.0 - 0.5 - 0.35 - 0.25) and c.loc[0, "impact"] == 0
    c = r7.row_costs(pos.assign(impact=1.0))
    assert c.loc[0, "net"] == pytest.approx(5.0 - 0.5 - 0.35 - 0.25 - 1.0)


def test_subsets_reconcile_and_split_the_sleeve_off():
    pos = positions(
        [
            (0, "AAA", 0, 10, 10.0, 0.1, 0.35, 0.0),
            (0, "BBB", 0, -5, 4.0, 0.1, 0.35, 0.02),
            (0, "CCC", 0, 0, 0.0, 0.0, 0.0, 0.0),  # sized to zero shares: flat
            (1, "AAA", 10, 0, 0.0, 0.1, 0.35, 0.0),
            (1, "BBB", -5, 0, 0.0, 0.1, 0.35, 0.0),
            (1, "VOO", 0, 3, 6.0, 0.0, 0.35, 0.0),
            (2, "VOO", 3, 0, 0.0, 0.05, 0.35, 0.0),
        ]
    )
    preds = pd.DataFrame(
        {"period": D[0], "symbol": ["AAA", "BBB", "CCC"], "prediction": [0.01, -0.01, 0.0]}
    )
    dv = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "session": D[0], "dv": [3.0, 1.0, 2.0]})
    net = float(r7.row_costs(pos)["net"].sum())
    rows, bad = r7.subsets("m", pos, preds, dv, net)
    assert bad == []
    out = pd.DataFrame(rows).set_index(["subset", "part"])
    assert out.loc[("account", "net P&L"), "net"] == net
    sleeve = 6.0 - 0.35 - 0.05 - 0.35
    for subset in ("side", "liquidity third at entry", "top 5 names"):
        assert out.loc[(subset, r7.SLEEVE), "net"] == pytest.approx(sleeve)
        assert abs(out.loc[(subset, "residual"), "net"]) < 1e-12
    assert out.loc[("side", "long"), "gross"] == 10.0
    assert out.loc[("side", "short"), "net"] == pytest.approx(4.0 - 0.2 - 0.7 - 0.02)
    assert out.loc[("side", "flat"), "net"] == 0.0
    liq = "liquidity third at entry"
    assert out.loc[(liq, "most liquid third"), "gross"] == 10.0  # AAA, rank 1 of 3
    assert out.loc[(liq, "least liquid third"), "gross"] == 4.0  # BBB, rank 3 of 3
    model = net - sleeve
    top = out.loc[("top 5 names", "top 5")]
    assert top["share_of_model_net"] == pytest.approx(1.0)
    assert top["share_of_account_net"] == pytest.approx(model / net)
    assert top["note"].split("; ")[0].startswith("AAA ")
