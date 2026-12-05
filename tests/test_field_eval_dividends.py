"""The field pilot's dividend pull (scripts/field_eval/extend_data.py): which fetched dividends are
appended to the live dataset, their returns, and the corporate-actions query's window."""

import importlib.util
import io
import urllib.error
from pathlib import Path

import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "field_eval" / "extend_data.py"
_spec = importlib.util.spec_from_file_location("field_eval_extend_data", _PATH)
ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext)

AFTER = pd.Timestamp("2026-08-31")  # the dataset's last session
UNTIL = pd.Timestamp("2026-11-30")  # the pull's end


def _known() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["AAA", "BBB", "FFF"],
            "ex_date": pd.to_datetime(["2026-08-14", "2026-08-31", "2026-09-10"]).astype(
                "datetime64[ms]"
            ),
            "div_ret": [0.01, 0.02, 0.03],
        }
    )


def _fetched(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["symbol", "ex_date", "rate"])


def test_select_keeps_only_new_ex_dates_in_range():
    fetched = _fetched(
        [
            ("AAA", "2026-08-14", 0.5),  # the dataset has it (paid after its end): dropped
            ("CCC", "2026-08-20", 0.4),  # ex-date inside the dataset, not in it: dropped
            ("AAA", "2026-09-15", 0.5),  # kept
            ("BBB", "2026-11-30", 0.7),  # ex-date = the pull's end: kept
            ("BBB", "2026-12-02", 0.7),  # ex-date after the pull's end: dropped
            ("DDD", "2026-09-01", 0.2),  # the day after the dataset's last session: kept
            ("FFF", "2026-09-10", 0.3),  # the dataset holds it although it is in range: dropped
            ("EEE", None, 0.1),  # no ex-date: dropped
        ]
    )
    kept, counts = ext.select_dividends(fetched, _known(), AFTER, UNTIL)
    assert list(zip(kept["symbol"], kept["ex_date"].dt.strftime("%Y-%m-%d"), strict=True)) == [
        ("AAA", "2026-09-15"),
        ("BBB", "2026-11-30"),
        ("DDD", "2026-09-01"),
    ]
    assert counts == {
        "fetched": 8,
        "in_dataset": 2,
        "ex_on_or_before_dataset_end": 1,
        "ex_after_pull_end": 1,
        "no_ex_date": 1,
        "kept": 3,
        "latest_kept_ex_date": "2026-11-30",
    }
    assert sum(counts[k] for k in BUCKETS) + counts["kept"] == counts["fetched"]
    assert kept["rate"].tolist() == [0.5, 0.7, 0.2]


BUCKETS = ("in_dataset", "ex_on_or_before_dataset_end", "ex_after_pull_end", "no_ex_date")


def test_select_counts_an_invalid_ex_date_as_none_without_failing():
    fetched = _fetched(
        [
            ("AAA", "2026-09-15", 0.5),  # kept
            ("BBB", "2026-13-45", 0.5),  # not a date
            ("CCC", "n/a", 0.4),  # not a date
            ("DDD", "", 0.3),  # empty
            ("EEE", None, 0.2),  # none
        ]
    )
    kept, counts = ext.select_dividends(fetched, _known(), AFTER, UNTIL)
    assert kept["symbol"].tolist() == ["AAA"] and kept["rate"].tolist() == [0.5]
    assert counts["no_ex_date"] == 4 and counts["kept"] == 1
    assert sum(counts[k] for k in BUCKETS) + counts["kept"] == counts["fetched"] == 5


def test_select_accepts_timestamps_and_empty_input():
    fetched = _fetched([("AAA", pd.Timestamp("2026-10-01 00:00"), 0.5)])
    kept, counts = ext.select_dividends(fetched, _known(), AFTER, pd.Timestamp("2026-11-30 16:00"))
    assert counts["kept"] == 1 and kept["ex_date"].iloc[0] == pd.Timestamp("2026-10-01")
    kept, counts = ext.select_dividends(_fetched([]), _known(), AFTER, UNTIL)
    assert kept.empty and counts["fetched"] == 0 and counts["latest_kept_ex_date"] is None


def test_dividend_rows_divide_by_the_previous_close_and_sum_same_day():
    sessions = pd.to_datetime(["2026-09-01", "2026-09-02", "2026-09-03"])
    last_close = {
        "AAA": pd.Series([100.0, 50.0, 40.0], index=sessions),
        "BBB": pd.Series([10.0, 20.0, 30.0], index=sessions),
    }
    kept = pd.DataFrame(
        {
            "symbol": ["AAA", "AAA", "BBB", "BBB", "BBB", "ZZZ"],
            "ex_date": pd.to_datetime(
                ["2026-09-02", "2026-09-02", "2026-09-03", "2026-09-01", "2026-09-04", "2026-09-02"]
            ),
            "rate": [1.0, 0.5, 2.0, 1.0, 1.0, 1.0],
        }
    )
    rows, no_price = ext.dividend_rows(kept, last_close)
    # BBB 09-01: no session before it; BBB 09-04: after its last session; ZZZ: no bars
    assert no_price == 3
    assert rows["symbol"].tolist() == ["AAA", "BBB"]
    assert rows["div_ret"].tolist() == pytest.approx([1.5 / 100.0, 2.0 / 20.0])
    assert rows["ex_date"].tolist() == [pd.Timestamp("2026-09-02"), pd.Timestamp("2026-09-03")]


def _rows(*process_dates):
    return pd.DataFrame(
        {
            "symbol": ["AAA"] * len(process_dates),
            "ex_date": ["2026-11-20"] * len(process_dates),
            "rate": [0.5] * len(process_dates),
            "payable_date": list(process_dates),
            "process_date": list(process_dates),
        }
    )


def test_query_is_widened_past_the_pull_end(monkeypatch):
    calls = []

    def fake(symbols, start, end, headers):
        calls.append((start, end))
        return _rows("2026-11-25", "2026-12-15")

    monkeypatch.setattr(ext, "fetch_dividends", fake)
    fetched, q = ext.query_dividends(["AAA"], AFTER, UNTIL, {})
    assert calls == [("2026-08-17", "2027-12-01")]
    assert q["widened"] and q["start"] == "2026-08-17" and q["end"] == "2027-12-01"
    assert q["fetched_process_dates"] == "2026-11-25 .. 2026-12-15"
    assert q["fetched_processed_after_pull_end"] == 1
    assert len(fetched) == 2


def test_query_falls_back_to_the_pull_end_if_refused(monkeypatch, capsys):
    calls = []

    def fake(symbols, start, end, headers):
        calls.append(end)
        if end != "2026-11-30":
            raise urllib.error.HTTPError("u", 422, "bad end", {}, io.BytesIO())
        return _rows("2026-11-25")

    monkeypatch.setattr(ext, "fetch_dividends", fake)
    _, q = ext.query_dividends(["AAA"], AFTER, UNTIL, {})
    assert calls == ["2027-12-01", "2026-11-30"]
    assert not q["widened"] and q["end"] == "2026-11-30" and q["refused"] == "HTTP 422"
    assert "WARNING" in capsys.readouterr().out
    line = ext.dividend_log({"query": q, **_counts()})[0]
    assert "NOT widened: HTTP 422" in line


def test_query_reraises_server_errors(monkeypatch):
    def fake(symbols, start, end, headers):
        raise urllib.error.HTTPError("u", 500, "server", {}, io.BytesIO())

    monkeypatch.setattr(ext, "fetch_dividends", fake)
    with pytest.raises(urllib.error.HTTPError):
        ext.query_dividends(["AAA"], AFTER, UNTIL, {})


def _counts() -> dict:
    return {
        "fetched": 0,
        "in_dataset": 0,
        "ex_on_or_before_dataset_end": 0,
        "ex_after_pull_end": 0,
        "no_ex_date": 0,
        "kept": 0,
        "latest_kept_ex_date": None,
        "no_previous_close": 0,
        "summed_into_one_row": 0,
        "appended": 0,
        "latest_appended_ex_date": None,
    }


def _query() -> dict:
    return {
        "start": "2026-08-17",
        "end": "2027-12-01",
        "widened": True,
        "dataset_last_session": "2026-08-31",
        "pull_end": "2026-11-30",
        "fetched_process_dates": None,
        "fetched_processed_after_pull_end": 0,
        "bad_rate": 0,
    }


def test_log_lines_name_every_count():
    lines = ext.dividend_log({"query": _query(), **_counts()})
    assert len(lines) == 2 and lines[0].startswith("dividends: query process_date 2026-08-17")
    assert "already in the dataset" in lines[1] and "latest ex-date None" in lines[1]
    assert "fetched 0 and skipped 0 without a numeric rate" in lines[0]
    assert "0 without a valid ex-date; kept 0" in lines[1]


def test_fetch_reads_every_page_and_keeps_the_dates(monkeypatch):
    pages = {
        None: {
            "corporate_actions": {
                "cash_dividends": [
                    {
                        "symbol": "AAA",
                        "ex_date": "2026-11-20",
                        "rate": 0.5,
                        "process_date": "2026-12-10",
                    },
                    {
                        "symbol": "AAA",
                        "ex_date": "2026-11-20",
                        "rate": 0.5,
                        "process_date": "2026-12-10",
                    },
                    {"symbol": "BBB", "rate": 0.1, "process_date": "2026-09-01"},
                ]
            },
            "next_page_token": "p2",
        },
        "p2": {
            "corporate_actions": {
                "cash_dividends": [
                    {
                        "symbol": "CCC",
                        "ex_date": "2026-11-25",
                        "rate": 0.2,
                        "payable_date": "2026-12-15",
                        "process_date": "2026-12-15",
                    }
                ]
            }
        },
    }
    urls = []

    def fake(url, headers):
        urls.append(url)
        token = url.split("page_token=")[1] if "page_token=" in url else None
        return pages[token]

    monkeypatch.setattr(ext, "get_json", fake)
    got = ext.fetch_dividends(["AAA", "BBB", "CCC"], "2026-08-17", "2027-12-01", {})
    assert "start=2026-08-17" in urls[0] and "end=2027-12-01" in urls[0] and len(urls) == 2
    assert got["symbol"].tolist() == ["AAA", "BBB", "CCC"]  # the repeated AAA row once
    assert got["ex_date"].isna().tolist() == [False, True, False]
    assert got["process_date"].tolist() == ["2026-12-10", "2026-09-01", "2026-12-15"]
    _, counts = ext.select_dividends(got, _known(), AFTER, UNTIL)
    assert counts["no_ex_date"] == 1 and counts["kept"] == 2


def test_a_record_without_a_numeric_rate_is_skipped_and_counted(monkeypatch):
    def record(sym, rate=..., ex="2026-11-20"):
        d = {"symbol": sym, "ex_date": ex, "process_date": "2026-12-10"}
        return d if rate is ... else d | {"rate": rate}

    page = {
        "corporate_actions": {
            "cash_dividends": [
                record("AAA", 0.5),
                record("BBB"),  # no rate
                record("CCC", None),
                record("DDD", "n/a"),
                record("EEE", "NaN"),
                record("FFF", "0.25"),  # a number as text is a number
                record("GGG", 0.3, ex="2026-11-31"),  # not a date: select_dividends' no_ex_date
            ]
        }
    }
    monkeypatch.setattr(ext, "get_json", lambda url, headers: page)
    got = ext.fetch_dividends(list("ABCDEFG"), "2026-08-17", "2027-12-01", {})
    assert got["rate"].isna().tolist() == [False, True, True, True, True, False, False]
    fetched, q = ext.query_dividends(list("ABCDEFG"), AFTER, UNTIL, {})
    assert q["bad_rate"] == 4 and fetched["symbol"].tolist() == ["AAA", "FFF", "GGG"]
    assert fetched["rate"].tolist() == [0.5, 0.25, 0.3]
    kept, counts = ext.select_dividends(fetched, _known(), AFTER, UNTIL)
    assert kept["symbol"].tolist() == ["AAA", "FFF"]
    assert counts["fetched"] == 3 and counts["no_ex_date"] == 1 and counts["kept"] == 2
    lines = ext.dividend_log({"query": q, **_counts(), **counts})
    assert "fetched 3 and skipped 4 without a numeric rate" in lines[0]
    assert "1 without a valid ex-date; kept 2" in lines[1]
