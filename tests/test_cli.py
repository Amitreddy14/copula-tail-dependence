import base64
import json

import numpy as np
import pytest

from tailcopula import cli
from tailcopula.data import DataError
from tailcopula.report import CURVE, summarize, write_site


@pytest.fixture
def offline(monkeypatch, returns):
    monkeypatch.setattr(cli, "load_returns", lambda symbols, data, refresh: returns[list(symbols)])
    return returns


def test_fit(offline, capsys):
    assert cli.main(["fit"]) == 0
    out = capsys.readouterr().out
    assert "JPM and BAC, returns as traded, 640 days" in out
    assert "volatility removed" in out
    assert out.count("both in their worst") == 4


def test_backtest(offline, capsys):
    assert cli.main(["backtest", "JPM", "XOM", "--window", "250"]) == 0
    out = capsys.readouterr().out
    assert "JPM and XOM" in out
    assert out.count("when one crashed") == 4


def test_build(offline, tmp_path):
    command = ["build", "JPM", "BAC", "XOM", "--window", "250", "--out", str(tmp_path)]
    assert cli.main(command) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "__DATA__" not in page
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert results["test_days"] == 390
    for version in results["versions"].values():
        assert list(version["pairs"]) == ["JPM-BAC", "JPM-XOM", "BAC-XOM"]
        assert version["pooled"]["pairs"] == 3
        ranks = np.frombuffer(base64.b64decode(version["ranks"]["JPM"]), "<u2")
        assert sorted(ranks) == list(range(1, 641))
        for study in version["pairs"].values():
            assert len(study["fits"]) == len(results["refits"])
            assert len(study["curve"]["t"]) == len(CURVE)
            years = study["test"]["by_year"]["0.05"]
            assert len(years) == len(results["test_years"])
            assert sum(y[0] for y in years) == study["test"]["counts"]["0.05"]["both"]


def test_too_many_days_for_the_encoding(returns):
    with pytest.raises(ValueError, match="too many days"):
        summarize(returns.iloc[np.zeros(2**16, dtype=int)], window=250)


def test_data_cannot_close_the_script_element(tmp_path):
    write_site({"name": "</script>"}, tmp_path)
    assert "\\u003c/script>" in (tmp_path / "index.html").read_text(encoding="utf-8")


def test_errors_are_short(monkeypatch, capsys, offline):
    assert cli.main(["backtest", "--window", "9999"]) == 1
    assert "need more than 9999 days" in capsys.readouterr().err

    def fail(symbols, data, refresh):
        raise DataError("no network")

    monkeypatch.setattr(cli, "load_returns", fail)
    assert cli.main(["fit"]) == 1
    assert capsys.readouterr().err == "error: no network\n"
