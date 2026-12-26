"""Command line: ``tailcopula fit``, ``tailcopula backtest`` and ``tailcopula build``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from tailcopula.backtest import WINDOW, co_crash_test, crash_counts, mean_test, walk_forward
from tailcopula.data import HEADLINE, UNIVERSE, DataError, load_returns
from tailcopula.margins import margins
from tailcopula.report import LEVELS, full_sample, summarize, write_site

LABELS = {"raw": "returns as traded", "filtered": "volatility removed"}


def _fit(args: argparse.Namespace) -> None:
    pair = [args.first, args.second]
    for version, values in margins(load_returns(pair, args.data, refresh=args.refresh)).items():
        s = full_sample(values)
        print(f"{' and '.join(pair)}, {LABELS[version]}, {s['days']} days")
        print(f"  Gaussian  correlation {s['rho_gaussian']:.2f}, tail dependence 0")
        print(
            f"  t         correlation {s['rho_t']:.2f}, {s['nu']:.1f} degrees of freedom, "
            f"tail dependence {s['tail_dependence']:.2f}"
        )
        for q in LEVELS:
            c = s["counts"][str(q)]
            print(
                f"  both in their worst {q:.0%}: {c['both']} days, "
                f"Gaussian expects {c['gaussian']:.1f}, t expects {c['t']:.1f}"
            )


def _backtest(args: argparse.Namespace) -> None:
    pair = [args.first, args.second]
    for version, values in margins(load_returns(pair, args.data, refresh=args.refresh)).items():
        days = walk_forward(values, LEVELS, window=args.window).days
        print(
            f"{' and '.join(pair)}, {LABELS[version]}, unseen days "
            f"{days.index[0]:%Y-%m-%d} to {days.index[-1]:%Y-%m-%d}"
        )
        for q in LEVELS:
            c, r = crash_counts(days, q), co_crash_test([days], q)
            print(
                f"  worst {q:.0%}: {c['both']} joint crashes, Gaussian expected "
                f"{c['gaussian']:.1f}, t expected {c['t']:.1f}"
            )
            print(
                f"    when one crashed, the other did {r['observed']['rate']:.0%} of the time; "
                f"Gaussian {r['gaussian']['rate']:.0%} (p = {r['gaussian']['p_value']:.3f}), "
                f"t {r['t']['rate']:.0%} (p = {r['t']['p_value']:.3f})"
            )
        gain, p = mean_test((days["score_t"] - days["score_gaussian"]).to_numpy())
        print(f"  log score gain of t over Gaussian: {gain:+.4f} a day (p = {p:.3g})")


def _build(args: argparse.Namespace) -> None:
    returns = load_returns(args.symbols, args.data, refresh=args.refresh)
    write_site(summarize(returns, window=args.window), args.out)
    print(f"wrote {args.out / 'index.html'}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tailcopula", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run, text in (
        ("fit", _fit, "fit both copulas to one pair and compare joint crashes"),
        ("backtest", _backtest, "test both copulas on days they have not seen"),
        ("build", _build, "write the dashboard and results.json"),
    ):
        command = commands.add_parser(name, help=text)
        command.set_defaults(run=run)
        if name == "build":
            command.add_argument("symbols", nargs="*", default=list(UNIVERSE), metavar="SYMBOL")
            command.add_argument("--out", type=Path, default=Path("site"))
        else:
            command.add_argument("first", nargs="?", default=HEADLINE[0], metavar="FIRST")
            command.add_argument("second", nargs="?", default=HEADLINE[1], metavar="SECOND")
        if name != "fit":
            command.add_argument("--window", type=int, default=WINDOW, help="days to fit on")
        command.add_argument("--data", type=Path, default=Path("data"), help="price cache folder")
        command.add_argument("--refresh", action="store_true", help="download prices again")
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (DataError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
