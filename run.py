"""Run the backtest and regenerate the figures, audit CSVs and LaTeX numbers."""

from math import sqrt

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import daily_inputs, lend_run, load_inputs, trade_run, trade_tape
from config import CAPITAL, END, MAINTENANCE_RATE, PERP_FEE, RESULTS, START

LABELS = {"static": "Статическая", "filtered": "Фильтр", "aave": "Aave V3"}
COLORS = {"static": "#284d86", "filtered": "#ae4f25", "aave": "#1b7569"}


def daily_results(path: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    # Each day starts before its orders at 01:00 and ends before the next day's
    # orders. The last day includes the terminal close or withdrawal.
    equity = [*path.before_costs.loc[days], path.equity.iloc[-1]]
    spent_before_trade = path.costs.cumsum() - path.costs
    cost = np.diff([*spent_before_trade.loc[days], path.costs.sum()])
    result = pd.DataFrame({"capital_open": equity[:-1], "capital_close": equity[1:],
                           "pnl": np.diff(equity), "costs": cost}, index=days)
    result["return"] = result.pnl / result.capital_open
    if "funding" in path:
        result["funding"] = np.diff(path.funding.cumsum().loc[[*days, END]])
    return result


def metrics(path: pd.DataFrame, daily: pd.DataFrame, turnover: float) -> dict:
    pnl = path.equity.iloc[-1] - CAPITAL
    duration_days = (END - START).total_seconds() / 86_400
    wealth = path[["before_costs", "equity"]].to_numpy().ravel()
    drawdown = (1 - wealth / np.maximum.accumulate(wealth)).max()
    returns = daily["return"]
    sigma = returns.std(ddof=1)
    sharpe = sqrt(365) * returns.mean() / sigma if sigma > 0 else float("nan")
    return {"net_pnl": pnl, "cagr": (1 + pnl / CAPITAL)**(365 / duration_days) - 1,
            "max_drawdown": drawdown, "sharpe_rf_0": sharpe,
            "turnover_usdt": turnover, "cost_usdt": path.costs.sum()}


def polish_axis(ax) -> None:
    ax.set_xlim(START, END)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%y"))
    ax.grid(axis="y", color="#dce3e9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)


def figures(paths: dict[str, pd.DataFrame]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    metadata = {"CreationDate": None, "ModDate": None}
    fig, ax = plt.subplots(figsize=(7.1, 2.85), layout="constrained")
    ax.axhline(CAPITAL, color="#7b8895", linewidth=0.7, linestyle=":")
    for name, path in paths.items():
        # Show V0 and both sides of any order without shifting its timestamp.
        ax.plot(path.index.repeat(2), path[["before_costs", "equity"]].to_numpy().ravel(),
                color=COLORS[name], label=LABELS[name], linewidth=1.35)
    polish_axis(ax)
    ax.set_ylabel("Капитал, USDT")
    ax.legend(loc="upper left", ncols=3, frameon=False)
    fig.savefig(RESULTS / "equity.pdf", metadata=metadata)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65), sharex=True, sharey="row", layout="constrained")
    for column, name in enumerate(("static", "filtered")):
        path = paths[name]
        full, zoom = axes[:, column]
        full.set_title(LABELS[name], loc="left", color=COLORS[name], fontweight="bold")
        for ax in (full, zoom):
            polish_axis(ax)
            ax.axhline(0, color="#82909d", linewidth=0.7)
        full.plot(path.index, path.spot_pnl.cumsum(), color="#2785a4", label="Спот", linewidth=1.0)
        full.plot(path.index, path.perp_pnl.cumsum(), color="#725299", label="Perpetual", linewidth=1.0)
        full.plot(path.index, path.net_pnl.cumsum(), color="#212a35", label="Чистый PnL", linewidth=1.05)
        zoom.plot(path.index, path.funding.cumsum(), color="#1b7569", label="Фандинг", linewidth=1.2)
        zoom.plot(path.index, -path.costs.cumsum(), color="#b04441", label="−Издержки", linewidth=1.05)
        zoom.plot(path.index, (path.spot_pnl + path.perp_pnl).cumsum(), color="#725299",
                  label="Спот + perp", linewidth=0.9)
        zoom.plot(path.index, path.net_pnl.cumsum(), color="#212a35", label="Чистый PnL", linewidth=1.2)
    axes[0, 0].set_ylabel("PnL, USDT")
    axes[1, 0].set_ylabel("PnL, USDT (увеличено)")
    axes[0, 0].legend(loc="upper left", ncols=2, frameon=False, fontsize=8)
    axes[1, 0].legend(loc="upper left", ncols=2, frameon=False, fontsize=8)
    fig.savefig(RESULTS / "components.pdf", metadata=metadata)
    plt.close(fig)


def number(value: float, digits: int = 2) -> str:
    rounded = f"{value:,.{digits}f}"
    return rounded.replace(",", r"\,").replace(".", ",").replace("-", r"\ensuremath{-}")


def latex_summary(table: pd.DataFrame, components: pd.DataFrame, regimes: pd.DataFrame,
                  events: pd.DataFrame, paths: dict[str, pd.DataFrame], days: pd.DataFrame) -> None:
    output = []

    def command(name: str, value: float, digits: int = 2) -> None:
        output.append(f"\\newcommand{{\\{name}}}{{{number(value, digits)}}}")

    keys = {"static": "Static", "filtered": "Filter", "aave": "Aave"}
    for name, row in table.iterrows():
        prefix = keys[name]
        command(prefix + "PnL", row.net_pnl)
        command(prefix + "Return", 100 * row.cagr)
        command(prefix + "Drawdown", 100 * row.max_drawdown, 3)
        command(prefix + "Sharpe", row.sharpe_rf_0)
        command(prefix + "Turnover", row.turnover_usdt)
        command(prefix + "Cost", row.cost_usdt)

    for name, row in components.iterrows():
        prefix = keys[name]
        for suffix, value in (("Spot", row.spot_pnl), ("Perp", row.perp_pnl),
                              ("Basis", row.spot_pnl + row.perp_pnl), ("Funding", row.funding)):
            command(prefix + suffix, value)
        quantity = paths[name].eth
        command(prefix + "Entries", (quantity.diff().fillna(quantity.iloc[0]) > 0).sum(), 0)
        command(prefix + "Margin", 100 * (paths[name].margin_ratio_min_bound.min() - MAINTENANCE_RATE), 1)

    diff = components.loc["filtered"] - components.loc["static"]
    command("ExtraCosts", diff.costs)
    command("ExtraFees", diff.fees)
    command("ExtraSlip", diff.slippage)
    command("DeltaFunding", diff.funding)
    command("DeltaBasis", diff.spot_pnl + diff.perp_pnl)
    command("DeltaPnL", diff.net_pnl)
    command("AaveIn", paths["aave"].costs.iloc[0])
    command("AaveOut", paths["aave"].costs.iloc[-1])
    active = events.filtered_eth > 0
    command("AvoidedNegative", -events.static_funding[~active].clip(upper=0).sum())
    command("MissedPositive", events.static_funding[~active].clip(lower=0).sum())
    command("ResizedFunding", (events.filtered_funding - events.static_funding)[active].sum())
    command("FirstMean", 100 * days.funding_mean.iloc[0], 5)
    opening = paths["static"].iloc[0]
    opening_fee = opening.eth * opening.entry_price * PERP_FEE
    command("StaticQty", opening.eth, 4)
    command("InitialMargin", opening.margin_cash)
    command("InitialSpotSpend", CAPITAL - opening.margin_cash - opening_fee)
    command("InitialPerpFee", opening_fee)
    command("FirstFunding", events.static_funding.iloc[0], 4)

    for positive, prefix in ((True, "Positive"), (False, "Nonpositive")):
        regime = regimes.loc[positive]
        command(prefix + "Days", regime.loc["static", "days"], 0)
        for name in keys:
            command(prefix + keys[name] + "PnL", regime.loc[name, "pnl"])
    command("NonpositiveStaticFunding", regimes.loc[(False, "static"), "funding"])
    (RESULTS / "numbers.tex").write_text("\n".join(output) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    prices, funding, aave, gas = load_inputs()
    days = daily_inputs(funding, aave)
    tape = trade_tape(prices, funding)
    paths = {}
    trading = {}
    executions = []
    for name in ("static", "filtered"):
        targets = {START: True} if name == "static" else days.positive.to_dict()
        targets[END] = False
        paths[name], trading[name], fills = trade_run(prices, tape, targets)
        executions.extend({"strategy": name, **vars(fill)} for fill in fills)
    paths["aave"] = lend_run(prices, days, gas)

    np.testing.assert_array_equal(paths["filtered"].eth.loc[days.index] > 0, days.positive)
    np.testing.assert_array_equal(paths["static"].eth.iloc[:-1], paths["static"].eth.iloc[0])
    np.testing.assert_array_equal([paths[name].eth.iloc[-1] for name in trading], 0)

    daily = {name: daily_results(path, days.index) for name, path in paths.items()}
    fills = pd.DataFrame(executions)
    turnover = fills.groupby("strategy").traded_notional.sum()
    table = pd.DataFrame.from_dict({name: metrics(path, daily[name], turnover.get(name, 0.0))
                                    for name, path in paths.items()}, orient="index").rename_axis("strategy")
    daily_table = pd.concat(daily, names=["strategy", "timestamp"])
    daily_table["positive"] = days.positive.reindex(daily_table.index.get_level_values("timestamp")).to_numpy()
    regimes = daily_table.groupby(["positive", "strategy"]).agg(
        days=("pnl", "size"), pnl=("pnl", "sum"), funding=("funding", lambda column: column.sum(min_count=1)),
        costs=("costs", "sum"),
    )
    components = pd.DataFrame({name: paths[name][["spot_pnl", "perp_pnl", "funding", "fees", "slippage", "costs", "net_pnl"]].sum()
                               for name in trading}).T.rename_axis("strategy")
    events = funding.join(trading["static"].add_prefix("static_")).join(trading["filtered"].add_prefix("filtered_")).loc[START:END]
    np.testing.assert_allclose(daily_table.groupby("strategy").pnl.sum().loc[table.index], table.net_pnl, atol=1e-7)
    np.testing.assert_allclose(daily_table.groupby("strategy").costs.sum().loc[table.index], table.cost_usdt, atol=1e-7)

    RESULTS.mkdir(exist_ok=True)
    outputs = {"metrics": table, "components": components, "regimes": regimes, "daily": daily_table,
               "signals": days, "settlements": events, "trades": fills.set_index(["strategy", "timestamp"])}
    for name, frame in outputs.items():
        frame.to_csv(RESULTS / f"{name}.csv", encoding="utf-8", float_format="%.15g", lineterminator="\n")
    pd.concat(paths, names=["strategy", "timestamp"]).to_csv(
        RESULTS / "hourly.csv.gz", compression={"method": "gzip", "mtime": 0},
        float_format="%.15g", lineterminator="\n",
    )
    figures(paths)
    latex_summary(table, components, regimes, events, paths, days)
    print(table.round(4).to_string())
    print("\nPnL decomposition (USDT):\n" + components.round(4).to_string())
    print("\nDaily regimes (USDT):\n" + regimes.round(4).to_string())


if __name__ == "__main__":
    main()
