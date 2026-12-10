"""Prepare point-in-time observations and run the three Fractal portfolios."""

import gzip
import json
from dataclasses import dataclass, replace
from decimal import Decimal
from hashlib import sha256
from math import isclose

import numpy as np
import pandas as pd
from fractal.core.base import Action, ActionToTake, BaseStrategy, BaseStrategyParams, NamedEntity, Observation
from fractal.core.entities import (
    SimpleLendingEntity,
    SimpleLendingGlobalState,
    SimplePerpEntity,
    SimplePerpGlobalState,
    SimpleSpotExchange,
    SimpleSpotExchangeGlobalState,
)

from config import (
    CAPITAL, DATA, END, FUNDING_THRESHOLD, GAS_TIP_WEI, GAS_UNITS_IN, GAS_UNITS_OUT,
    INITIAL_LEVERAGE, MAINTENANCE_RATE, PERP_FEE, SIGNAL_TO_TRADE, SIGNAL_WINDOW,
    SLIPPAGE, SPOT_FEE, START,
)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    frames = []
    for name in ("prices.csv.gz", "funding.csv", "aave.csv", "gas.csv"):
        path = DATA / name
        content = path.read_bytes()
        if name.endswith(".gz"):
            content = gzip.decompress(content)
        if sha256(content).hexdigest() != manifest["sha256_uncompressed"][name]:
            raise ValueError(f"Snapshot checksum mismatch: {path}")
        frame = pd.read_csv(path, float_precision="round_trip")
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("timestamp"), format="ISO8601", utc=True))
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError(f"Expected unique, increasing UTC timestamps in {name}")
        if not np.isfinite(frame.select_dtypes(include="number")).all().all():
            raise ValueError(f"Missing or non-finite value in {name}")
        frames.append(frame)

    prices, funding, aave, gas = frames
    if not prices.index.equals(pd.date_range(START, END, freq="h")) or (prices <= 0).any().any():
        raise ValueError("Spot, perp and mark high must cover the same complete hourly UTC grid")
    if (funding.mark_price <= 0).any() or (funding.rate.abs() >= 1).any():
        raise ValueError("Funding requires positive marks and decimal (per-event) rates")
    # Validate the expected schedule, retaining the actual millisecond timestamps.
    warmup_start = pd.Timestamp(START - SIGNAL_TO_TRADE - SIGNAL_WINDOW)
    scheduled = pd.date_range(warmup_start.ceil("8h"), END, freq="8h")
    nearest_hour = funding.index.round("h")
    if not nearest_hour.equals(scheduled) or (abs(funding.index - nearest_hour) > pd.Timedelta(minutes=1)).any():
        raise ValueError("Missing, duplicate or off-schedule funding settlement; check the source")
    if not gas.index.equals(pd.DatetimeIndex([START, END])) or (gas.base_fee_wei < 0).any():
        raise ValueError("Gas block snapshots must cover both execution endpoints")
    return prices, funding, aave, gas


def daily_inputs(funding: pd.DataFrame, aave: pd.DataFrame) -> pd.DataFrame:
    """One signal per day. Only settled rates in (decision − 24h, decision]."""
    signals = []
    for execution in pd.date_range(START, END, freq="1D", inclusive="left"):
        decision = execution - SIGNAL_TO_TRADE
        window = funding.loc[(funding.index > decision - SIGNAL_WINDOW) & (funding.index <= decision), "rate"]
        if len(window) != 3:
            raise ValueError(f"Expected 3 settled funding rates at {decision}, got {len(window)}")
        sample = aave.loc[:execution].tail(1)
        if sample.empty or execution - sample.index[0] > SIGNAL_WINDOW:
            raise ValueError(f"No fresh Aave rate at {execution}")
        # The Aave adapter exposes its nominal liquidityRate as `apyBase`.
        apr = float(sample.apy_base_pct.iloc[0]) / 100
        if apr < 0:
            raise ValueError(f"Negative Aave supply APR at {sample.index[0]}")
        # Decimal summation preserves exact zero at the decision threshold.
        mean = float(sum(Decimal(str(rate)) for rate in window) / len(window))
        signals.append((execution, decision, mean, mean > FUNDING_THRESHOLD, sample.index[0], apr))
    columns = ["timestamp", "decision", "funding_mean", "positive", "rate_time", "supply_apr"]
    return pd.DataFrame(signals, columns=columns).set_index("timestamp")


def action(entity: str, name: str, **kwargs) -> ActionToTake:
    return ActionToTake(entity, Action(name, kwargs))


class SpotWithSlippage(SimpleSpotExchange):
    """Execute Fractal's spot order at the slipped price, then restore the reference."""

    def execute(self, order: Action) -> None:
        if order.action not in {"buy", "sell"}:
            super().execute(order)
            return
        market = self.global_state
        side = 1 if order.action == "buy" else -1
        self.update_state(replace(market, close=market.close * (1 + side * SLIPPAGE)))
        try:
            super().execute(order)
        finally:
            self.update_state(market)


class PerpWithSlippage(SimplePerpEntity):
    """Use a worse fill price without charging funding again during order execution."""

    def action_open_position(self, amount_in_product: float) -> None:
        market = self.global_state
        if market.funding_rate:
            raise ValueError("Orders must execute on a price observation, apart from settlement")
        side = 1 if amount_in_product > 0 else -1
        self.update_state(replace(market, mark_price=market.mark_price * (1 + side * SLIPPAGE)))
        try:
            super().action_open_position(amount_in_product)
        finally:
            self.update_state(market)


@dataclass
class BasisParams(BaseStrategyParams):
    targets: dict  # execution timestamp -> desired position (True = hold both legs)


class BasisTrader(BaseStrategy[BasisParams]):
    STRICT_OBSERVATIONS = False  # funding observations only update the perp

    def set_up(self) -> None:
        self.spot = SpotWithSlippage(trading_fee=SPOT_FEE)
        self.perp = PerpWithSlippage(trading_fee=PERP_FEE, max_leverage=1 / MAINTENANCE_RATE)
        self.register_entity(NamedEntity("spot", self.spot))
        self.register_entity(NamedEntity("perp", self.perp))
        self.spot.action_deposit(CAPITAL)

    def step(self, observation: Observation) -> None:
        self.time = observation.timestamp
        # A settlement exactly on an hourly boundary can precede its price step.
        self.is_price_step = "spot" in observation.states
        super().step(observation)
        if not isclose(self.perp.size, -self.spot.internal_state.amount, abs_tol=1e-10):
            raise RuntimeError(f"Spot/perp hedge mismatch at {self.time}, including possible liquidation")

    def predict(self) -> list[ActionToTake]:
        target = self._params.targets.get(self.time)
        if not self.is_price_step or target is None or target == (self.perp.size < 0):
            return []

        if not target:
            return [
                action("perp", "close_position"),
                action("spot", "sell", amount_in_product=self.spot.internal_state.amount),
                *self.transfer("perp", "spot", lambda _: self.perp.balance),
            ]

        # Budget the two legs and the entry fees from a single cash balance.
        spot_fill = self.spot.current_price * (1 + SLIPPAGE)
        perp_fill = self.perp.global_state.mark_price * (1 - SLIPPAGE)
        spot_cost_per_eth = spot_fill / (1 - SPOT_FEE)  # fee paid in ETH on buy
        margin_and_fee_per_eth = perp_fill * (1 / INITIAL_LEVERAGE + PERP_FEE)
        quantity = self.spot.internal_state.cash / (spot_cost_per_eth + margin_and_fee_per_eth)
        return [
            *self.transfer("spot", "perp", quantity * margin_and_fee_per_eth),
            action("spot", "buy", amount_in_notional=lambda _: self.spot.internal_state.cash),
            action("perp", "open_position", amount_in_product=lambda _: -self.spot.internal_state.amount),
        ]


def trade_tape(prices: pd.DataFrame, funding: pd.DataFrame) -> list[Observation]:
    # In a timestamp tie, funding precedes the opening-price observation.
    events = [Observation(t, {"perp": SimplePerpGlobalState(m, f)})
              for t, f, m in funding.loc[START:END].itertuples()]
    events.extend(Observation(t, {"spot": SimpleSpotExchangeGlobalState(close=s),
                                  "perp": SimplePerpGlobalState(mark_price=p)})
                  for t, s, p, _ in prices.itertuples())
    return sorted(events, key=lambda event: event.timestamp)


def trade_run(prices: pd.DataFrame, tape: list[Observation], targets: dict) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    result = BasisTrader(params=BasisParams(targets)).run(tape)
    hourly = []
    settlements = []
    for i, observation in enumerate(tape):
        state = result.internal_states[i]
        perp = state["perp"]
        t = observation.timestamp
        if "spot" in observation.states:
            hourly.append((t, sum(result.balances[i].values()), state["spot"].amount,
                           perp.collateral, perp.entry_price))
        else:
            before = result.internal_states[i - 1]["perp"]
            market = observation.states["perp"]
            actual = perp.collateral - before.collateral
            expected = -before.size * market.mark_price * market.funding_rate
            if not isclose(actual, expected, abs_tol=1e-8):
                raise RuntimeError(f"Incorrect or duplicated funding payment at {t}")
            settlements.append((t, -before.size, actual))

    settled = pd.DataFrame(settlements, columns=["timestamp", "eth", "funding"]).set_index("timestamp")
    path = pd.DataFrame(hourly, columns=["timestamp", "equity", "eth", "margin_cash", "entry_price"]).set_index("timestamp")
    records = result.execution_records
    fills = pd.DataFrame([vars(row) for row in records],
                         columns=["timestamp", "entity", "action", "traded_notional", "fee_paid"])
    fees = fills.groupby("timestamp").fee_paid.sum()
    path["fees"] = fees.reindex(path.index, fill_value=0)
    path["slippage"] = (path.eth - path.eth.shift(fill_value=0)).abs() * SLIPPAGE * (prices.spot_open + prices.perp_open)
    path["costs"] = path.fees + path.slippage
    path["spot_pnl"] = path.eth.shift(fill_value=0) * prices.spot_open.diff().fillna(0)
    path["perp_pnl"] = -path.eth.shift(fill_value=0) * prices.perp_open.diff().fillna(0)
    path["funding"] = settled.funding.groupby(settled.index.ceil("h")).sum().reindex(path.index, fill_value=0)
    path["before_costs"] = path.equity + path.costs
    path["net_pnl"] = path.spot_pnl + path.perp_pnl + path.funding - path.costs
    np.testing.assert_allclose(path.equity - CAPITAL, path.net_pnl.cumsum(), rtol=0, atol=1e-7)

    # Worst mark within the hour and the lower collateral before/after any
    # intrahour funding. A payment exactly at the hour is already in margin_cash.
    offsets = settled.index.floor("h")
    intrahour = settled.funding.loc[offsets != settled.index].clip(upper=0)
    adverse_funding = intrahour.groupby(intrahour.index.floor("h")).sum().reindex(path.index, fill_value=0)
    margin_equity = path.margin_cash + adverse_funding + path.eth * (path.entry_price - prices.mark_high)
    path["margin_ratio_min_bound"] = (margin_equity / (path.eth * prices.mark_high)).where(path.eth > 0)
    if (path.margin_ratio_min_bound <= MAINTENANCE_RATE).any():
        raise RuntimeError("The historical mark highs do not clear the maintenance-margin bound")
    return path, settled, records


@dataclass
class LendingParams(BaseStrategyParams):
    gas_in: float
    gas_out: float


class Lender(BaseStrategy[LendingParams]):
    def set_up(self) -> None:
        self.cash = SimpleSpotExchange(trading_fee=0.0)
        self.lending = SimpleLendingEntity()
        self.register_entity(NamedEntity("cash", self.cash))
        self.register_entity(NamedEntity("aave", self.lending))
        self.cash.action_deposit(CAPITAL)

    def step(self, observation: Observation) -> None:
        self.time = observation.timestamp
        super().step(observation)

    def predict(self) -> list[ActionToTake]:
        if self.time == START:
            entry_gas = self._params.gas_in
            return [action("cash", "withdraw", amount_in_notional=entry_gas),
                    *self.transfer("cash", "aave", CAPITAL - entry_gas)]
        if self.time == END:
            return [*self.transfer("aave", "cash", lambda _: self.lending.balance),
                    action("cash", "withdraw", amount_in_notional=self._params.gas_out)]
        return []


def lend_run(prices: pd.DataFrame, days: pd.DataFrame, gas: pd.DataFrame) -> pd.DataFrame:
    gas_in = GAS_UNITS_IN * (gas.base_fee_wei.iloc[0] + GAS_TIP_WEI) / 10**18 * prices.spot_open.iloc[0]
    gas_out = GAS_UNITS_OUT * (gas.base_fee_wei.iloc[-1] + GAS_TIP_WEI) / 10**18 * prices.spot_open.iloc[-1]
    apr = days.supply_apr.reindex(prices.index, method="ffill")
    # Split the daily 1 + APR/365 factor into 24 equal hourly factors.
    rates = np.expm1(np.log1p(apr.shift(fill_value=0) / 365) / 24)
    tape = [Observation(t, {"cash": SimpleSpotExchangeGlobalState(close=1.0),
                            "aave": SimpleLendingGlobalState(1.0, 1.0, rate, 0.0)})
            for t, rate in rates.items()]
    result = Lender(params=LendingParams(gas_in, gas_out)).run(tape)
    path = pd.DataFrame({"equity": [sum(row.values()) for row in result.balances]}, index=prices.index)
    path["costs"] = 0.0
    path.loc[START, "costs"] = gas_in
    path.loc[END, "costs"] = gas_out
    path["before_costs"] = path.equity + path.costs
    path["net_pnl"] = path.equity.diff().fillna(path.equity.iloc[0] - CAPITAL)
    np.testing.assert_allclose(path.equity.iloc[-1], (CAPITAL - gas_in) * (1 + rates).prod() - gas_out,
                               rtol=0, atol=1e-7)
    return path
