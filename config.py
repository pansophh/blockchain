"""Fixed protocol and sample boundaries, set before evaluating returns."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

SYMBOL = "ETHUSDT"
START = datetime(2025, 1, 1, 1, tzinfo=UTC)
END = datetime(2026, 1, 1, 1, tzinfo=UTC)
BAR = timedelta(hours=1)
SIGNAL_WINDOW = timedelta(hours=24)
SIGNAL_TO_TRADE = timedelta(minutes=30)
FUNDING_THRESHOLD = 0.0

CAPITAL = 10_000.0  # USDT
INITIAL_LEVERAGE = 0.4  # effective leverage: top up isolated margin at entry
MAINTENANCE_RATE = 0.01
SPOT_FEE = 0.001
PERP_FEE = 0.0005
SLIPPAGE = 0.0001  # per leg, on each entry and exit

GAS_UNITS_IN = 50_000 + 220_000  # approve + supply
GAS_UNITS_OUT = 160_000  # withdraw
GAS_TIP_WEI = 10**9
