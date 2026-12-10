"""Download a compact, reproducible snapshot of the public input series."""

import csv
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO, StringIO
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile

from config import BAR, DATA, END, SIGNAL_TO_TRADE, SIGNAL_WINDOW, START, SYMBOL

ARCHIVE = "https://data.binance.vision/data"
FUTURES = "https://fapi.binance.com/fapi/v1"
FUNDING_URL = f"{FUTURES}/fundingRate"
POOL = "f981a304-bb6c-45b8-b0c5-fd2f515ad23a"  # Aave V3 / Ethereum / underlying USDT
AAVE_URL = f"https://yields.llama.fi/chart/{POOL}"
BLOCK_URL = "https://coins.llama.fi/block/ethereum"
RPC_URL = "https://ethereum-rpc.publicnode.com"
PRICE_SERIES = {
    "spot_open": ("spot/monthly/klines", 1, 10**6),
    "perp_open": ("futures/um/monthly/klines", 1, 10**3),
    "mark_high": ("futures/um/monthly/markPriceKlines", 2, 10**3),
}


def get(url: str, payload: dict | None = None) -> bytes:
    headers = {"User-Agent": "eth-basis-course-project/1.0"}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        try:
            with urlopen(Request(url, data=body, headers=headers), timeout=30) as reply:
                return reply.read()
        except (URLError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError(f"Could not download {url}") from error
            time.sleep(2**attempt)
    raise AssertionError("Unreachable retry state")


def price_month(job: tuple[str, str]) -> tuple[str, dict[datetime, str]]:
    series, month = job
    folder, field, units = PRICE_SERIES[series]
    url = f"{ARCHIVE}/{folder}/{SYMBOL}/1h/{SYMBOL}-1h-{month}.zip"
    with ZipFile(BytesIO(get(url))) as archive:
        files = archive.namelist()
        if len(files) != 1 or not files[0].endswith(".csv"):
            raise ValueError(f"Unexpected ZIP contents at {url}")
        csv_text = archive.read(files[0]).decode("utf-8-sig")
    result = {}
    for row in csv.reader(StringIO(csv_text)):
        if row[0] == "open_time":
            continue
        seconds, remainder = divmod(int(row[0]), units)
        if remainder or seconds % 3600:
            raise ValueError(f"Unexpected kline timestamp in {url}: {row[0]}")
        stamp = datetime.fromtimestamp(seconds, UTC)
        if START <= stamp <= END:
            if stamp in result:
                raise ValueError(f"Duplicate kline in {url}: {stamp}")
            result[stamp] = row[field]
    return series, result


def prices() -> list[tuple]:
    months = [f"{START.year}-{month:02}" for month in range(1, 13)]
    months.append(END.strftime("%Y-%m"))
    data = {series: {} for series in PRICE_SERIES}
    jobs = [(series, month) for series in PRICE_SERIES for month in months]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for series, rows in pool.map(price_month, jobs):
            if data[series].keys() & rows.keys():
                raise ValueError(f"Overlapping monthly archives for {series}")
            data[series].update(rows)

    stamps = [START + i * BAR for i in range((END - START) // BAR + 1)]
    for series in PRICE_SERIES:
        missing = set(stamps) - data[series].keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} {series} hours, first {min(missing)}")
    return [(t.isoformat(), *(data[series][t] for series in PRICE_SERIES)) for t in stamps]


def funding() -> list[tuple]:
    start = int((START - SIGNAL_TO_TRADE - SIGNAL_WINDOW).timestamp() * 1000)
    end = int(END.timestamp() * 1000)
    rows = []
    while start <= end:
        query = urlencode({"symbol": SYMBOL, "startTime": start, "endTime": end, "limit": 1000})
        page = json.loads(get(f"{FUNDING_URL}?{query}"))
        if not isinstance(page, list):
            raise ValueError(f"Unexpected Binance funding payload: {page}")
        if not page:
            break
        for event in page:
            ms = int(event["fundingTime"])
            if not start <= ms <= end or event["symbol"] != SYMBOL:
                raise ValueError(f"Unexpected funding record: {event}")
            stamp = datetime.fromtimestamp(ms // 1000, UTC) + timedelta(milliseconds=ms % 1000)
            rows.append((stamp.isoformat(timespec="milliseconds"), event["fundingRate"], event["markPrice"]))
            start = ms + 1
    return rows


def lending() -> list[tuple]:
    rows = []
    for snapshot in json.loads(get(AAVE_URL))["data"]:
        stamp = datetime.fromisoformat(snapshot["timestamp"])
        if START - timedelta(days=2) <= stamp < END:
            rows.append((stamp.isoformat(), snapshot["apyBase"]))
    return sorted(rows)


def gas_blocks() -> list[tuple]:
    rows = []
    for stamp in (START, END):
        lookup = json.loads(get(f"{BLOCK_URL}/{int(stamp.timestamp())}"))
        height = lookup["height"]
        request = {"jsonrpc": "2.0", "id": 1, "method": "eth_getBlockByNumber", "params": [hex(height), False]}
        block = json.loads(get(RPC_URL, request))["result"]
        timestamp = datetime.fromtimestamp(int(block["timestamp"], 16), UTC)
        if not stamp - timedelta(minutes=5) <= timestamp <= stamp or int(block["number"], 16) != height:
            raise ValueError(f"Unexpected block {height} for {stamp}")
        rows.append((stamp.isoformat(), height, timestamp.isoformat(), block["hash"], int(block["baseFeePerGas"], 16)))
    return rows


def csv_bytes(columns: tuple[str, ...], rows: list[tuple]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main() -> None:
    with ThreadPoolExecutor(max_workers=4) as pool:
        price_job = pool.submit(prices)
        funding_job = pool.submit(funding)
        lending_job = pool.submit(lending)
        gas_job = pool.submit(gas_blocks)
        tables = {
            "prices.csv.gz": (("timestamp", *PRICE_SERIES), price_job.result()),
            "funding.csv": (("timestamp", "rate", "mark_price"), funding_job.result()),
            "aave.csv": (("timestamp", "apy_base_pct"), lending_job.result()),
            "gas.csv": (("timestamp", "block", "block_timestamp", "block_hash", "base_fee_wei"), gas_job.result()),
        }

    DATA.mkdir(exist_ok=True)
    digests = {}
    for name, (columns, rows) in tables.items():
        content = csv_bytes(columns, rows)
        # Hash the CSV itself so compression-library changes do not affect the manifest.
        digests[name] = sha256(content).hexdigest()
        (DATA / name).write_bytes(gzip.compress(content, mtime=0) if name.endswith(".gz") else content)
        print(f"{name}: {len(rows)} rows")
    manifest = {
        "sha256_uncompressed": digests,
        "sources": {"klines": ARCHIVE, "funding": FUNDING_URL, "lending": AAVE_URL, "gas": [BLOCK_URL, RPC_URL]},
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
