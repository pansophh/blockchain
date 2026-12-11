# ETHUSDT Basis Trading

Binance Spot и USDⓈ-M Perpetual, Aave V3 USDT. 01.01.2025 01:00 — 01.01.2026 01:00 UTC. [Отчёт и результаты](report/report.pdf)

## Запуск

Python 3.12, uv, Tectonic. Команды для PowerShell из корня проекта.

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
Push-Location report
tectonic report.tex
Pop-Location
```

Linux/macOS — `.venv/bin/python run.py`, затем `(cd report && tectonic report.tex)`.

Снимок в `data/`. Перезагрузка данных — `python download_data.py`.

## Код

- `config.py` — параметры. `backtest.py` — `daily_inputs()` вычисляет сигнал, `BasisTrader.predict()` выставляет сделки.
- Fractal 1.4.0, commit `05acf0951dbddc7df1cd57148272ab41b7f21294`. `BaseStrategy.run()` исполняет действия. `SimpleSpotExchange` ведёт спот, `SimplePerpEntity` — шорт и фандинг, `SimpleLendingEntity` — депозит и проценты. [Пример API](https://github.com/Logarithm-Labs/fractal-defi/blob/v1.4.0/examples/basis/backtest.py)
- `run.py` — метрики, сверка PnL и графики. В `results/` файлы `metrics.csv` (таблица), `daily.csv` (доходности), `trades.csv` (сделки), `settlements.csv` (фандинг), `signals.csv` и `regimes.csv` (режимы).
