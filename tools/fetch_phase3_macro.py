"""Fetch the four audited stress-test macro series from official FRED CSV endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "outputs" / "phase3" / "stress" / "macro"
START = "2005-01-01"
END = "2026-03-31"
SERIES = {
    "unemployment": "UNRATE",
    "hpi_index": "CSUSHPINSA",
    "gdp_growth": "A191RL1Q225SBEA",
    "mortgage_rate": "MORTGAGE30US",
}


def official_url(series_id: str) -> str:
    query = urlencode({"id": series_id, "cosd": START, "coed": END})
    return f"https://fred.stlouisfed.org/graph/fredgraph.csv?{query}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fetched = datetime.now(timezone.utc).isoformat(timespec="seconds")
    frames, provenance = {}, []
    for name, series_id in SERIES.items():
        url = official_url(series_id)
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        frame = pd.read_csv(BytesIO(payload))
        frame.columns = ["date", name]
        frame["date"] = pd.to_datetime(frame["date"])
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
        frame = frame[frame["date"].between(START, END)].dropna(subset=[name])
        if frame.empty:
            raise RuntimeError(f"FRED returned no usable observations for {series_id}")
        frames[name] = frame
        provenance.append({
            "field": name,
            "fred_series": series_id,
            "official_url": url,
            "requested_start": START,
            "requested_end": END,
            "first_observation": frame["date"].min().date().isoformat(),
            "latest_observation": frame["date"].max().date().isoformat(),
            "observation_count": len(frame),
            "retrieved_utc": fetched,
        })
        print(f"{series_id}: {len(frame)} observations through {frame['date'].max().date()}")

    unemployment = frames["unemployment"].set_index("date")["unemployment"].resample("YE").mean()
    mortgage = frames["mortgage_rate"].set_index("date")["mortgage_rate"].resample("YE").mean()
    gdp = frames["gdp_growth"].set_index("date")["gdp_growth"].resample("YE").mean()
    hpi = frames["hpi_index"].set_index("date")["hpi_index"].resample("YE").last()
    annual = pd.concat([
        unemployment.rename("unemployment"),
        (hpi.pct_change() * 100).rename("hpi_yoy"),
        gdp.rename("gdp_growth"),
        mortgage.rename("mortgage_rate"),
    ], axis=1).reset_index()
    annual["year"] = annual["date"].dt.year
    annual = annual[["year", "unemployment", "hpi_yoy", "gdp_growth", "mortgage_rate"]]
    annual = annual[annual["year"].between(2006, 2026)]
    annual.to_csv(OUT / "fred_macro_annual.csv", index=False)

    long = []
    for name, frame in frames.items():
        part = frame.rename(columns={name: "value"}).copy()
        part.insert(1, "field", name)
        part.insert(2, "fred_series", SERIES[name])
        long.append(part)
    pd.concat(long, ignore_index=True).to_csv(OUT / "fred_observations.csv", index=False)
    (OUT / "fred_provenance.json").write_text(
        json.dumps({
            "provider": "Federal Reserve Bank of St. Louis FRED",
            "retrieved_utc": fetched,
            "requested_range": [START, END],
            "transformations": {
                "unemployment": "annual mean of monthly UNRATE",
                "hpi_yoy": "year-end CSUSHPINSA percentage change from prior year-end",
                "gdp_growth": "annual mean of quarterly annualized real-GDP percentage changes",
                "mortgage_rate": "annual mean of weekly MORTGAGE30US",
            },
            "series": provenance,
        }, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FRED_FETCH_FAILED: {exc}", file=sys.stderr)
        raise
