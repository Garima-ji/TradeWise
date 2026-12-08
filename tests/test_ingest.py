"""Ingestion tests on tiny synthetic fixtures (no real data needed)."""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from tradewise import ingest

MOVEMENT = """STORE,UPC,WEEK,MOVE,QTY,PRICE,SALE,PROFIT,OK,PRICE_HEX,PROFIT_HEX
2,294,298,11,1,2.62,,-18.83,1,4004F5C28F5C28F6,C032D47AE147AE14
2,294,299,0,1,0,,0,1,0000000000000000,0000000000000000
5,294,300,4,2,5.00,B,12.5,0,4014000000000000,4029000000000000
5,710,300,3,1,9.99,S,22.1,1,4023FAE147AE147B,40361999999999A0
"""
UPC = "COM_CODE,UPC,DESCRIP,SIZE,CASE,NITEM\r\n27,294,BEER LIMIT,12/12O,1,1\r\n27,710,BR\xc4U BEER,24/12O,1,2\r\n"


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    r = tmp_path / "raw"
    (r / "demo_stata").mkdir(parents=True)
    (r / "ccount_stata").mkdir()
    for cat in ("ber", "sdr"):
        (r / f"w{cat}.csv").write_text(MOVEMENT)
        (r / f"upc{cat}.csv").write_bytes(UPC.encode("latin-1"))
    pd.DataFrame({"store": [2.0, 5.0], "zone": [1.0, 2.0], "city": ["A", "B"]}).to_stata(
        r / "demo_stata" / "demo.dta", write_index=False)
    pd.DataFrame({"store": [2] * 7, "date": [f"9001{d:02d}" for d in range(1, 8)],
                  "custcoun": [100.0 + d for d in range(7)], "week": [1] * 7}).to_stata(
        r / "ccount_stata" / "ccount.dta", write_index=False)
    return r


def test_run_keeps_all_rows_and_drops_hex(raw: Path, tmp_path: Path):
    out = tmp_path / "processed"
    results = ingest.run(raw, out)
    assert all(r["rows_raw"] == r["rows_parquet"] for r in results)

    mov = pd.read_parquet(out / "movement" / "category=ber" / "data.parquet")
    assert len(mov) == 4  # ok==0 and price==0 rows kept
    assert list(mov.columns) == ["store", "upc", "week", "move", "qty", "price", "sale", "profit", "ok"]
    assert mov["sale"].isna().sum() == 2 and set(mov["sale"].dropna()) == {"B", "S"}


def test_upc_latin1_and_lowercase(raw: Path, tmp_path: Path):
    out = tmp_path / "p"
    out.mkdir()
    ingest.ingest_upc(raw, out, "ber")
    upc = pd.read_parquet(out / "upc_ber.parquet")
    assert list(upc.columns) == ["com_code", "upc", "descrip", "size", "case", "nitem"]
    assert "BRÄU BEER" in set(upc["descrip"])


def test_ccount_chunked_matches_unchunked(raw: Path, tmp_path: Path):
    out = tmp_path / "p"
    out.mkdir()
    res = ingest.ingest_ccount(raw, out, chunksize=3)  # forces 3 chunks
    assert res["rows_parquet"] == 7
    df = pq.read_table(out / "customer_count_daily.parquet").to_pandas()
    assert df["custcoun"].tolist() == [100.0 + d for d in range(7)]


def test_mismatch_raises():
    with pytest.raises(RuntimeError):
        ingest._check("x", 10, 9)
