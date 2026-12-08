"""Sanity check of the raw Dominick's files in data/raw/.

Run from anywhere: python scripts/check_raw.py
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
CATEGORIES = ["ber", "sdr"]

# The *_hex columns duplicate price/profit as hex strings; skipping them keeps
# memory manageable for the 1.2 GB soft-drinks file.
SKIP_COLS = {"price_hex", "profit_hex"}

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def load_movement(path: Path) -> tuple[list[str], pd.DataFrame]:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    keep = [c for c in header if c.lower() not in SKIP_COLS]
    df = pd.read_csv(path, usecols=keep, dtype={"SALE": "string"}, low_memory=False)
    df.columns = df.columns.str.lower()
    return [c.lower() for c in header], df


def check_category(cat: str) -> None:
    section(f"Category: {cat}")
    mov_path = RAW / f"w{cat}.csv"
    upc_path = RAW / f"upc{cat}.csv"

    all_cols, mov = load_movement(mov_path)
    upc = pd.read_csv(upc_path, encoding="latin-1")
    upc.columns = upc.columns.str.lower()

    print(f"\n-- {mov_path.name}: columns in file: {all_cols}")
    print(f"   (not loaded: {sorted(SKIP_COLS)})")
    print(mov.dtypes.to_string())
    print(f"\n-- {upc_path.name}: columns and dtypes")
    print(upc.dtypes.to_string())

    usable_mask = (mov["ok"] == 1) & (mov["price"] > 0) & (mov["move"] > 0)
    usable = mov[usable_mask]
    print(f"\nTotal rows:  {len(mov):,}")
    print(f"Usable rows: {len(usable):,} ({len(usable) / len(mov):.1%})  [ok==1, price>0, move>0]")

    mov_upcs = mov["upc"].unique()
    in_upc_file = pd.Series(mov_upcs).isin(upc["upc"]).mean()
    print(f"\nStores: {mov['store'].nunique():,}")
    print(f"UPCs in movement file: {len(mov_upcs):,}")
    print(f"UPCs in UPC file:      {upc['upc'].nunique():,}")
    print(f"Share of movement UPCs found in UPC file: {in_upc_file:.1%}")

    print(f"\nWeek range: {mov['week'].min()} - {mov['week'].max()}")
    sale = usable["sale"].str.strip()
    has_sale = sale.notna() & (sale != "")
    print(f"Share of usable rows with non-empty sale flag: {has_sale.mean():.1%}")
    print("Sale flag value counts (usable rows):")
    print(sale.value_counts(dropna=False).to_string())

    print("\nSample rows (movement):")
    print(mov.sample(3, random_state=0).to_string())
    print("\nSample rows (UPC):")
    print(upc.sample(3, random_state=0).to_string())


def check_stata() -> None:
    section("Stata files")
    demo_path = RAW / "demo_stata" / "demo.dta"
    if demo_path.exists():
        demo = pd.read_stata(demo_path)
        print(f"demo.dta shape: {demo.shape}")
        print(f"demo.dta columns: {demo.columns.tolist()}")
    else:
        print(f"MISSING: {demo_path}")

    ccount_path = RAW / "ccount_stata" / "ccount.dta"
    if ccount_path.exists():
        with pd.read_stata(ccount_path, iterator=True) as reader:
            ccount = reader.read(100_000)
        print(f"\nccount.dta (first {len(ccount):,} rows) columns: {ccount.columns.tolist()}")
        print(ccount.head(3).to_string())
    else:
        print(f"MISSING: {ccount_path}")


if __name__ == "__main__":
    for cat in CATEGORIES:
        check_category(cat)
    check_stata()
