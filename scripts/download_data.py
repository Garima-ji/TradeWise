"""Download the Dominick's Finer Foods files used by Tradewise into data/raw/.

Source: James M. Kilts Center for Marketing, University of Chicago Booth School of Business
        https://www.chicagobooth.edu/research/kilts/datasets/dominicks
The data are for ACADEMIC RESEARCH USE ONLY; read the Kilts Center's terms on that page before downloading.

Downloaded automatically (movement + UPC files, beer and soft drinks):
    data/raw/wber.csv, data/raw/wsdr.csv    (from wber.zip / wsdr.zip; the zips are deleted after extraction)
    data/raw/upcber.csv, data/raw/upcsdr.csv
Downloaded by hand from the page above (Stata versions of the demographics and customer-count files, and the
manual), because this script does not hard-code their URLs:
    data/raw/demo_stata/demo.dta
    data/raw/ccount_stata/ccount.dta
    docs/Dominicks-Manual-and-Codebook_KiltsCenter.pdf

Existing files are skipped. If a download fails, the script stops and prints the URL; it never tries another URL.

Usage: python -I scripts/download_data.py [--categories ber sdr] [--dry-run]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
BASE = "https://www.chicagobooth.edu/-/media/enterprise/centers/kilts/datasets/dominicks-dataset"
PAGE = "https://www.chicagobooth.edu/research/kilts/datasets/dominicks"

MANUAL_FILES = [RAW / "demo_stata" / "demo.dta", RAW / "ccount_stata" / "ccount.dta",
                ROOT / "docs" / "Dominicks-Manual-and-Codebook_KiltsCenter.pdf"]


def files_for(cat: str) -> list[tuple[str, Path, bool]]:
    """(url, target, is_zip) per category; a zip target is the CSV extracted from it."""
    return [(f"{BASE}/movement_csv-files/w{cat}.zip", RAW / f"w{cat}.csv", True),
            (f"{BASE}/upc_csv-files/upc{cat}.csv", RAW / f"upc{cat}.csv", False)]


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "tradewise-download/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        sys.exit(f"Download failed: {url}\n  {e}\nNot trying any other URL. Check the Kilts page: {PAGE}")
    tmp.replace(dest)


def extract_csv(zip_path: Path, target: Path) -> None:
    """Extract the one member named like the target (by base name only: no paths from the archive are used)."""
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if Path(m.filename).name.lower() == target.name.lower()]
        if len(members) != 1:
            sys.exit(f"{zip_path.name}: expected exactly one member named {target.name}, found "
                     f"{[m.filename for m in z.infolist()]}")
        with z.open(members[0]) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", nargs="+", default=["ber", "sdr"], choices=["ber", "sdr"])
    ap.add_argument("--dry-run", action="store_true", help="only list what would be downloaded")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    print("Dominick's data: Kilts Center for Marketing, Chicago Booth. Academic research use only.\n")
    for cat in a.categories:
        for url, target, is_zip in files_for(cat):
            if target.exists():
                print(f"  exists, skipped: {target.relative_to(ROOT)}")
                continue
            print(f"  {'would download' if a.dry_run else 'downloading'}: {url}")
            if a.dry_run:
                continue
            if is_zip:
                zp = RAW / Path(url).name
                download(url, zp)
                extract_csv(zp, target)
                zp.unlink()
            else:
                download(url, target)
            print(f"    -> {target.relative_to(ROOT)} ({target.stat().st_size / 1e6:,.0f} MB)")
    missing = [p for p in MANUAL_FILES if not p.exists()]
    if missing:
        print(f"\nDownload these by hand from {PAGE}:")
        for p in missing:
            print(f"  {p.relative_to(ROOT)}")
    else:
        print("\nAll files present.")


if __name__ == "__main__":
    main()
