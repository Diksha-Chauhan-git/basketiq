"""Download UCI Online Retail II into data/raw/ (run this on your own machine).

    python scripts/download_data.py

Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii  (CC BY 4.0)
If the download fails, get the zip manually from that page (or the Kaggle mirror
"Online Retail II UCI") and put online_retail_II.xlsx / .csv in data/raw/.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} …")
    try:
        with urllib.request.urlopen(URL, timeout=120) as r:
            blob = r.read()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Download failed ({e}). Download the zip manually from the UCI page and extract into {DEST}")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(DEST)
        print("Extracted:", ", ".join(z.namelist()))
    print(f"Done. Next: python -m basketiq.pipeline --source real --raw {DEST / 'online_retail_II.xlsx'}")


if __name__ == "__main__":
    main()
