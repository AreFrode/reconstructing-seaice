import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import earthaccess

from config.paths import PATH_LEADS

def ensure_login():
    auth = earthaccess.login(strategy = "netrc", persist = True)
    if auth is None:
        raise RuntimeError("Earthdata login failes")


def main():
    OUTDIR = pathlib.Path(f"{PATH_LEADS}/Data/MODIS")
    os.makedirs(OUTDIR, exist_ok = True)

    PRODUCTS = {
        "MYD02HKM": {
            "DATES": ("2024-03-28T09:30", "2024-03-28T09:35")
        },
        "MYD03": {
            "DATES": ("2024-03-28T09:30", "2024-03-28T0935")
        },
        "MYD29": {
            "DATES": ("2024-03-28T09:30", "2024-03-28T0935")
        }
    }

    ensure_login()
    all_results = []
    for short_name, cfg in PRODUCTS.items():
        results = earthaccess.search_data(
            short_name = short_name,
            temporal = cfg["DATES"]
        )
        all_results.extend(results)

    downloaded = earthaccess.download(all_results, local_path=str(OUTDIR))
    print(f"Downloaded {len(downloaded)} files to {OUTDIR.resolve()}")

    for nc in OUTDIR.glob("*.nc"):
        nc.unlink(missing_ok=True)

     

if __name__ == "__main__":
    main()