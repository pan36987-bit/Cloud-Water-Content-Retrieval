"""Save official Cloudnet file metadata and download URLs for review.

The catalogue does not choose between instruments or silently use new versions.
"""

import argparse
import json
from pathlib import Path

import requests


def query(site, start, end, product=None):
    params = {
        "site": site,
        "dateFrom": start,
        "dateTo": end,
        "allVersions": "",
        "showLegacy": "",
    }
    if product:
        params["product"] = product
    response = requests.get(
        "https://cloudnet.fmi.fi/api/files", params=params, timeout=60
    )
    response.raise_for_status()
    return response.json()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", required=True)
    p.add_argument("--from-date", required=True)
    p.add_argument("--to-date", required=True)
    p.add_argument("--product")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    data = query(a.site, a.from_date, a.to_date, a.product)
    out = Path(a.output)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(
        f"{len(data)} catalogue entries saved. Review instrument, UUID, checksum and licence before download."
    )


if __name__ == "__main__":
    main()
