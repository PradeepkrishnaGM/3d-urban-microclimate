"""Downloads the CityFFD areas (about 4.3 GB) into data/raw/cityffd. Skips files already there."""
import argparse
import csv
import os
import urllib.request
from pathlib import Path

from paths import load_config

URL = "https://huggingface.co/datasets/UMBE-LAB/CityFFD-UrbanMicroclimate/resolve/main/"


def fetch(remote, target):
    if not target.exists():
        part = target.with_name(target.name + ".part")
        urllib.request.urlretrieve(URL + remote, part)
        os.replace(part, target)  # a half-finished download never looks complete


def main(ids=None):
    folder = Path(load_config()["data"]["raw_dir"]) / "cityffd"
    folder.mkdir(parents=True, exist_ok=True)
    fetch("metadata.csv", folder / "metadata.csv")
    with open(folder / "metadata.csv") as f:
        ids = ids or [row["id"] for row in csv.DictReader(f)]
    for i in ids:
        print("Getting", i)
        fetch(f"data/{i}.nc", folder / f"{i}.nc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", help="area ids, for example bcn01 (default: all)")
    main(parser.parse_args().ids)
