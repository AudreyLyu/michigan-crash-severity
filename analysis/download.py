"""Download the four public SEMCOG layers into data/raw as GeoPackages.

    python analysis/download.py                 # all four layers
    python analysis/download.py excess          # one layer
    python analysis/download.py --counts        # only compare the live record counts with the study's snapshot

The map services answer at most a few thousand records per request, and the crash service also caps a request for all
record identifiers at one million without raising an error. The download therefore walks through ranges of the
identifier itself and checks the final count against the count the service reports.

The data are used under the SEMCOG Copyright License Agreement, which requires this notice wherever they are used:
Copyright © 2026 SEMCOG. All Rights Reserved. Reproduction or Use Without Permission is Prohibited.

Snapshot used in the paper: 29 November 2026. SEMCOG may revise the layers, so later downloads can differ.
"""
from __future__ import annotations

import argparse
import json
import ssl
import time
import urllib.parse
import urllib.request

import certifi

import geopandas as gpd
import pandas as pd

from paths import RAW

TLS = ssl.create_default_context(cafile=certifi.where())
AGOL = "https://services1.arcgis.com/xUx8EjNc6egUPYWh/arcgis/rest/services"
LAYERS = {  # name: (service, records in the study's snapshot)
    "crashes": (f"{AGOL}/crash2025_10year/FeatureServer/0", 1_324_813),
    "road_jurisdiction": ("https://gis.semcog.org/server/rest/services/Hosted/Roads_2022/FeatureServer/69", 242_952),
    "pavement": (f"{AGOL}/FaAndNfa_Pav3to24_for_map/FeatureServer/0", 401_272),
    "excess": (f"{AGOL}/Excess_Capacity_Analysis_WFL1/FeatureServer/1", 22_581),
}


def ask(url: str, tries: int = 5, **params) -> dict:
    body = urllib.parse.urlencode({"f": "json", **params}).encode()
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=180, context=TLS) as r:
                answer = json.load(r)
            if "error" not in answer:
                return answer
            problem = answer["error"]
        except (OSError, json.JSONDecodeError) as err:
            problem = err
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{url}: {problem}")


def count(service: str) -> int:
    return ask(f"{service}/query", where="1=1", returnCountOnly="true")["count"]


def download(name: str, step: int = 1000) -> None:
    service, _ = LAYERS[name]
    info = ask(service)
    oid = info.get("objectIdField") or next(f["name"] for f in info["fields"] if f["type"] == "esriFieldTypeOID")
    stats = json.dumps([dict(statisticType=s, onStatisticField=oid, outStatisticFieldName=s) for s in ("min", "max")])
    ends = {k.lower(): v for k, v in
            ask(f"{service}/query", where="1=1", outStatistics=stats)["features"][0]["attributes"].items()}
    expected, parts, got = count(service), [], 0
    for low in range(int(ends["min"]), int(ends["max"]) + 1, step):
        page = ask(f"{service}/query", where=f"{oid} >= {low} AND {oid} < {low + step}", outFields="*", outSR=4326,
                   f="geojson")
        if page.get("exceededTransferLimit") or page.get("properties", {}).get("exceededTransferLimit"):
            raise RuntimeError(f"{name}: a page of {step} identifiers was truncated; use a smaller step")
        if page["features"]:
            parts.append(gpd.GeoDataFrame.from_features(page["features"], crs=4326))
            got += len(parts[-1])
            print(f"\r{name}: {got:,} of {expected:,}", end="", flush=True)
    print()
    if got != expected:
        raise RuntimeError(f"{name}: downloaded {got:,} records, the service reports {expected:,}")
    table = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)
    if name == "excess":  # the service's own identifier would clash with the GeoPackage key
        table = table.rename(columns={oid: "source_fid"})
    table.to_file(RAW / f"{name}.gpkg", layer=name, driver="GPKG", engine="pyogrio")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Download the SEMCOG layers.")
    cli.add_argument("layers", nargs="*", choices=[*LAYERS, []], default=[])
    cli.add_argument("--counts", action="store_true")
    args = cli.parse_args()
    for layer in args.layers or LAYERS:
        if args.counts:
            live = count(LAYERS[layer][0])
            print(f"{layer}: live {live:,}, snapshot {LAYERS[layer][1]:,}{'' if live == LAYERS[layer][1] else '  (changed)'}")
        elif (RAW / f"{layer}.gpkg").exists():
            print(f"{layer}: already in {RAW}")
        else:
            download(layer)
