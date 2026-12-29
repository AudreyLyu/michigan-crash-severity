"""Block-level KHB sensitivity: every block's share of the night gap under the main model and
each sensitivity specification (point estimates), plus the decomposition without the darkness block.

Output: outputs/tables/22b_khb_block_sensitivity.csv
Usage: python analysis/khb_sensitivity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import severity as sv  # noqa: E402


def main():
    c = sv.load()
    rows = []
    for scope, d in sv.scopes(c):
        county = deer = scope != "Detroit"
        specs = {"main": (d, sv.BLOCKS),
                 "fatal only (K)": (d.assign(ka=d.k), sv.BLOCKS),
                 "excl. hit-and-run": (d[d.HITNRUN.eq(0)], {k: v for k, v in sv.BLOCKS.items() if not k.startswith("Hit")}),
                 "excl. 2020-2021": (d[~d.YEAR.isin([2020, 2021])], sv.BLOCKS),
                 "without darkness block": (d, {k: v for k, v in sv.BLOCKS.items() if not k.startswith("Darkness")})}
        for label, (dd, blocks) in specs.items():
            p = sv.khb_point(dd, blocks, county, deer)
            row = dict(scope=scope, spec=label, n=len(dd), explained_pct=100 * (1 - p["direct"] / p["total"]),
                       ame_explained_pct=100 * (1 - p["AME_direct"] / p["AME_total"]), dropped=p["_dropped"])
            for b in sv.BLOCKS:
                row[b] = 100 * p[b] / p["total"] if b in p else float("nan")
            rows.append(row)
            print(scope, label, round(row["explained_pct"], 1), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(sv.TAB / "22b_khb_block_sensitivity.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
