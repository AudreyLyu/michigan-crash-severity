"""Folders used by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"            # the four SEMCOG layers, written by download.py (not in the repository)
TAB = ROOT / "outputs" / "tables"      # result tables; large intermediate files (*.pkl, *.npz) are not in the repository
FIG = ROOT / "paper" / "figures"
for folder in (RAW, TAB, FIG):
    folder.mkdir(parents=True, exist_ok=True)
