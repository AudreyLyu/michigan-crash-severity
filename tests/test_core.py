"""Checks of the parts that every result depends on. They need no data: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from build_tables import solar_elevation  # noqa: E402
from count_models import deviance, shrink  # noqa: E402
from link_roads import containing  # noqa: E402


def brute_force(points, intervals):
    return {(i, j) for i, (r, at) in enumerate(points[["route", "at"]].to_numpy()) for j, (q, low, high) in
            enumerate(intervals[["route", "low", "high"]].to_numpy()) if r == q and r > 0 and low <= at <= high}


def test_interval_search_equals_brute_force():
    """Overlapping intervals, shared end points, missing milepoints and unknown routes."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        low = rng.integers(0, 40, 60) / 4
        intervals = pd.DataFrame({"route": rng.integers(1, 5, 60), "low": low, "high": low + rng.integers(0, 12, 60) / 4})
        points = pd.DataFrame({"route": rng.integers(0, 7, 80).astype(float), "at": rng.integers(0, 60, 80) / 4})
        points.loc[rng.integers(0, 80, 5), "at"] = np.nan
        got = containing(points, intervals)
        assert set(map(tuple, got.to_numpy())) == brute_force(points, intervals)
        assert not got.duplicated().any()


def test_milepoint_at_a_boundary_finds_both_segments():
    intervals = pd.DataFrame({"route": [7, 7], "low": [0.0, 1.5], "high": [1.5, 3.0]})
    assert containing(pd.DataFrame({"route": [7.0], "at": [1.5]}), intervals).interval.tolist() == [0, 1]


@pytest.mark.parametrize("utc, expected", [
    ("2025-06-21 17:34", 71.1),     # solar noon at the summer solstice: 90 - 42.33 + 23.44
    ("2025-12-21 17:30", 24.2),     # and at the winter solstice
])
def test_solar_elevation_in_detroit(utc, expected):
    got = solar_elevation(pd.DatetimeIndex([utc]), np.array([42.33]), np.array([-83.05]))[0]
    assert got == pytest.approx(expected, abs=0.3)


def test_poisson_deviance():
    y = np.array([0, 1, 4])
    assert deviance(y, np.maximum(y, 1e-9)) == pytest.approx(0, abs=1e-6)
    assert deviance([0], [2.0]) == pytest.approx(4.0)                    # 2 * mu when nothing happened
    assert deviance([2], [1.0]) == pytest.approx(2 * (2 * np.log(2) - 1))


def test_empirical_bayes_lies_between_model_and_record():
    d = pd.DataFrame({"seg_id": np.repeat([1, 2, 3], 4), "YEAR": np.tile(range(2016, 2020), 3), "miles": 1.0,
                      "crashes": [0, 0, 0, 0, 9, 8, 10, 9, 2, 1, 3, 2]})
    got = pd.Series(shrink(d, np.full(12, 3.0), 2019)).groupby(d.seg_id).first()
    record = d.groupby("seg_id").crashes.mean()
    assert (np.minimum(record, 3) <= got + 1e-9).all() and (got <= np.maximum(record, 3) + 1e-9).all()
    assert got.is_monotonic_increasing is False and got[2] > got[3] > got[1]
