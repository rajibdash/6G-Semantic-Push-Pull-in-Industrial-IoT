"""Tests for the figures, tables and command line.

Author: Rajib Dash
"""

import csv

import matplotlib.image as mpimg
import pytest

import run_simulation

FIGURES = ("tradeoff", "costs", "ablation", "conditions", "traces")
TABLES = {"methods": 5, "outage_sweep": 35, "ablation": 5, "sensitivity": 9}


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    run_simulation.main(["--quick", "--workers", "2", "--out", str(out)])
    return out


@pytest.mark.parametrize("name", FIGURES)
def test_figure_is_drawn(output, name):
    image = mpimg.imread(output / f"{name}.png")[:, :, :3]
    assert min(image.shape[:2]) > 300
    assert (image.min(axis=2) < 0.9).mean() > 0.01      # not a blank canvas


@pytest.mark.parametrize("name, rows", TABLES.items())
def test_table_is_complete(output, name, rows):
    with open(output / f"{name}.csv", newline="", encoding="utf-8") as fh:
        table = list(csv.DictReader(fh))
    assert len(table) == rows
    assert all(float(r["theta_rms_deg"]) > 0 for r in table)


def test_nothing_unexpected_is_written(output):
    expected = {f"{f}.png" for f in FIGURES} | {f"{t}.csv" for t in TABLES}
    assert {p.name for p in output.iterdir()} == expected


@pytest.mark.parametrize("args", [["--seeds", "0"], ["--workers", "-1"]])
def test_bad_arguments_are_rejected(args):
    with pytest.raises(SystemExit):
        run_simulation.main(args)
