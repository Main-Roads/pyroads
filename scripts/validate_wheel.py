from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import venv
import zipfile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--polars", action="store_true", help="also validate the optional Polars edge")
    args = parser.parse_args()

    wheel = args.wheel.resolve()
    if not wheel.is_file() or wheel.suffix != ".whl":
        raise SystemExit(f"Wheel does not exist: {wheel}")
    # One stable-ABI wheel per platform serves every supported CPython.
    if "-cp310-abi3-" not in wheel.name:
        raise SystemExit(f"Expected a cp310-abi3 wheel, got {wheel.name}")

    with zipfile.ZipFile(wheel) as archive:
        bad_member = archive.testzip()
    if bad_member is not None:
        raise SystemExit(f"Corrupt wheel member: {bad_member}")

    environment = Path(tempfile.mkdtemp(prefix="pyroads-wheel-check-"))
    try:
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            [python, "-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "pip"],
            check=True,
        )
        # Install with the declared dependencies, so a missing or wrong
        # requirement fails here rather than for users.
        subprocess.run(
            [python, "-m", "pip", "install", "--disable-pip-version-check", str(wheel) + ("[polars]" if args.polars else "")],
            check=True,
        )

        check = """
import pathlib
import numpy as np
import pyroads
import pyroads._native as native

assert pyroads.__version__ == expected_version
assert pyroads.backend() == "rust"
assert pyroads.__backend__ == "rust"
assert pathlib.Path(native.__file__).resolve().suffix in {".pyd", ".so"}
result = native.cumulative_p(np.array([1.0, 2.0, 3.0]))
assert result.shape == (2,)

import pandas as pd
from pyroads import merge, segmenter

target = pd.DataFrame({"road": ["H1", "H1", "H2"], "slk_from": [0.0, 1.0, 0.0], "slk_to": [1.0, 2.0, 1.0]})
data = pd.DataFrame({
    "road": ["H1", "H1", None],
    "slk_from": [0.0, 0.5, 0.0],
    "slk_to": [0.5, 2.0, 1.0],
    "surface": ["AC", None, "SS"],
    "iri": [2.0, 3.0, 9.0],
})
merged = merge.on_slk_intervals(
    target,
    data,
    ["road"],
    [
        merge.Action("surface", merge.Aggregation.KeepLongest()),
        merge.Action("iri", merge.Aggregation.Max(), rename="iri_max"),
    ],
    ("slk_from", "slk_to"),
)
assert merged["iri_max"].tolist()[:2] == [3.0, 3.0], merged
assert merged["surface"].iloc[0] == "AC" and pd.isna(merged["surface"].iloc[2]), merged
ids = segmenter.segment_by_categories_and_slk_discontinuities(target, ["road"], ("slk_from", "slk_to"))
assert ids.tolist() == [0, 0, 1], ids
print(f"pyroads {pyroads.__version__}")
print(f"backend: {pyroads.backend()}")
print(f"native: {native.__file__}")
"""
        if args.polars:
            check += """
import polars as pl
polars_target = pl.from_pandas(target)
merged = merge.on_slk_intervals(
    polars_target, pl.from_pandas(data), ["road"],
    [merge.Action("surface", merge.Aggregation.KeepLongest()), merge.Action("iri", merge.Aggregation.Max())],
    ("slk_from", "slk_to"),
)
assert merged["iri"].to_list() == [3.0, 3.0, None], merged
assert merged["surface"][0] == "AC" and merged["surface"][2] is None, merged
ids = segmenter.segment_by_categories_and_slk_discontinuities(polars_target, ["road"], ("slk_from", "slk_to"))
assert ids.to_list() == [0, 0, 1], ids
"""
        environment_vars = os.environ.copy()
        environment_vars.pop("PYTHONPATH", None)
        subprocess.run(
            [python, "-c", f"expected_version = {args.expected_version!r}\n{check}"],
            cwd=environment,
            env=environment_vars,
            check=True,
        )
    finally:
        shutil.rmtree(environment, ignore_errors=True)


if __name__ == "__main__":
    main()