"""Time and peak memory of the public pyroads calls.

Each (workload, input kind) runs in a fresh subprocess. Inside it the inputs
are built natively (a Polars workload never holds pandas copies), one warm-up
call is made, then:

* time: median and spread of ``--repeats`` calls;
* memory: Linux's peak-RSS counter is reset after the inputs exist and the
  garbage collector has run, then one call is made and its result kept alive.
  ``peak_mib`` is the peak RSS during that call minus the RSS just before it,
  so it includes the output.

Input kinds: ``pandas`` (Arrow-backed strings on pandas 3), ``polars``,
``object`` (pandas with Python-object strings) and ``category`` (pandas
with categorical strings). ``--scale`` multiplies the number of groups
(roads), so ``--scale 0.0005`` gives the small, single-group cases.

Usage::

    uv run python benchmarks/run.py                       # all workloads
    uv run python benchmarks/run.py --only merge split    # a subset
    uv run python benchmarks/run.py --kinds pandas object category polars
    uv run python benchmarks/run.py --scale 0.0005        # small inputs
    uv run python benchmarks/run.py --import-time
    uv run python benchmarks/run.py --save out.json
    uv run python benchmarks/run.py --compare benchmarks/baseline-0.9.1.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np

WORKLOADS = ["merge", "split", "segment", "xsec", "maxlen", "mcv", "make_segments", "stretch", "get_segments_gcd", "interval_merge"]
KINDS = ["pandas", "polars"]
ALL_KINDS = ["pandas", "polars", "object", "category"]
SCALE = float(os.environ.get("PYROADS_BENCH_SCALE", "1"))
_built: list = []


def _roads(count: int) -> int:
    return max(1, round(count * SCALE))


def _network(rng: np.random.Generator, roads: int, rows: int, step: float) -> Dict[str, Any]:
    roads = _roads(roads)
    road = np.repeat(np.array([f"H{i:04d}" for i in range(roads)]), rows)
    cwy = np.where(rng.random(roads * rows) < 0.5, "L", "R")
    start = np.tile(np.arange(rows) * step, roads)
    return {
        "road_no": road,
        "carriageway": cwy,
        "slk_from": start / 1000,
        "slk_to": (start + step) / 1000,
        "true_from": start / 1000,
        "true_to": (start + step) / 1000,
    }


def _frame(kind: str, columns: Dict[str, Any]) -> Any:
    if kind == "polars":
        import polars as pl

        frame = pl.DataFrame(columns)
    else:
        import pandas as pd

        frame = pd.DataFrame(columns)
        text = [name for name, values in columns.items() if np.asarray(values).dtype.kind == "U"]
        if kind == "object":
            frame = frame.astype({name: object for name in text})
        elif kind == "category":
            frame = frame.astype({name: "category" for name in text})
    _built.append(frame)
    return frame


def build(workload: str, kind: str) -> Tuple[Callable[[], Any], int]:
    """Return a zero-argument call and the number of input rows."""
    rng = np.random.default_rng(0)
    from pyroads import homogeneous_segmentation, merge, reshape, segmenter

    if workload == "merge":
        target = _frame(kind, _network(rng, 2000, 100, 100))
        columns = _network(rng, 2000, 500, 20)
        n = len(columns["road_no"])
        columns["width"] = rng.random(n) * 4
        columns["ptype"] = rng.choice(["tA", "tB", "tC", "tD"], n)
        columns["seal"] = rng.choice(["S1", "S2"], n)
        data = _frame(kind, columns)
        actions = [
            merge.Action("width", merge.Aggregation.LengthWeightedAverage()),
            merge.Action("width", merge.Aggregation.Max(), rename="wmax"),
            merge.Action("ptype", merge.Aggregation.KeepLongest()),
            merge.Action("seal", merge.Aggregation.KeepLongest()),
        ]
        return (lambda: merge.on_slk_intervals(target, data, ["road_no", "carriageway"], actions, ("slk_from", "slk_to"))), 1_200_000
    if workload == "split":
        a = _frame(kind, _network(rng, 2000, 250, 40))
        b = _frame(kind, _network(rng, 2000, 100, 100))
        return (
            lambda: segmenter.split_rows_by_segmentation(
                a, b, ["road_no", "carriageway"], ("slk_from", "slk_to"), ("true_from", "true_to"), "ia", "ib"
            )
        ), 700_000
    if workload == "segment":
        columns = _network(rng, 2000, 250, 40)
        columns["surface"] = rng.choice(["A", "B", "C"], len(columns["road_no"]))
        seg = _frame(kind, columns)
        return (
            lambda: segmenter.segment_by_categories_and_slk_true_discontinuities(
                seg, ["road_no", "carriageway", "surface"], ("slk_from", "slk_to"), ("true_from", "true_to")
            )
        ), 500_000
    if workload == "xsec":
        base = _network(rng, 2000, 100, 100)
        lanes = {name: np.concatenate([values] * 4) for name, values in base.items()}
        lanes["xsp"] = np.repeat(np.array(["L1", "L2", "R1", "R2"]), len(base["road_no"]))
        frame = _frame(kind, lanes)
        return (
            lambda: segmenter.cross_sections(frame, ["road_no", "carriageway"], ["xsp"], ("slk_from", "slk_to"), ("true_from", "true_to"))
        ), 800_000
    if workload == "maxlen":
        columns = _network(rng, 2000, 50, 400)
        n = len(columns["road_no"])
        columns["surface"] = rng.choice(["A", "B"], n)
        columns["iri"] = rng.random(n)
        frame = _frame(kind, columns)
        return (
            lambda: segmenter.split_rows_by_category_to_max_segment_length(
                frame, ("slk_from", "slk_to"), ("true_from", "true_to"), ["road_no", "carriageway"], 0.1
            )
        ), 100_000
    if workload == "mcv":
        n = 200_000
        start = np.arange(n) * 0.01
        frame = _frame(kind, {"slk_from": start, "slk_to": start + 0.01, "a": rng.normal(3, 1, n), "b": rng.normal(10, 2, n)})
        return (
            lambda: homogeneous_segmentation.segment_ids_to_minimize_coefficient_of_variation(
                frame, ("slk_from", "slk_to"), ["a", "b"], (0.05, 2.0)
            )
        ), n
    if workload in ("make_segments", "stretch"):
        columns = _network(rng, 2000, 100, 250)
        columns["iri"] = rng.random(len(columns["road_no"]))
        frame = _frame(kind, {k: v for k, v in columns.items() if k not in ("true_from", "true_to")})
        if workload == "make_segments":
            return (lambda: reshape.make_segments(frame, start="slk_from", end="slk_to", max_segment=100)), 200_000
        return (lambda: reshape.stretch(frame, start="slk_from", end="slk_to", segment_size=50)), 200_000
    if workload == "get_segments_gcd":
        # 1,000 m rows except one 1,001 m row: the grid falls to 1 m.
        lengths = np.full(500, 1000.0)
        lengths[-1] = 1001.0
        start = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
        frame = _frame(kind, {"road": np.repeat("A", 500), "s": start / 1000, "e": (start + lengths) / 1000, "v": rng.random(500)})
        return (lambda: reshape.get_segments(frame, id_vars=["road"], start="s", end="e", summarise={"v": "mean"})), 500
    if workload == "interval_merge":
        # 100 m left rows, 20 m right rows: a 20 m grid.
        left = _frame(kind, {k: v for k, v in _network(rng, 200, 100, 100).items() if k not in ("true_from", "true_to")})
        columns = _network(rng, 200, 500, 20)
        columns["iri"] = rng.random(len(columns["road_no"]))
        right = _frame(kind, {k: v for k, v in columns.items() if k not in ("true_from", "true_to")})
        return (
            lambda: reshape.interval_merge(
                left, right, id_vars=["road_no", "carriageway"], start="slk_from", end="slk_to", summarise={"iri": "mean"}
            )
        ), 120_000
    raise ValueError(workload)


def _rss_kib() -> int:
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    raise RuntimeError("VmRSS not found")


def _hwm_kib() -> int:
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    raise RuntimeError("VmHWM not found")


def _reset_hwm() -> None:
    with open("/proc/self/clear_refs", "w") as clear_refs:
        clear_refs.write("5")


def _rows(result: Any) -> int:
    if isinstance(result, tuple):
        return sum(_rows(part) for part in result)
    return len(result)


def measure(workload: str, kind: str, repeats: int) -> Dict[str, Any]:
    call, _ = build(workload, kind)
    rows_in = sum(len(frame) for frame in _built)
    call()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = call()
        times.append(time.perf_counter() - start)
        del result
    gc.collect()
    before = _rss_kib()
    _reset_hwm()
    result = call()
    peak = _hwm_kib() - before
    quartiles = statistics.quantiles(times, n=4) if len(times) > 1 else [times[0]] * 3
    return {
        "workload": workload,
        "kind": kind,
        "rows_in": rows_in,
        "rows_out": _rows(result),
        "median_ms": statistics.median(times) * 1e3,
        "iqr_ms": (quartiles[2] - quartiles[0]) * 1e3,
        "peak_mib": peak / 1024,
    }


def _environment() -> Dict[str, Any]:
    import pandas as pd

    import pyroads

    info = {"python": platform.python_version(), "machine": platform.machine(), "cpus": os.cpu_count(), "pandas": pd.__version__}
    info["pyroads"] = pyroads.__version__
    try:
        import polars as pl

        info["polars"] = pl.__version__
    except ImportError:
        pass
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=WORKLOADS, choices=WORKLOADS)
    parser.add_argument("--kinds", nargs="*", default=KINDS, choices=ALL_KINDS)
    parser.add_argument("--scale", type=float, default=SCALE, help="multiply the number of groups (roads)")
    parser.add_argument("--import-time", action="store_true", help="also time `import pyroads` in fresh processes")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        print(json.dumps(measure(*args.child, args.repeats)))
        return

    results = []
    environment = {**os.environ, "PYROADS_BENCH_SCALE": str(args.scale)}
    for workload in args.only:
        for kind in args.kinds:
            command = [sys.executable, __file__, "--child", workload, kind, "--repeats", str(args.repeats)]
            completed = subprocess.run(command, capture_output=True, text=True, env=environment)
            if completed.returncode != 0:
                error = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "failed"
                results.append({"workload": workload, "kind": kind, "error": error})
            else:
                results.append(json.loads(completed.stdout.strip().splitlines()[-1]))

    baseline = {}
    if args.compare:
        baseline = {(row["workload"], row["kind"]): row for row in json.loads(args.compare.read_text())["results"]}
    print(f"{'workload':18s} {'kind':8s} {'rows in':>10s} {'rows out':>10s} {'median ms':>10s} {'iqr':>7s} {'peak MiB':>9s}")
    for row in results:
        if "error" in row:
            print(f"{row['workload']:18s} {row['kind']:8s} error: {row['error']}")
            continue
        line = (
            f"{row['workload']:18s} {row['kind']:8s} {row['rows_in']:>10,} {row['rows_out']:>10,} "
            f"{row['median_ms']:>10.1f} {row['iqr_ms']:>7.1f} {row['peak_mib']:>9.1f}"
        )
        old = baseline.get((row["workload"], row["kind"]))
        if old and "error" not in old:
            line += f"   time x{row['median_ms'] / old['median_ms']:.2f}  peak {row['peak_mib'] - old['peak_mib']:+.1f} MiB"
        print(line)
    report: Dict[str, Any] = {"environment": {**_environment(), "scale": args.scale}, "results": results}
    if args.import_time:
        report["import_ms"] = _import_ms(args.repeats)
        old = json.loads(args.compare.read_text()).get("import_ms") if args.compare else None
        print(f"import pyroads: {report['import_ms']:.1f} ms" + (f"   x{report['import_ms'] / old:.2f}" if old else ""))
    if args.save:
        args.save.write_text(json.dumps(report, indent=2) + "\n")


def _import_ms(repeats: int) -> float:
    """Median wall time of `import pyroads` in a fresh interpreter."""
    times = []
    for _ in range(max(repeats, 3)):
        start = time.perf_counter()
        subprocess.run([sys.executable, "-c", "import pyroads"], check=True)
        times.append(time.perf_counter() - start)
    baseline = []
    for _ in range(max(repeats, 3)):
        start = time.perf_counter()
        subprocess.run([sys.executable, "-c", "pass"], check=True)
        baseline.append(time.perf_counter() - start)
    return (statistics.median(times) - statistics.median(baseline)) * 1e3


if __name__ == "__main__":
    main()
