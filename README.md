# pyroads

`pyroads` is a Python toolkit for preparing, segmenting, merging, and analysing
linear road-asset data. It consolidates the former `segmenter`,
`homogeneous-segmentation`, and `merge-segments` projects behind one package.

## Installation

### Precompiled release wheels

Precompiled wheels are published on the
[GitHub Releases page](https://github.com/Main-Roads/pyroads/releases). Each
release has one wheel per platform: Windows x86-64, Linux x86-64 and Linux
aarch64 (ARM64). The wheels use CPython's stable ABI (`abi3`), so the same
wheel installs on CPython 3.10 and newer (regular, not free-threaded builds);
releases are tested on CPython 3.10 to 3.14. Other platforms, such as macOS,
need a source build with a Rust toolchain.

These wheels include the Rust extension, so Windows and Databricks users do not
need Rust or a C compiler installed locally. pip installs the runtime
dependencies: pandas 2.0 or newer, NumPy, pyarrow 14 or newer, `deprecated`
and `requests`. Polars 1.3 or newer is optional (`pyroads[polars]`).

#### Install the latest compatible wheel

The following notebook-friendly snippet selects the latest release and the
wheel matching the running platform and architecture:

```python
import platform
import sys
import requests

if sys.version_info < (3, 10):
	raise RuntimeError("pyroads needs Python 3.10 or newer")

if sys.platform == "win32":
	platform_tag = "win_amd64"
elif sys.platform.startswith("linux"):
	platform_tag = f"manylinux_2_17_{platform.machine()}"
else:
	raise RuntimeError(
		f"No pyroads wheel for {sys.platform}; wheels exist for Windows x86-64 "
		"and Linux x86-64/aarch64"
	)

release = requests.get(
	"https://api.github.com/repos/Main-Roads/pyroads/releases/latest"
	).json()
wheel_url = next(
	asset["browser_download_url"]
	for asset in release["assets"]
	if "-abi3-" in asset["name"]
	and platform_tag in asset["name"]
)

# Install the selected wheel in the active environment
!python -m pip install $wheel_url
```

This works for local Windows/Linux environments and Databricks Linux
notebooks. For a Unity Catalog Volume or cluster library, upload the selected
wheel URL's file and configure that same wheel through the Databricks library
interface.

Verify the installed package and active native backend:

```python
import pyroads
print(pyroads.__version__)
print(pyroads.backend())
```

The expected backend for a release wheel is `rust`.

### Developer installation from source

Installing directly from GitHub builds the Rust extension locally and therefore
requires a compatible Rust toolchain with `cargo` and `rustc`, plus a Python
build environment. Install a tagged release, or `main` for the latest
unreleased changes:

```bash
pip install git+https://github.com/Main-Roads/pyroads.git@v0.10.0
pip install git+https://github.com/Main-Roads/pyroads.git@main
```

The build frontend installs Maturin automatically. pyroads always runs its
Rust kernels: if the extension cannot be imported, `import pyroads` fails with
an installation hint.

For development from a checkout:

```bash
uv sync
uv run pytest
```

## Public API

### Reshaping and mappings

```python
from pyroads.reshape import get_segments, interval_merge, make_segments, stretch
from pyroads.mappings.cross_sectional_position import cway_to_side, get_lanes
from pyroads.mappings.pavement import map_pavement_type_name_to_id
from pyroads.mappings.route import route_change, route_description
from pyroads.mappings.surface import surf_id, surf_type
from pyroads.calc import first, last, most_common, q75, q90, q95
```

### Segmenting road data

```python
from pyroads.segmenter import (
	check_linear_index,
	cross_sections_normalised,
	fetch_road_network_info,
	segment_by_categories_and_slk_discontinuities,
	segment_by_categories_and_slk_true_discontinuities,
	split_rows_by_category_to_max_segment_length,
	split_rows_by_segmentation,
)
```

These functions identify category and linear-index discontinuities, split rows
into regular lengths, validate segmentation indexes, and calculate normalized
cross-sections.

### Homogeneous segmentation

```python
from pyroads.homogeneous_segmentation import (
	segment_ids_to_maximize_spatial_heterogeneity,
	segment_ids_to_minimize_coefficient_of_variation,
)
```

Both methods accept a DataFrame, a pair of linear-measure columns, condition
columns, and an allowed segment-length range.

### Merging interval data

```python
from pyroads.merge import Action, Aggregation, on_slk_intervals

result = on_slk_intervals(
	target=segmentation,
	data=measurements,
	join_left=["road", "cwy"],
	column_actions=[
		Action("roughness", Aggregation.LengthWeightedAverage()),
		Action("surface", Aggregation.KeepLongest()),
	],
	from_to=("slk_from", "slk_to"),
)
```

`on_slk_intervals()` accepts pandas DataFrames, or Polars DataFrames for both
`target` and `data` (with the optional `polars` extra), and returns the same
type. Both merge every join group in a single native call and return
identical results. Rows whose join key contains a missing value are not
matched and receive empty results. The `legacy` argument is deprecated: it is
still accepted, but it warns and has no effect, since the legacy
implementation was removed in 0.10. It will be removed in 1.0.

The native kernels can borrow buffers while Python's GIL is released.
Do not mutate or resize inputs or their aliases (including the original
NumPy arrays) until the call returns. Concurrent reads are fine.

Row positions use the platform's native width. Group codes are 32-bit:
an operation that exceeds their distinct-key capacity raises `ValueError`.
Unsigned keys retain their full order. When joining signed and unsigned
integer columns, convert both to a common type first if the unsigned
values exceed `2**63 - 1`.

#### Threads

The merge, the segmenter, homogeneous segmentation and reshape operations
run parallel native work on a Rayon thread pool. Two
independent pools may be active, each sized to all logical CPUs by default:

| Environment variable | Controls |
| --- | --- |
| `RAYON_NUM_THREADS` | pyroads native kernels |
| `POLARS_MAX_THREADS` | Polars' own query engine |

Set both before importing `pyroads` or `polars`; each pool reads its variable
only once, when it is created. On a shared machine, such as a Databricks
driver, size them so that together they do not exceed the cores available.

`pyroads.set_num_threads(4)` makes every later pyroads call in the process use
four threads (`pyroads.set_num_threads(None)` restores the default), and
`n_jobs=4` does the same for one call, for example
`on_slk_intervals(..., n_jobs=4)`, `cross_sections(..., n_jobs=4)` or
`interval_merge(..., n_jobs=4)`. Results do not depend on the number of
threads.

### Fetching Main Roads WA data

`fetch_road_network_info()` returns a Pandas DataFrame. It does not write a
CSV or Parquet file automatically; the complete response is assembled in
memory. The default request selects road attributes without geometry and uses
stable `OBJECTID` pagination.

```python
roads = fetch_road_network_info(
	additional_params={
		"where": "ROAD = 'H001'",
		"outFields": "ROAD,START_SLK,END_SLK,OBJECTID",
	},
	chunk_limit=1,
)

roads.to_parquet("road_network.parquet", index=False)
```

Use `returnGeometry=True` when geometry is required, or pass `url` to a
compatible ArcGIS REST endpoint. `query_params` replaces all defaults;
`additional_params` and legacy keyword arguments override selected defaults.

## Compatibility

The merge, segmenter, homogeneous segmentation, reshape and mapping functions
accept pandas DataFrames or Polars DataFrames and return the same type. Polars results mark a missing value `null` and keep a
NaN that arithmetic produced; Polars frames have no index, so "index"
outputs are row positions.

The consolidated package preserves the public function behavior while moving
the import paths under `pyroads`. Existing standalone repositories remain
useful as historical references, but new code should import from:

- `pyroads.segmenter`
- `pyroads.homogeneous_segmentation`
- `pyroads.merge`

## Examples and tests

Runnable example scripts are under [`examples/`](examples/), including merge
benchmarks and chart generation. Manual notebooks are under
[`examples/segmenter/`](examples/segmenter/). Documentation images from the
former projects are under [`readme_extras/`](readme_extras/).

The consolidated automated tests are under [`test/`](test/) and are grouped by
functionality. Run them with:

```bash
uv run pytest
```

## Developer guide

### Development prerequisites

Development requires:

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- A stable Rust toolchain providing `cargo` and `rustc`
- A C build environment supported by PyO3 on the target operating system

Install Rust with [rustup](https://rustup.rs/) when it is not already managed
by the development machine. Check the tools before building:

```bash
python --version
uv --version
rustc --version
cargo --version
```

### Create the development environment

From the repository root, synchronize the locked Python environment and install
the development dependencies:

```bash
uv sync --dev
```

The root `pyproject.toml` uses Maturin as its build backend. The Rust manifest
is `rust/_native/Cargo.toml`, and the compiled extension is packaged as
`pyroads._native`.

### Run tests and quality checks

Run the complete Python test suite:

```bash
uv run pytest
```

Run a focused test file or test function while iterating:

```bash
uv run pytest test/test_interval_merge.py
uv run pytest test/test_interval_merge.py::test_interval_merge
```

Run the configured static checks:

```bash
uv run ruff check src
uv run pyright src
```

The Rust crate can be checked independently:

```bash
cargo fmt --manifest-path rust/_native/Cargo.toml -- --check
cargo check --manifest-path rust/_native/Cargo.toml
cargo test --release --manifest-path rust/_native/Cargo.toml
```

### Build and inspect distribution artifacts

Build the wheel and source distribution into a temporary directory:

```bash
rm -rf /tmp/pyroads-dist
uv build --out-dir /tmp/pyroads-dist
```

The wheel should be tagged `cp310-abi3` and contain the extension as
`pyroads/_native.abi3.so` on Linux or `pyroads/_native.pyd` on Windows. The source distribution should contain
`rust/_native/Cargo.toml` and `rust/_native/src/lib.rs`.

Inspect the artifacts from the command line:

```bash
find /tmp/pyroads-dist -maxdepth 1 -type f -printf '%f\n'
unzip -Z1 /tmp/pyroads-dist/pyroads-*.whl | grep -E 'pyroads/_native|\.so$|\.pyd$'
tar -tzf /tmp/pyroads-dist/pyroads-*.tar.gz | grep 'rust/_native/'
```

Test a built wheel in an isolated environment before distributing it:

```bash
rm -rf /tmp/pyroads-wheel-venv
uv venv /tmp/pyroads-wheel-venv
uv pip install --python /tmp/pyroads-wheel-venv/bin/python /tmp/pyroads-dist/pyroads-*.whl
/tmp/pyroads-wheel-venv/bin/python -c \
	"import numpy as np; from pyroads import _native; print(_native.cumulative_p(np.array([1., 2., 3.])))"
```

On Windows, replace the virtual environment Python path with
`/tmp/pyroads-wheel-venv/Scripts/python.exe` or the equivalent local path.

### Native backend behavior

The Python modules import `pyroads._native` when available. If the extension
cannot be imported, the existing Numba/Python implementations remain usable
and emit a one-time `RuntimeWarning`. No environment variable is needed to
select the backend.

For local Rust work, build the extension in release mode through the root
package configuration:

```bash
uv build --out-dir /tmp/pyroads-dist
```

For a quick Rust-only compile check, use Cargo instead of producing a wheel:

```bash
cargo check --manifest-path rust/_native/Cargo.toml
```

Do not commit locally generated `.so`, `.pyd`, `target/`, virtual-environment,
or cache files. They are ignored by the repository. Native binaries are
platform-specific; one `cp310-abi3` wheel per supported platform serves
the tested regular CPython versions.

### Command-line interface and benchmarks

The package currently has no dedicated `pyroads` console command. The
supported command-line developer tools are the repository scripts and standard
Python tooling.

Time and peak memory of every public workload, each in a fresh process, for
pandas, Polars, `object` and `category` inputs, at full size and small:

```bash
uv run python benchmarks/run.py --kinds pandas object category polars --import-time
uv run python benchmarks/run.py --scale 0.0005 --kinds pandas object category polars
uv run python benchmarks/run.py --save after.json --compare before.json
uv run python benchmarks/run.py --only split_single split_skew interval_dense get_segments_max xsec_normalised shs
uv run python benchmarks/run.py --threads 2 --only merge_wide merge_concurrent
```

Compare runs from the same machine only; `benchmarks/baseline-0.9.1.json`
records 0.9.1 on the machine that wrote it. CI runs the harness as an
advisory job and uploads the results.

Alternate the two release builds on the same idle host with the same
dependencies and thread settings. Compare medians and spreads, not the
fastest call. `peak_mib` is the extra resident memory of a **warm** call;
zero can mean allocator reuse. The JSON also reports cold peak and increase,
retained RSS after releasing the output, and logical output bytes. Cases
with different row counts are not comparable.

For allocation diagnostics, build locally with `--features alloc-stats`
and run `benchmarks/run.py --allocations --save allocations.json` directly
with the environment's Python. The separate traced call reports Python
allocations and the extension's Rust heap peak above live allocations,
not memory borrowed from the input engines. Rebuild without that feature
before timing. See [the harness](benchmarks/run.py) for the commands.

Compare pandas and Polars inputs for the same merge:

```bash
uv run --extra polars python examples/merge/benchmark_backends.py --roads 2000
```

A smaller run of this comparison executes in the test suite and fails if the
Polars path is more than 1.5 times slower than pandas.

For notebooks, start Jupyter through the locked environment:

```bash
uv run --with jupyterlab jupyter lab
```

### Pull requests and CI

The workflow at `.github/workflows/ci.yml` runs Python tests and static checks,
builds platform wheels containing the Rust extension, and builds a source
distribution. Changes to Python dispatch code should be checked in both a
machine with the native extension available and a fallback environment where
`pyroads._native` cannot be imported.

Before opening a pull request, run:

```bash
uv sync --dev
uv run pytest
uv run ruff check src
uv run pyright src
cargo fmt --manifest-path rust/_native/Cargo.toml -- --check
cargo check --manifest-path rust/_native/Cargo.toml
uv build --out-dir /tmp/pyroads-dist
```

## Acknowledgements

The original `pyroads` package was created by Shaan Ciantar. Nicholas Archer
wrote most of the functionality in the former `merge-segments`,
`homogeneous-segmentation`, and `segmenter` packages.

Dagmawi Tadesse consolidated these packages into the `pyroads` repository,
preserving their public APIs for backward compatibility, and delivered
performance improvements through NumPy vectorisation, Numba JIT compilation,
and a Rust extension (PyO3 and Rayon). As of 0.10.0 the Rust extension is
required; there is no Numba fallback.

## Disclaimer

This software is made available as an open-source project by Main Roads
Western Australia.

The software is provided for general use and research purposes. Users are
responsible for validating the suitability of the software for their own
applications.

Main Roads Western Australia does not accept responsibility for decisions,
analyses, asset management outcomes, or other results produced using this
software.