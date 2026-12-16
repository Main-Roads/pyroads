### Select and install a compatible wheel

Install `packaging` with `python -m pip install packaging` in a terminal
or `%pip install packaging` in a notebook cell. Then run the entire block
as one script or notebook cell. It checks your interpreter's wheel tags,
prints the selected release and filename, and installs that wheel.

Leave `release` as `"latest"` for the latest stable release. To pin a
published version, use `"tags/"` followed by its exact GitHub tag.
Set `polars = True` to include the optional Polars dependency.

```python
import json
import platform
import subprocess
import sys
from urllib.request import urlopen

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

release = "latest"
polars = False

api = "https://api.github.com/repos/Main-Roads/pyroads/releases"
with urlopen(f"{api}/{release}", timeout=30) as response:
    metadata = json.load(response)

supported = set(sys_tags())
for asset in metadata["assets"]:
    name = asset["name"]
    if not name.startswith("pyroads-") or not name.endswith(".whl"):
        continue
    if supported.intersection(parse_wheel_filename(name)[3]):
        package = "pyroads[polars]" if polars else "pyroads"
        requirement = f"{package}@{asset['browser_download_url']}"
        print(metadata["tag_name"], name, flush=True)
        break
else:
    raise RuntimeError(
        f"No compatible pyroads wheel for {metadata['tag_name']} on "
        f"{platform.system()} {platform.machine()}, "
        f"{platform.python_implementation()} {platform.python_version()}"
    )

if "get_ipython" in globals():
    get_ipython().run_line_magic("pip", f'install "{requirement}"')
else:
    subprocess.run([sys.executable, "-m", "pip", "install", requirement], check=True)
```

Restart the Jupyter kernel if pyroads was already imported. On Databricks,
run `dbutils.library.restartPython()` in a separate cell after installation.
Restarting clears the current Python variables.
