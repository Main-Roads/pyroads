"""Write the golden outputs for ``cases.CASES`` from the installed pyroads.

Run only from a checkout of the reference version (0.9.1):

    uv run python -m test.golden.generate      # from the repository root
"""

from __future__ import annotations

from pathlib import Path

from .store import save
from .cases import CASES


def main() -> None:
    directory = Path(__file__).with_name("data")
    directory.mkdir(exist_ok=True)
    for case in CASES:
        result = case.call(**case.inputs())
        save(directory / case.name, result)
        print(f"wrote {case.name}")


if __name__ == "__main__":
    main()
