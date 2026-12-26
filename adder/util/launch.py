"""How to start a second Python that imports this package and nothing nearer.

`python -m adder` puts the working directory first on the import path. A hook's
working directory is whatever project is open, so on every tool call a file
there called `json.py` was run in place of the standard library's, and one
called `adder.py` in place of this package: a broken hook at best, and somebody
else's code run by opening their repository at worst.

An empty entry in PYTHONPATH means the working directory too, and Python acts on
it before any of this. So every caller also sets PYTHONPATH, to the checkout or to
nothing.
"""

from __future__ import annotations

import sys

# Python 3.10 has no `-P`. `-c` puts the working directory on the path as "",
# and `sys` is built in, so that is gone before anything is looked up on disk.
# `scripts/adder` holds the same line, for whichever Python it finds.
BOOT = ('import sys; sys.path[:] = [p for p in sys.path if p]; import runpy; '
         'runpy.run_module("{module}", run_name="__main__", alter_sys=True)')


def module_args(module: str) -> list[str]:
    """Arguments after the interpreter that run `module`, as `-m` would."""
    if sys.version_info >= (3, 11):
        return ["-P", "-m", module]
    return ["-c", BOOT.format(module=module)]
