# SPDX-FileCopyrightText: 2026 zacharyvmm <58368863+zacharyvmm@users.noreply.github.com>
#
# SPDX-License-Identifier: EPL-2.0

import subprocess
import sys

# pyfinery/__init__.py imports http itself, so the script makes a bare package to verify that
# pyfinery._results imports without loading pyfinery.http, and pyfinery.graph then loads cleanly
# without hitting the old circular-import order constraint.
SCRIPT = """
import importlib.util
import sys
import types

package = types.ModuleType("pyfinery")
package.__path__ = importlib.util.find_spec("pyfinery").submodule_search_locations
sys.modules["pyfinery"] = package

import pyfinery._results

assert "pyfinery.http" not in sys.modules, "pyfinery._results imported pyfinery.http"

import pyfinery.graph
"""


def test_results_import_without_http_and_graph_imports_after():
    finished = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=False
    )
    assert finished.returncode == 0, finished.stderr
