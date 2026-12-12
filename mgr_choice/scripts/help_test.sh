#!/usr/bin/env bash
# Run all project tests on the pinned CLM client (an allocated CPU node is sufficient).
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$root"
case "$(hostname -s)" in login*) echo 'Run this command in a CPU allocation, or use help_suite.sh submit (includes tests).' >&2; exit 2;; esac
python_bin="${CLM_CLIENT_PYTHON:-$root/envs/clm/.venv/bin/python}"
include_bcp=true
while [[ $# -gt 0 ]]; do
    case "$1" in
        --runtime) python_bin=${2:?missing runtime}; shift 2 ;;
        --clm-only) include_bcp=false; shift ;;
        *) echo 'Usage: scripts/help_test.sh [--runtime /path/to/clm/python] [--clm-only]' >&2; exit 2 ;;
    esac
done
bcp_python="${BCP_PYTHON:-$root/envs/bcp/.venv/bin/python}"
if [[ $include_bcp == true && ! -x $bcp_python ]]; then
    echo 'Missing locked BCP runtime. Run uv sync --locked --python 3.12 --project envs/bcp first.' >&2
    exit 2
fi
export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
export LITELLM_LOCAL_MODEL_COST_MAP=True
export PYTHONDONTWRITEBYTECODE=1
"$python_bin" -m ctxmgr.harness.clm_upstream check
"$python_bin" - <<'PY'
import importlib.metadata
import unittest
from pathlib import Path
for pkg in ("litellm","openai","tiktoken","clm","contextbench"):
    print(pkg, importlib.metadata.version(pkg), flush=True)
suite = unittest.defaultTestLoader.discover(str(Path("tests").resolve()))
result = unittest.TextTestRunner(verbosity=2).run(suite)
if result.skipped:
    for test, reason in result.skipped:
        print(f"SKIPPED {test}: {reason}")
# All packaged CLM integration cases must be collected and run in this environment.
raise SystemExit(0 if result.testsRun and result.wasSuccessful() and not result.skipped else 1)
PY

if [[ $include_bcp == true ]]; then
    "$bcp_python" "$root/scripts/bcp_retrieval_smoke.py"
fi
