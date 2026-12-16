#!/usr/bin/env bash
# Current TabPFN package (tabpfn 9.1.0: TabPFN v2, 2.5, 2.6, 3, 3.5, 3.5-fast) in its own virtual environment
# (curenv/), so that the main environment and the first-generation venv (setup_tabpfn_v1.sh) stay unchanged.
#   v2           Prior Labs License (Apache 2.0 with attribution); downloaded without an account
#   v2.5 ... v3.5  non-commercial licences; the download needs a one-time licence acceptance at
#                https://ux.priorlabs.ai and the API key in the environment variable TABPFN_TOKEN
#                (in GitHub Actions: a repository secret of that name)
set -e
ROOT=$(cd "$(dirname "$0")" && pwd)
python3 -m venv "$ROOT/curenv"
"$ROOT/curenv/bin/pip" install --quiet --upgrade pip
"$ROOT/curenv/bin/pip" install --quiet torch --index-url https://download.pytorch.org/whl/cpu
"$ROOT/curenv/bin/pip" install --quiet -r "$ROOT/requirements.txt" "tabpfn==9.1.0"
"$ROOT/curenv/bin/python" -c "import tabpfn, sklearn, torch; print('tabpfn', tabpfn.__version__, '| scikit-learn', sklearn.__version__, '| torch', torch.__version__)"
