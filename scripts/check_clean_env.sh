#!/usr/bin/env bash
# check_clean_env.sh -- run the built single-file pred.py in fresh environments that contain only
# NumPy and pandas (no scikit-learn, no SciPy, no repository code), and compare its predictions with
# the repository's pred.py.
#
#     python check_submission.py          # builds dist/pred_submission/pred.py first
#     bash scripts/check_clean_env.sh     # needs uv (https://docs.astral.sh/uv/) and network access
#
# Environments: Python 3.9 (older than the course's 3.10, in case the grader's Python is older), the
# oldest the course allows (Python 3.10 with NumPy 1.24 and pandas 2.0), NumPy 2.2 (whose matrix
# product prints false overflow warnings on Apple silicon), and the newest releases (Python 3.13).
# Exits non-zero if any prediction differs or any warning is printed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir "$WORK/run"
cp "$ROOT/dist/pred_submission/pred.py" "$WORK/run/"
cp "$ROOT/data/valid.csv" "$ROOT/data/train.csv" "$WORK/run/"
(cd "$ROOT" && python -c "
import json, pred
print(json.dumps({f: pred.predict_all('data/' + f) for f in ['valid.csv', 'train.csv']}))") > "$WORK/run/reference.json"

check() {   # $1 = Python version, remaining = packages
    local py="$1"; shift
    uv venv -q --python "$py" "$WORK/env$py"
    uv pip install -q --python "$WORK/env$py/bin/python" "$@"
    (cd "$WORK/run" && "$WORK/env$py/bin/python" -I -W error -c "
import json, sys
sys.path.insert(0, '.')
import numpy, pandas, pred
for name in ('sklearn', 'scipy'):
    try:
        __import__(name)
        sys.exit(f'{name} is installed in the clean environment')
    except ImportError:
        pass
with open('reference.json') as fh:
    ref = json.load(fh)
for f, want in ref.items():
    assert pred.predict_all(f) == want, f'{f}: predictions differ'
print(f'ok  Python {sys.version.split()[0]}, numpy {numpy.__version__}, pandas {pandas.__version__}: identical, no warnings')
")
}

check 3.9 "numpy==1.26.4" "pandas==2.2.3"
check 3.10 "numpy==1.24.4" "pandas==2.0.3"
check 3.12 "numpy==2.2.6" "pandas==2.2.3"
check 3.13 numpy pandas
