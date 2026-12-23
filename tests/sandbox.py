"""
Test sandbox: every test runs in a temporary folder and never touches the real data/ and params/.

    with sandbox() as box:
        dataset.load_xy("train")          # reads the fake data in box.data_dir
        pred.predict_all(box.valid_csv)   # reads the parameters in box.params_path

On entry: write a fake survey, split it by id, and point the paths of split_data, dataset and
pred, and the schema of features, at the sandbox.
On exit: restore everything, delete the temporary folder, and check that no file under the real
data/ and params/ changed.
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import pred
from src import dataset, features, split_data
from tests.make_fake_data import SCHEMA, make_fake_survey

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTECTED = [os.path.join(REPO, "data"), os.path.join(REPO, "params")]


def _snapshot():
    """(size, modification time) of every file under the real data/ and params/."""
    snap = {}
    for root in PROTECTED:
        for dirpath, _, files in os.walk(root):
            for f in files:
                p = os.path.join(dirpath, f)
                st = os.stat(p)
                snap[p] = (st.st_size, st.st_mtime_ns)
    return snap


@contextlib.contextmanager
def sandbox(n_students=150, seed=0):
    before = _snapshot()
    tmp = tempfile.mkdtemp(prefix="csc311_test_")
    data_dir = os.path.join(tmp, "data")
    params_path = os.path.join(tmp, "params", "final_model.npz")
    os.makedirs(data_dir)
    os.makedirs(os.path.dirname(params_path))
    raw_csv = os.path.join(data_dir, "fake_raw.csv")
    make_fake_survey(raw_csv, n_students, seed)

    saved_schema = {k: getattr(features, k) for k in SCHEMA}
    saved_paths = (split_data.OUT_DIR, dataset.DATA_DIR, pred.PARAMS_PATH)
    saved_argv = sys.argv
    try:
        for k, v in SCHEMA.items():
            setattr(features, k, v)
        split_data.OUT_DIR = data_dir
        dataset.DATA_DIR = data_dir
        pred.PARAMS_PATH = params_path
        pred._CACHE.clear()

        # split inside the sandbox (the new folder has no test.csv, so no --force-resplit is needed)
        sys.argv = ["split_data", raw_csv]
        with contextlib.redirect_stdout(io.StringIO()):
            split_data.main()
        sys.argv = saved_argv

        yield SimpleNamespace(root=tmp, data_dir=data_dir, raw_csv=raw_csv,
                              valid_csv=os.path.join(data_dir, "valid.csv"),
                              params_path=params_path)
    finally:
        sys.argv = saved_argv
        for k, v in saved_schema.items():
            setattr(features, k, v)
        split_data.OUT_DIR, dataset.DATA_DIR, pred.PARAMS_PATH = saved_paths
        pred._CACHE.clear()
        shutil.rmtree(tmp, ignore_errors=True)

    after = _snapshot()
    changed = sorted(p for p in before.keys() | after.keys()
                     if before.get(p) != after.get(p))
    assert not changed, ("a test changed the real data/ or params/:\n  "
                         + "\n  ".join(changed[:10]))
