"""
Stress-test the built single-file pred.py on unusual input CSVs, as a TA-written test set may contain.

    python -m tests.test_pred_edge_cases            # any Python with numpy and pandas will do

The course gives no example test file, only its format: "the same columns as the training file
csc311_project_training_202609.csv, except that it may not have the label column". Each case below
starts from validation rows in that format and changes one thing; the header cases check that
clean.py still finds every question when the headers differ in case, punctuation, wording or names. For every case pred.py must not
fail and must return one of "Baseball" / "Basketball" / "Soccer" per row. Where the change only
affects spelling, case or layout, the predictions must also equal those on the unchanged rows.
Reads data/valid.csv; writes only to a temporary folder.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_pred  # noqa: E402

CLASSES = {"Baseball", "Basketball", "Soccer"}


def columns(df):
    """Short handles for the 12 question columns, in file order."""
    q = [c for c in df.columns if c not in ("id", "label")]
    return dict(zip(["ease", "strategy", "injury", "brilliance", "where", "season", "music",
                     "food", "colour", "song", "feeling", "price"], q))


def weird_answers(base):
    """Every question gets answers that never occur in the training data."""
    df = base.iloc[:12].copy().reset_index(drop=True)
    c = columns(df)
    values = {
        "ease": ["7/10", "seven", "", "100", "-3", "about 5", "5.5", " 8 ", "10/10", "n/a", "0", "3-4"],
        "strategy": ["AGREE", "strongly agree ", "Neutral.", "", "n/a", "Somewhat agree", "agree", "Disagree",
                     "STRONGLY DISAGREE", "yes", "5", "Strongly Agree"],
        "where": ["Moon base", "", "Indoor facility, Outdoor public space", "INDOOR FACILITY",
                  "Indoor facility,Outdoor public space,School or university facility,Community recreation facility,"
                  "Private sports facility,At home or nearby", "beach", "Indoor facility;Outdoor public space",
                  "n/a", "Outdoor public space", "  ", "Indoor facility,", ","],
        "food": ["\U0001f642\U0001f642", "\u5564\u9152 and \U0001f37a", "hot dog " * 300, "12345", "", "N/A", "Pizza!!!", "?", "nachos, popcorn",
                 "none", "beer", "a" * 50],
        "price": ["$1,000,000", "free", "0", "a lot", "€50", "50-", "1e5", "twenty bucks", "-20", "", "$$$", "100 CAD"],
    }
    for k, vals in values.items():
        df[c[k]] = vals
    return df


# Plausible rewordings of six questions, as a test file written by someone else might have them
REWORDED = {
    "ease": "How easy do you think it would be for someone with no experience to start playing this sport? Rate it from 0 to 10.",
    "strategy": "Success in this sport depends on strategy and planning",
    "where": "Where would you play this sport?",
    "colour": "What color do you associate with this sport?",
    "song": "What song do you associate with this sport?",
    "price": "How much would you pay for a decent seat at a professional game of this sport?",
}


def run(pred_dir, csvs):
    """predict_all on each CSV in a fresh process whose folder holds only pred.py."""
    code = ("import json, sys\nsys.path.insert(0, '.')\nfrom pred import predict_all\nout = {}\n"
            "for p in sys.argv[1:]:\n"
            "    try:\n        out[p] = predict_all(p)\n"
            "    except Exception as e:\n        out[p] = f'ERROR {type(e).__name__}: {e}'\n"
            "print(json.dumps(out))")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    res = subprocess.run([sys.executable, "-I", "-c", code, *csvs], cwd=pred_dir, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout.strip().splitlines()[-1])


def main():
    tmp = Path(tempfile.mkdtemp(prefix="csc311_edge_"))
    try:
        build_pred.build(tmp / "sub" / "pred.py")
        base = pd.read_csv(ROOT / "data" / "valid.csv")
        c = columns(base)
        cases, same_as_base = {}, set()

        def add(name, frame, same=False, **to_csv):
            path = str(tmp / f"{name}.csv")
            frame.to_csv(path, index=False, **to_csv)
            cases[name] = (path, len(frame))
            if same:
                same_as_base.add(name)

        add("unchanged", base)
        add("weird_answers", weird_answers(base))
        add("no_id_column", base.drop(columns=["id"]), same=True)
        add("no_label_column", base.drop(columns=["label"]), same=True)
        add("official_format", base.drop(columns=["id", "label"]), same=True)   # Piazza @254: no id, no label
        add("label_lower_case", base.assign(label=base["label"].str.lower()), same=True)
        add("extra_column", base.assign(timestamp="2026-11-22"), same=True)
        add("reversed_columns", base[list(base.columns[::-1])], same=True)
        add("upper_case_answers", base.assign(**{c["strategy"]: base[c["strategy"]].str.upper(),
                                                 c["colour"]: base[c["colour"]].str.upper()}), same=True)
        add("header_whitespace", base.rename(columns={c["food"]: "  " + c["food"].replace(" ", "\n ", 1) + "  "}), same=True)
        add("utf8_bom", base, same=True, encoding="utf-8-sig")
        add("lowercase_headers", base.rename(columns=str.lower), same=True)
        add("headers_no_punctuation", base.rename(columns=lambda h: h.rstrip("?.")), same=True)
        add("reworded_headers", base.rename(columns={c[k]: v for k, v in REWORDED.items()}), same=True)
        add("numbered_headers", base.rename(columns={q: f"Q{i}" for i, q in enumerate(c.values(), 1)}), same=True)
        add("half_the_questions", base.drop(columns=list(c.values())[6:]))
        add("one_row", base.iloc[[0]])
        add("all_answers_empty", base.assign(**{v: pd.Series([None] * len(base), dtype=object) for v in c.values()}))
        add("header_only", base.iloc[0:0])

        out = run(tmp / "sub", [p for p, _ in cases.values()])
        reference = out[cases["unchanged"][0]]
        failed = []
        for name, (path, n) in cases.items():
            got = out[path]
            if isinstance(got, str):
                failed.append(f"{name}: {got}")
                print(f"FAIL {name:20s} {got[:90]}")
                continue
            ok = type(got) is list and len(got) == n and set(got) <= CLASSES
            if name in same_as_base:
                ok = ok and got == reference
            print(f"{'ok  ' if ok else 'FAIL'} {name:20s} {n:3d} rows -> {len(got):3d} predictions"
                  + ("  (same as unchanged)" if name in same_as_base and got == reference else ""))
            if not ok:
                failed.append(name)
        assert not failed, failed
        print(f"\nAll {len(cases)} cases passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
