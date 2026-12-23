"""
make_proposal_zip.py —— 生成 proposal 要交的代码包 code.zip（MarkUs 要求的文件名）

    python scripts/make_proposal_zip.py                     # 默认用 csc311-project 内核
    python scripts/make_proposal_zip.py --kernel python3

老师要求 proposal 时 "submit the code for your work"。这个脚本：
    1. 把要交的文件复制到一个临时文件夹（保持仓库里的目录结构）
    2. 在临时文件夹里把 src/data_exploration/ 和 src/methodology/ 的每个 notebook 从头跑一遍，
       保存运行结果（TA 打开就能看到输出和图，不用自己跑）
    3. 打成 dist/code.zip

数据（data/ 下的所有 CSV）一律不打包：notebook 运行时临时链接到仓库的 data/，打包时排除。
只打包 data/split_manifest.json（切分记录：种子、比例、行数、哈希，没有数据）。
仓库本身不会被改动：notebook 的运行结果只写在临时文件夹里。
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "code.zip"

# 要交的文件（相对仓库根目录）
INCLUDE = [
    "src/__init__.py", "src/clean.py", "src/features.py", "src/split_data.py",
    "src/dataset.py", "src/cv.py", "src/early_stopping.py",
    "src/data_exploration", "src/methodology",
    "data/split_manifest.json",
    "requirements.txt",
]
README = """# CSC311 Project Proposal — code

This archive contains the code behind every number and figure in our proposal.
Each notebook has been run from top to bottom and saved with its output.

- `src/data_exploration/q<question><part>_*.ipynb` answers guiding question Q<question>(<part>) of the
  Data Exploration (e.g. `q3b_*.ipynb` = Q3(b)); the proposal cites it with the tag [Q3(b)].
- `src/methodology/m<question><part>_*.ipynb` does the same for the Methodology guiding questions (tag [M3(a)]).
- Appendix D of the proposal lists every notebook, what it computes and the section that uses it.
- `src/data_exploration/common.py` and `src/methodology/common.py` hold the shared setup
  (loading the training split, the encoding rules decided during exploration, grouped cross-validation folds).
- `src/split_data.py` made the train/validation/test split (grouped by student id, 70/15/15, seed 311);
  `data/split_manifest.json` records the resulting row counts and SHA-256 digests.
- `src/early_stopping.py` stops gradient boosting and the MLP on a held-out share of the training
  fold's students, not of its rows, so no student's answers sit in both the fitting and the stopping data.

The data files are not included. To rerun the code:

1. Use Python 3.11 and install the packages in `requirements.txt`.
2. Put the course file `csc311_project_training_202609.csv` in `data/` and run
   `python -m src.split_data data/csc311_project_training_202609.csv`. The split is deterministic
   (seed 311), so it recreates our exact `train.csv`, `valid.csv` and `test.csv`: the
   `data/split_manifest.json` it writes is byte-identical to the submitted one (keep a copy to compare).
3. Run any notebook from top to bottom; each one runs on its own.
"""


def copy_tree(build):
    for rel in INCLUDE:
        src, dst = ROOT / rel, build / rel
        if src.is_dir():
            # 文件夹里的 README.md 是组内的中文说明，不打包；英文说明见 proposal 的 Appendix D
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints", "README.md"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    (build / "README.md").write_text(README, encoding="utf-8")


def run_notebooks(build, kernel):
    (build / "data").mkdir(exist_ok=True)
    for f in (ROOT / "data").iterdir():                      # 运行时需要数据：临时链接，打包时排除
        if f.suffix == ".csv":
            (build / "data" / f.name).symlink_to(f)
    (build / "docs" / "figs").mkdir(parents=True, exist_ok=True)   # 有的 notebook 会把图存到这里
    notebooks = sorted((build / "src" / "data_exploration").glob("*.ipynb")) + \
        sorted((build / "src" / "methodology").glob("*.ipynb"))
    failed = []
    for nb in notebooks:
        t0 = time.time()
        r = subprocess.run(["jupyter", "execute", "--inplace", f"--kernel_name={kernel}", "--timeout=3000", nb.name],
                           cwd=nb.parent, capture_output=True, text=True)
        status = "ok" if r.returncode == 0 else "FAILED"
        print(f"  {status:6s} {nb.relative_to(build)}  ({time.time() - t0:.0f}s)")
        if r.returncode != 0:
            failed.append((nb.name, r.stderr[-1500:]))
    return notebooks, failed


def write_zip(build):
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(build.rglob("*")):
            rel = p.relative_to(build)
            if p.is_dir() or p.is_symlink() or rel.parts[0] == "docs":   # 不打包数据和临时生成的图
                continue
            z.write(p, Path("proposal_code") / rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="csc311-project")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="proposal_code_") as tmp:
        build = Path(tmp)
        copy_tree(build)
        print("运行 notebook：")
        notebooks, failed = run_notebooks(build, args.kernel)
        if failed:
            for name, err in failed:
                print(f"\n=== {name} 运行失败 ===\n{err}")
            sys.exit("有 notebook 运行失败，没有生成 zip。")
        write_zip(build)
    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
    bad = [n for n in names if n.endswith(".csv")]
    assert not bad, f"zip 里混进了数据文件：{bad}"
    print(f"\n已生成 {OUT.relative_to(ROOT)}：{len(names)} 个文件，{len(notebooks)} 个 notebook（都带运行结果），"
          f"{OUT.stat().st_size / 1e6:.1f} MB；不含任何 CSV。")


if __name__ == "__main__":
    main()
