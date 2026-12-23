"""
模型一：多项逻辑回归（softmax regression）

    python -m models.logreg.train --search        # 超参搜索
    python -m models.logreg.train --export        # 用最优超参训练并导出参数

与数据清洗彻底解耦：本文件不含任何清洗/编码逻辑，只从 src.dataset 拿现成的 X, y。
要改特征 → 去 src/features.py 改，本文件一个字都不用动。
"""

import argparse
import itertools
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from src import cv, dataset, features, metrics
from src.bundle import save_bundle
from src.experiment_log import log

WHO = "Peter Luo"   # 跑实验的人，记进 experiments.csv

# ---- 超参搜索空间（Methodology 评分点：列出范围与搜索策略）----------------
GRID = {
    "C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],   # 正则化强度的倒数
    "penalty": ["l2"],                              # TODO: 特征稀疏时试试 l1 + saga
    "class_weight": [None, "balanced"],             # 类别不平衡时的应对
}
N_FOLDS = 5


def make_model(cfg, seed=311):
    return LogisticRegression(
        C=cfg["C"],
        penalty=cfg["penalty"],
        class_weight=cfg["class_weight"],
        solver="lbfgs" if cfg["penalty"] == "l2" else "saga",
        max_iter=2000,
        # 不传 multi_class：sklearn 1.5 起已弃用、1.8 已删除；三分类时 lbfgs/saga 默认就是 multinomial
        random_state=seed,
    )


def cv_score(folds, cfg, seed=311):
    """按 id 分组的 K 折交叉验证（见 src/cv.py）。只用训练集，绝不碰 test。"""
    scores = []
    for Xtr, ytr, Xva, yva in folds:
        m = make_model(cfg, seed).fit(Xtr, ytr)
        pred = m.predict(Xva)
        scores.append(metrics.macro_f1(yva, pred, len(features.CLASSES)))
    return float(np.mean(scores)), float(np.std(scores))


def search():
    folds = cv.cv_folds(dataset.load_split("train"), N_FOLDS)
    keys = list(GRID)
    best = None
    for combo in itertools.product(*[GRID[k] for k in keys]):
        cfg = dict(zip(keys, combo))
        mean, std = cv_score(folds, cfg)
        print(f"{json.dumps(cfg, sort_keys=True)}  macro-F1 = {mean:.4f} ± {std:.4f}")
        log(who=WHO, model="logreg", config=cfg, split=f"cv{N_FOLDS}",
            metrics={"macro_f1": mean}, notes=f"std={std:.4f}")
        if best is None or mean > best[1]:
            best = (cfg, mean)
    print(f"\n最优：{best[0]}  macro-F1 = {best[1]:.4f}")
    return best[0]


def evaluate_on_valid(cfg):
    """在留出的验证集上再看一次 —— 交叉验证之外的独立确认。"""
    X, y, params = dataset.load_xy("train")
    Xv, yv = dataset.load_xy("valid", params)
    m = make_model(cfg).fit(X, y)
    s = metrics.summary(yv, m.predict(Xv), len(features.CLASSES), features.CLASSES)
    print(metrics.pretty(s, features.CLASSES))
    log(who=WHO, model="logreg", config=cfg, split="valid", metrics=s,
        notes="holdout 验证")
    return m, params


def export(cfg, out="params/final_model.npz"):
    """导出成纯 numpy 能用的权重。softmax 推理只要 W 和 b。"""
    m, params = evaluate_on_valid(cfg)
    save_bundle(out, "logreg", params,
                arrays={"W": m.coef_.astype(np.float32),      # (n_classes, n_features)
                        "b": m.intercept_.astype(np.float32)},
                extra={"config": cfg})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--config", type=str, default=None, help="JSON，跳过搜索直接用")
    a = ap.parse_args()

    cfg = json.loads(a.config) if a.config else None
    if a.search or cfg is None:
        cfg = search()
    if a.export:
        export(cfg)
