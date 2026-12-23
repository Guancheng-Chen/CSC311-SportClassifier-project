"""
模型二：随机森林 / 梯度提升树

    python -m models.tree_ensemble.train --search
    python -m models.tree_ensemble.train --export

导出时把每棵树的结构拍平成数组，pred.py 用纯 numpy 遍历。
⚠️ 树的数量和深度直接决定参数文件大小，注意 10MB 上限。
"""

import argparse
import itertools
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src import cv, dataset, features, metrics
from src.bundle import save_bundle
from src.experiment_log import log

WHO = "Peter Luo"   # 跑实验的人，记进 experiments.csv

GRID = {
    "n_estimators": [100, 300],          # 树越多文件越大，先看效果再加
    "max_depth": [None, 8, 16],
    "min_samples_leaf": [1, 3, 10],      # 小数据集上这个比 max_depth 更管用
    "max_features": ["sqrt", 0.3],
    "class_weight": [None, "balanced"],
}
N_FOLDS = 5


def make_model(cfg, seed=311):
    return RandomForestClassifier(random_state=seed, n_jobs=-1, **cfg)


def cv_score(folds, cfg, seed=311):
    """按 id 分组的 K 折交叉验证（见 src/cv.py）。"""
    scores = []
    for Xtr, ytr, Xva, yva in folds:
        m = make_model(cfg, seed).fit(Xtr, ytr)
        scores.append(metrics.macro_f1(yva, m.predict(Xva), len(features.CLASSES)))
    return float(np.mean(scores)), float(np.std(scores))


def search():
    folds = cv.cv_folds(dataset.load_split("train"), N_FOLDS)
    keys = list(GRID)
    best = None
    for combo in itertools.product(*[GRID[k] for k in keys]):
        cfg = dict(zip(keys, combo))
        mean, std = cv_score(folds, cfg)
        print(f"{json.dumps(cfg, sort_keys=True)}  macro-F1 = {mean:.4f} ± {std:.4f}")
        log(who=WHO, model="forest", config=cfg, split=f"cv{N_FOLDS}",
            metrics={"macro_f1": mean}, notes=f"std={std:.4f}")
        if best is None or mean > best[1]:
            best = (cfg, mean)
    print(f"\n最优：{best[0]}  macro-F1 = {best[1]:.4f}")
    return best[0]


def flatten_forest(clf):
    """把 sklearn 的森林拍平成几个大数组，供纯 numpy 遍历。

    每棵树用 sklearn 的 tree_ 结构：
        children_left / children_right : 子节点下标，-1 表示叶子
        feature / threshold            : 内部节点的判断条件
        value                          : 叶子上的类别分布
    所有树首尾相接存进一个长数组，用 offsets 标出每棵树的起点。
    """
    cl, cr, feat, thr, val, offsets = [], [], [], [], [], [0]
    for est in clf.estimators_:
        t = est.tree_
        cl += list(t.children_left)
        cr += list(t.children_right)
        feat += list(t.feature)
        thr += list(t.threshold)
        # value 形状 (n_nodes, 1, n_classes) → 归一化成概率
        v = t.value.reshape(t.node_count, -1)
        v = v / np.maximum(v.sum(axis=1, keepdims=True), 1e-12)
        val.append(v)
        offsets.append(offsets[-1] + t.node_count)
    return {
        "children_left": np.array(cl, dtype=np.int32),
        "children_right": np.array(cr, dtype=np.int32),
        "feature": np.array(feat, dtype=np.int32),
        "threshold": np.array(thr, dtype=np.float32),
        "value": np.vstack(val).astype(np.float32),
        "tree_offsets": np.array(offsets, dtype=np.int32),
    }


def export(cfg, out="params/final_model.npz"):
    X, y, params = dataset.load_xy("train")
    Xv, yv = dataset.load_xy("valid", params)
    m = make_model(cfg).fit(X, y)
    s = metrics.summary(yv, m.predict(Xv), len(features.CLASSES), features.CLASSES)
    print(metrics.pretty(s, features.CLASSES))
    log(who=WHO, model="forest", config=cfg, split="valid", metrics=s, notes="holdout")
    save_bundle(out, "forest", params, arrays=flatten_forest(m), extra={"config": cfg})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--config", type=str, default=None)
    a = ap.parse_args()
    cfg = json.loads(a.config) if a.config else None
    if a.search or cfg is None:
        cfg = search()
    if a.export:
        export(cfg)
