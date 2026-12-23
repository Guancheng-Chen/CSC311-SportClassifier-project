# 模型二训练方案：随机森林 / 梯度提升树

> 实验执行：Peter Luo　　训练代码：Guancheng Chen　　状态：未开始

## 1. 为什么选这个模型家族〔0.5 分〕

- **能自动捕捉特征之间的交互。** 线性模型只能对每个特征单独加权，而问卷数据里"价格高 **且** 提到 rice"这类组合往往才是判别信号。树模型天然表达这种交互，不需要手工造交叉特征。
- **对量纲和单调变换不敏感。** 阈值划分只关心排序，所以数值列有没有标准化、有没有长尾都无所谓，与逻辑回归形成互补。
- **对异常值稳健。** 问卷数据必然有人乱填，树模型的分裂点不会被极端值拖走，而线性模型会。
- **与模型一、模型三形成真正的对比。** 三个模型家族分别是线性、非参数集成、神经网络，覆盖了不同的假设空间，这正是评分细则想看到的。

⚠️ **体积风险：** 树的数量 × 深度直接决定参数文件大小。300 棵深度不限的树在几千维特征上很容易超过 10MB。每次导出后看 `save_bundle` 打印的体积，超过 9MB 就减树或限深。

## 2. 训练设置与正则化〔0.5 分〕

树模型没有"优化器"，它的训练设置就是**生长策略与剪枝**，报告里要这样写：

| 项目 | 取值 | 作用 |
|---|---|---|
| 分裂准则 | gini | 与 entropy 差别通常很小，固定一个即可，省下搜索预算 |
| `min_samples_leaf` | 搜索 1 / 3 / 10 | **本模型最主要的正则化手段**。叶子太小 = 记住个别样本 |
| `max_depth` | 搜索 None / 8 / 16 | 与 `min_samples_leaf` 一起限制复杂度 |
| `max_features` | 搜索 sqrt / 0.3 | 每次分裂只看部分特征，降低树之间的相关性 —— 随机森林降方差的核心 |
| `n_estimators` | 100 / 300 | 树越多方差越小，但收益递减且文件线性增大 |
| `class_weight` | None / balanced | 同模型一 |
| bootstrap | True（默认） | 袋外样本可另作参考 |

**不使用 early stopping**（随机森林不会因为树多而过拟合，只会收益递减）；若改用梯度提升，则必须加 early stopping，并在报告中说明改动。

## 3. 数据划分〔0.5 分〕

与模型一完全一致：seed=311、按学生 `id` 分组的 70/15/15 切分，超参搜索用 `train.csv` 上按 `id` 分组的 5 折 CV（`src/cv.py`，每折单独拟合特征参数），`valid.csv` 只用于最终横向比较，`test.csv` 封存。

> 三个模型必须用**同一份**划分，否则模型之间的分数没有可比性。这就是为什么切分统一由 `src/split_data.py` 做一次。

## 4. 超参搜索〔1.0 分〕

**搜索策略：分两阶段。**

*阶段一 —— 粗网格*，固定 `n_estimators=100`（先不追求极限性能，只找有希望的区域）：

| 超参 | 范围 |
|---|---|
| `max_depth` | None, 8, 16 |
| `min_samples_leaf` | 1, 3, 10 |
| `max_features` | "sqrt", 0.3 |
| `class_weight` | None, "balanced" |

组合数 = 3 × 3 × 2 × 2 = **36 组**，5 折 = 180 次训练。

*阶段二 —— 精调*：取阶段一最好的 3 组配置，把 `n_estimators` 提到 300 再比一次，同时记录参数文件体积。若提升不到 0.005 macro-F1，就保留 100 棵（体积优先）。

**为什么不用完全网格**：把 `n_estimators` 也放进网格会让组合数翻倍，而它几乎不与其他超参交互 —— 分两阶段是更省预算且同样合理的做法，报告里要这样解释。

**选择合理的证据：**
- 全部 36 组的 CV 均值 ± 标准差记入 `experiments.csv`
- 一张热力图：横轴 `min_samples_leaf`、纵轴 `max_depth`、颜色为 CV macro-F1
- 一张"树的数量 vs CV 分数 vs 文件体积"的双轴图，用来论证最终为什么选这个 `n_estimators`

> TODO: 跑完后填最优配置和 CV macro-F1。

## 5. 评价指标〔1.0 分〕

与模型一完全相同（accuracy / macro-F1 / balanced accuracy / 混淆矩阵），实现在 `src/metrics.py`。三个模型指标必须一致，否则无法横向比较。

额外产出：**特征重要度前 20**（`clf.feature_importances_` 配合 `params["feature_names"]`）。这不参与选型，但 Results 那节分析"模型靠什么做判断"时非常有说服力。

## 6. 导出与纯 numpy 推理

`flatten_forest()` 把每棵树的 `children_left / children_right / feature / threshold / value` 拍平成长数组，用 `tree_offsets` 标出每棵树的起点；`pred.py` 里的 `_proba_forest` 用一个 while 循环逐节点下降。

**已验证**：`tests/test_all_models.py` 证明纯 numpy 遍历与 sklearn 的 `predict` 输出完全一致。改动导出格式后必须重跑这个测试。

## 7. 运行方式

```bash
python -m models.tree_ensemble.train --search
python -m models.tree_ensemble.train --config '{...}' --export
```

## 8. 完成标准

- [ ] 阶段一 36 组跑完并记录
- [ ] 阶段二完成，`n_estimators` 的取舍有图表支撑
- [ ] 导出后参数文件 < 9MB
- [ ] `tests/test_all_models.py` 通过
- [ ] 特征重要度前 20 已导出
