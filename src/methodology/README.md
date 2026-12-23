# Planned Methodology

**一个模板小问一个 notebook**，编号用 report template 附录 *Guiding Questions for Methodology* 的原题号：
`m3a_*.ipynb` 就是 Methodology 引导题 **M3(a)**。proposal 里用 `[M3(a)]` 标注引用；proposal 的写法和 Data Exploration 一样，每个选择都是 Decision / Choice / Alternatives / Rationale。
所有 Methodology 的实验都放在这个文件夹（Data Exploration 的在 `src/data_exploration/`）。
Methodology 的 notebook **只读 `data/train.csv`**。valid 只在 `src/results/r1_validation_comparison.ipynb` 里用了一次（比较调好的模型），test 只在 `src/results/r3_test_estimate.ipynb` 里用了一次（最终模型的单一估计）。

| 标注 | notebook | 模板小问 / 内容 | 关键结果 |
|---|---|---|---|
| `[M1(b)]` | `m1b_model_screening.ipynb` | 10 个候选模型 × 文本 / 多选 / 数值 / 全部特征（单次 5 折，小网格） | 全部特征：GB 0.918、linear SVM 0.916、softmax 0.915 |
| `[M1(b)]` | `m1b_mixed_naive_bayes.ipynb` | 组合版 NB：文本多项式 + 0/1 特征伯努利 + 数值高斯（5 折 × 3，调 α 和方差下限） | 0.911 ± 0.034，和 softmax 打平；两者有 6.4% 的行答案不同 |
| `[M3(a)]` | `m3a_cv_design.ipynb` | 交叉验证用几折：5 折 / 10 折 / 5 折 × 3，各换 10 种切法 | 5 折 × 3 最稳（波动 ±0.0022），选出的最优 C 也最稳 |
| `[M4(a)]` | `m4a_validation_curves.ipynb` | 验证曲线：softmax 的 C、naive Bayes 的 α、GB 的树深 / 学习率 / 叶子大小（5 折 × 3，一个标准误规则）；图存到 `docs/figs/validation_curves.png` | 最优值都在范围内部；GB 学习率一开始落在边界，往外扩到 0.01 后确认（M4(b) 的实例） |
| `[M7]` | `m7_stacking_pilot.ipynb` | 按特征类型分组的 stacking / soft voting vs 单个模型（5 折 × 3，上层模型用折外概率训练） | 集成比 softmax(全部特征) 高 0.002–0.010，小于 ±0.02 的波动 |
| `[M5(a)]` | `m5a_full_grid_search.ipynb` | 三个核心家族各自完整网格搜索（同样的 15 折，一个标准误规则，训练折去掉 7 行全空回答）；最优值落在边缘就扩网格（m 到 10，boosting 深度到 6、学习率到 1.0、叶子到 100，NB α 到 100，轮数上限 500→5000） | 选中：softmax C=1、m=7 0.909；NB α=1 0.905；GB 深度 1、学习率 0.01、叶子 5 0.904。差距都在两个标准误内 |
| `[M5(b)]` | `m5b_tuned_ensemble.ipynb` | 每个特征组按同样网格选基础模型，再比 soft voting / stacking（C 0.1–1000），和最好的单模型逐折配对比较 | 基础模型：文本 softmax、多选 softmax、数值 GB；stacking C=1 0.915，比 softmax 多 0.006（SE 0.004）→ 作为候选保留 |
| `[R1]` | `../results/r1_validation_comparison.ipynb` | 四个候选在 valid 上**只评估一次**；规则（读 valid 之前定）：以 CV 最好的为参照，别的只有 valid 领先超过一个标准误（按学生配对）才替换；错误分析 | 最终模型：**stacking 集成**（valid 0.924）；GB 0.932 但领先 0.008 < SE 0.013；softmax、NB 0.902。10 个错误里 6 个误判成 Baseball |

**调参共用代码 `tuning.py`**（m5a、m5b 用）：特征直接来自 `src/features.py`（和 `pred.py` 同一份，和 `common.fold_features` 列相同、顺序不同），15 折和 `make_folds(5, 3)` 完全一样；网格、组合版 NB、一个标准误规则、stacking 的折外概率都在这里。测试：`python -m tests.test_tuning`。

**共用设置 `common.py`**：在 `src/data_exploration/common.py` 之上加了
`fold_features(tr, va)`（某一折的四组特征，参数只用训练折拟合）和 `make_folds(n_folds, repeats, seed)`（按 id 分组的重复 K 折）。

**跑法**：kernel 选 **csc311-project (Python 3.11)**，每个 notebook 都能单独从头跑。
