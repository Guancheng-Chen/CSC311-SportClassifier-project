# 模型一训练方案：多项逻辑回归（Softmax Regression）

> 实验执行：Peter Luo　　训练代码：Guancheng Chen　　状态：未开始
> 本文件的每一节都直接对应 Methodology 的一条评分点，写报告时按节抄。

## 1. 为什么选这个模型家族〔对应 0.5 分：states the three model families and why they suit this dataset〕

- **它是这个任务的合理下界。** 三分类、特征以 one-hot 和词袋为主、样本量只有几百到一两千，这正是线性模型表现不俗的场景；如果后面复杂模型赢不过它，说明复杂模型没调好，而不是线性模型不行。
- **权重可解释。** `W` 的每一行对应一个类别，每一列对应一个特征，直接能读出"提到 *rice* 这个词把样本推向 sushi"。Results 那节要求分析典型误分类，这里能给出最直接的证据。
- **参数文件极小。** 只有一个 `(3, n_features)` 的矩阵，10MB 限制完全不是问题。
- **纯 numpy 推理最简单。** `softmax(XW^T + b)` 一行，出错概率最低。

> TODO: 数据探索做完后，补一句关于本数据集的具体理由（例如"类别之间在词频空间上近似线性可分，见 notebook 图 3"）。

## 2. 训练设置与正则化〔对应 0.5 分：optimizer and training setup, including regularization or early stopping〕

| 项目 | 取值 | 理由 |
|---|---|---|
| 损失 | 多项交叉熵（multinomial，非 one-vs-rest） | 三类互斥，softmax 才是正确的概率模型 |
| 优化器 | L-BFGS（`penalty="l2"` 时）/ SAGA（`penalty="l1"` 时） | 小数据集上 L-BFGS 收敛快且无需调学习率 |
| 最大迭代 | 2000 | 保证收敛；若仍报 ConvergenceWarning 再加 |
| 正则化 | L2，强度由 `C` 控制（`C` 越小惩罚越强） | 词袋特征维度高于样本数，不加正则必过拟合 |
| 类别不平衡 | 比较 `class_weight=None` 与 `"balanced"` | 见数据探索的类别分布；若三类接近均衡则 None 即可 |
| 特征缩放 | 已在 `features.py` 里做标准化 | L2 惩罚对量纲敏感，不缩放等于对不同特征施加不同强度的惩罚 |

**这里不用 early stopping**，因为 L-BFGS 是批量优化器、目标函数是凸的，正则化本身已经承担了控制复杂度的角色。这一点在报告里要写清楚，否则会被认为漏了"training setup"。

## 3. 数据划分〔对应 0.5 分：train/validation split or cross-validation setup〕

- 总数据由 `src/split_data.py` 以 **seed=311** 按学生 `id` 分组切成 70 / 15 / 15（同一个学生的 3 行只进同一个子集）。
- **超参搜索**在 `train.csv` 内部做 **按学生 `id` 分组的 5 折交叉验证**（`src/cv.py`，seed=311）：同一个学生的 3 行只落在同一折，每折三类天然 1:1:1；特征参数（词表、中位数、均值和标准差）在每折里只用该折的训练部分重新拟合。用 CV 而不是单一验证集，是因为样本量小，单次划分的方差足以淹没超参之间的差异。
- 选定超参后，在 `valid.csv` 上做一次独立确认，用于三个模型家族之间的横向比较。
- `test.csv` 全程封存，只在最终模型选定后打开一次。

## 4. 超参搜索〔对应 1.0 分：hyperparameters explored, ranges, search strategy, evidence〕

**搜索策略：网格搜索（grid search）。** 只有 2–3 个超参、且 `C` 的合理范围跨越几个数量级，网格足以覆盖；不用随机搜索是因为维度太低，随机搜索没有优势。

| 超参 | 搜索范围 | 为什么是这个范围 |
|---|---|---|
| `C` | 0.01, 0.03, 0.1, 0.3, 1, 3, 10 | 对数等距跨 3 个数量级。若最优值落在端点，必须向那一侧扩展再搜一轮 |
| `penalty` | l2（主），l1（备选） | 若词表很大且多数词无用，l1 的稀疏性可能更好，但需换 SAGA 求解器 |
| `class_weight` | None, balanced | 取决于类别分布 |

组合数 = 7 × 1 × 2 = **14 组**，每组 5 折 = 70 次训练，几分钟内跑完。

**选择合理的证据**（报告里必须给出）：
- 每组超参的 CV macro-F1 的**均值 ± 标准差**，全部记在 `experiments/experiments.csv`
- 一张 `C` 对 CV 分数的折线图（横轴取 log），展示出典型的先升后降 —— 这就是"范围选得合理"的证据
- 若最优 `C` 落在搜索边界，说明范围不够，必须扩展后重跑并在报告中说明

> TODO: 跑完后把最优配置填在这里：`{"C": __, "penalty": "__", "class_weight": __}`，CV macro-F1 = __

## 5. 评价指标〔对应 1.0 分：metrics, at least one beyond accuracy, justified〕

三个模型共用同一套指标（实现在 `src/metrics.py`，纯 numpy，保证报告数字与提交代码一致）：

- **accuracy** —— 与课程评分口径一致，必须报告
- **macro-F1**（主指标，用于选超参）—— 对每一类先算 F1 再取平均，小类和大类权重相同。测试集由 TA 和老师作答，各类数量未知且可能与训练分布不同，因此不能让多数类主导指标
- **balanced accuracy** —— 各类 recall 的平均，用来检查是否有某一类被系统性忽略
- **混淆矩阵** —— Results 那节要求识别典型误分类，必须给出

> TODO: 若数据探索显示三类基本均衡，在报告中说明 accuracy 与 macro-F1 差别不大，但仍以 macro-F1 为准，因为测试集分布未知。

## 6. 运行方式

```bash
python -m models.logreg.train --search                       # 网格搜索，结果自动记入 experiments.csv
python -m models.logreg.train --config '{"C":1.0,"penalty":"l2","class_weight":null}' --export
```

## 7. 完成标准

- [ ] 网格搜索跑完，`experiments.csv` 里有全部 14 行记录
- [ ] `C` 对 CV 分数的折线图已保存到 `docs/figs/`
- [ ] 最优配置在 `valid.csv` 上的混淆矩阵已产出
- [ ] 最优值不在搜索边界（否则扩展范围重跑）
