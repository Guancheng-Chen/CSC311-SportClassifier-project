# Data Exploration

**一个模板小问一个 notebook**，编号用 report template 附录 *Guiding Questions for Data Exploration* 的原题号：
`q3b_*.ipynb` 就是 Guiding Question **3(b)**。proposal 里每段答案后面的标注 `[Q3(b)]` 指向这里对应的 notebook，
TA 读到哪段，打开对应 notebook 就能看到算出那些数字和图的代码。
**只读 `data/train.csv`**，不要读 valid / test。

| 标注 | notebook | 模板小问 | proposal 里对应 |
|---|---|---|---|
| — | — | Q0 定义任务（模板里注释掉了，无需代码） | Dataset overview |
| `[Q1(a)]` | `q1a_column_types.ipynb` | 有哪些特征、各是什么类型 | 类型表的类型、% missing、# unique |
| — | — | Q1(b) 为什么不用 `id`（概念题，无需代码） | Why the student id is not a feature |
| `[Q2]` | `q2_split.ipynb` | Q2(a)–(d) 划分数据、test 封存核对 | How the test set was set aside |
| `[Q3(a)]` | `q3a_distributions.ipynb` | 看分布：每列概览、偏态 | 类型表的 Summary 列；Distributions · Skew |
| `[Q3(b)]` | `q3b_near_constant.ipynb` | 几乎是常数的特征 | Distributions · Near-constant |
| `[Q3(c)]` | `q3c_correlation.ipynb` | 高度相关的特征对 | Distributions · Correlated |
| — | — | Q4(a)(c) 概念题 | Class balance 第一段 |
| `[Q4(b)]` | `q4b_class_balance.ipynb` | 有没有类别不平衡（生成 `docs/figs/class_balance.png`） | Class balance 第二段 |
| `[Q5(a)]` | `q5a_missing_values.ipynb` | 统一缺失写法、每列缺失、按行缺失、不一致的写法、重复行 | Missing values 第一、二段；Table cleaning |
| `[Q5(c)]` | `q5c_missing_vs_label.ipynb` | 缺失和 label 有没有关系（卡方检验） | Missing values 第二段、Table missing |
| `[Q6(a)]` | `q6a_q1_range.ipynb` | Q1 有没有可疑的值 | Outliers 第二段开头 |
| `[Q6(b)]` | `q6b_price_extremes.ipynb` | Q6(b)(c) 票价极端值怎么判断、怎么处理 | Outliers 第三段 |
| `[Q7(a)]` | `q7a_multiselect.ipynb` | 多选题怎么转成特征（multi-hot） | Q7 · multi-select |
| `[Q7(b)]` | `q7b_likert_encoding.ipynb` | Likert 用有序还是 one-hot | Q7 · Likert、Table likert |
| `[Q7(c)]` | `q7c_price_parsing.ipynb` | 要数字的文本题怎么解析 | Inconsistent formats · 票价解析 |
| `[Q7(d)]` | `q7d_text_features.ipynb` | 颜色当类别还是文本；文本用什么表示、去不去停用词 | Q7 · colour、free text |
| `[Q7(e)]` | `q7e_tfidf.ipynb` | TF-IDF 是什么，为什么适合 | Q7 · TF-IDF |
| `[Q7(f)]` | `q7f_unseen_words.ipynb` | 预测时没见过的词怎么办 | Q7 · unseen words |
| `[Q7(g)]` | `q7g_feature_count.ipynb` | 特征数 vs 样本数 | Q7 · number of features |
| `[Q7(g)]` | `q7g_vocab_size.ipynb` | 词表大小：最少出现次数 × 每题最多词数，对准确率和特征数的影响 | 7.g、Table vocab、Figure vocab |
| `[Q8(a)]` | `q8a_feature_scales.ipynb` | 各类特征缩放前的量纲 | Q8 开头 |
| `[Q8(b)]` | `q8b_scaling_by_model.ipynb` | 四种缩放方案 × KNN / 逻辑回归 / 随机森林（缩放参数只在训练折拟合，也回答了 Q8(c)） | Q8 · scaling decision、Table scaling |
| `[Q9(a)]` | `q9a_numeric_vs_label.ipynb` | 数值 / Likert 和 label：各类均值、类内 sd、分离度、ANOVA（也回答 Q9(d)；含回答长度，证明为何删掉） | Q9 · separation、Table separation |
| `[Q9(b)]` | `q9b_multiselect_text_vs_label.ipynb` | 多选选项各类占比 + 卡方；每类最有代表性的词 | Q9 · most predictive features |
| `[Q9(e)]` | `q9e_relationship_shapes.ipynb` | 模板的三种关系形状（阈值 / 中间 vs 两头 / 很多弱词） | Q9 · which model families |
| `[Q9(f)]` | `q9f_top_features.ipynb` | 每道题单独的准确率、互信息排名 | Q9 · most predictive features |

**共用设置 `common.py`**：每个 notebook 第一格都 `from src.data_exploration.common import *`，
拿到 `df`（train）、题目简称 `short()` / `Q`、列分类、`LIKERT_MAP`，以及几个小问共用的规则：
`parse_price()`（Q7(c) 定的票价解析）、`is_missing()` / `EXTRA_MISSING`（Q5 定的缺失规则）、`ordinal_frame()`。
改规则只改这一处，所有 notebook 一起生效。

**proposal 的格式**：每个决定都写成 `Decision / Choice / Alternatives / Rationale`（宏定义在 `proposal.tex` 导言区），标注写在 Decision 那一行。

**跑法**：VS Code 里 kernel 选 **csc311-project (Python 3.11)**，每个 notebook 都能单独从头跑。

**新加一个小问时**：建 `q<题><小问>_<主题>.ipynb`（第一格照抄公共设置），proposal 里对应段落加 `\nb{Q<题>(<小问>)}`，并在上表加一行。
