=== 17 | GRPO 与 Kalman 滤波 | 4/5–4/11 | 约 22 小时（主线 9、COS 511 5、科学空间 ★ 1、复盘 1、代码实战 6）
> **引子：** 主线按作业 5 讲义一步步推出 GRPO。COS 511 第 18 讲讲 Kalman 滤波，它的稳态方程和第 15 周的 LQR 是同一个 Riccati 方程，答案同样是黄金比例。在量化里，Kalman 滤波常用来估计价格的隐含公允值。
>
> **科学空间这周的用法：**
> - 重读 7737 讲 baseline 的那一节。GRPO 用组内均值作 baseline，正是文中"实践中用平均奖励"的做法；第 14 周推导 5 已经算过，它不是方差最优的。
> - Kalman 这边配「两个多元正态分布的KL散度」：Kalman 的每一步都是高斯分布之间的运算。
> - 第 1 周数学支线读过的「随机微分方程」，就是 Kalman 滤波噪声模型的连续时间版。
>
> 本周只有 6 篇，可以补读前面积压的 ☆。
>
> **新增：** GRPO、DeepSeek-R1。

### 主线

- **材料：** [CME 295 第 4 讲](https://www.youtube.com/watch?v=3Vaj0Oka_t4)、[CS336 第 16 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf)、[GRPO](https://arxiv.org/abs/2402.03300)、[DeepSeek-R1](https://arxiv.org/abs/2501.12948)、[Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/)
- **推导：**
  1. 【原题】作业 5 第 4 节：从轨迹、回报、策略梯度、baseline、优势归一化一步步推出 GRPO。
  2. 【自出】组内奖励 [1, 0, 0, 1]：均值 0.5、标准差 0.5，优势 [+1, −1, −1, +1]。奖励 [1, 0, 0, 0]：均值 0.25、标准差 0.433，优势 [1.732, −0.577×3]。
- **动手：** 【原题】作业 5 第 3–4 节（在策略 GRPO）。

### COS 511：第 18 讲

- **材料：** 控制书第 10–12 章
- **推导：**
  1. 【自出】标量随机游走 xₜ₊₁ = xₜ + w，观测 y = x + v，两个噪声方差都是 1。稳态先验方差满足 p² − p − 1 = 0，p = 1.618，增益 0.618，后验方差 0.618。对比第 15 周的 LQR。
  2. 【自出】（新增）一次观测带来多少信息。先验 N(0, 1.618)，观测 y = 1：
     - 后验是 N(0.618, 0.618)。
     - KL(后验‖先验) = ½[0.618/1.618 + 0.618²/1.618 − 1 + ln(1.618/0.618)] = 0.290 nat。
     - 配读 [8512](https://kexue.fm/archives/8512)。

<h3 class="lab">代码实战与调参</h3>

- **实现：** [TinyZero](https://github.com/Jiayi-Pan/TinyZero)：在 Countdown 任务上直接对基础模型做 RL（基于 veRL）。作者报告 3B 模型能自己学出自我验证，成本不到 30 美元。预算紧就沿用作业 5 的设置（单卡、小模型）。
- **调参：** 组大小 G ∈ {4, 8, 16} × KL 系数 {0, 10⁻³, 10⁻²} × 采样温度 {0.7, 1.0}，记录平均奖励、回答长度、熵。G 越大，组内基线越准，但每一步的算力也越多，所以按"每 GPU 小时的奖励提升"来比，不按步数比。
- **COS 511 实验（Kalman）：** 标量随机游走，观测噪声方差 r = 1，过程噪声方差 q ∈ {0.01, 0.1, 1, 10}。
  - 稳态先验方差 M = (q + √(q² + 4q))/2，增益 K = M/(M + 1)，四种 q 下分别为 0.095、0.270、0.618、0.916。
  - 在模拟数据上跑滤波器，确认增益收敛到这些值。
  - 再用它估计一条带噪价格序列的"公允值"，扫 q/r，看滞后和噪声之间的取舍。
- **ARENA（新增）：** [2.5 MCTS & AlphaZero](https://learn.arena.education/chapter2_rl/05_mcts_alphazero/)。对照着想：AlphaZero 用搜索来改进策略，GRPO 用组内采样来估计优势。
- **交付：** 奖励和长度曲线；K 对 q 的表（实测与公式）。

### 科学空间导读

:::kx
★ 8512 | 三种高斯分布距离的闭式解 | KL 公式里"方差比、均值差、log 行列式"三项各自的含义 | 推导 2
# 支线
优 11654,11673 | 基于流式幂迭代的 Muon 实现（初识、加速）：把幂迭代分摊到每一步训练里，和 Kalman"每步只做一次增量更新"是同一种在线思想
生 5887,7381,7725 | 变分自编码器（四）（五）（六）
:::

### 过关

推出 GRPO 的优势；说清 LQR 与 Kalman 的对偶，以及组内均值为什么不是最优 baseline。

=== 18 | RL 变体与谱滤波 | 4/12–4/18 | 约 23 小时（主线 9、COS 511 5、科学空间 ★ 4、代码实战 5）
> **引子：** 主线讲 Dr. GRPO、RFT、MaxRL、GSPO、OPD 和 RL 训练框架 HybridFlow；COS 511 第 19 讲讲谱滤波，和第 5 周的 Mamba 形成对照：同一个"长记忆"问题，一个靠学习，一个靠矩阵理论。
>
> **科学空间的两个连接：**
> - 作业 5 的 derive_difficulty_reweightings 问"按难度怎样加权"。focal loss 和类别不平衡几篇，回答的是监督学习里的同一个问题。推导 2 会算出：GRPO 的标准差归一化，其实同时放大了最难和最容易的题。
> - HiPPO 用正交多项式造出一组固定、不需要学习的基，谱滤波用 Hankel 矩阵的特征向量造。两者都是"不学习的固定滤波器"，重温 SSM 二到四篇正好对照读。
>
> **新增：** 本周主线全部内容。

### 主线

- **材料：** [Dr. GRPO](https://arxiv.org/abs/2503.20783)、[OPD](https://thinkingmachines.ai/blog/on-policy-distillation/)、[HybridFlow](https://arxiv.org/abs/2409.19256v2)、[RLHF 书课程第 4 讲](https://rlhfbook.com/teach/course/lec4-chap6-p2/)
- **推导：**
  1. 【原题】作业 5 第 5–7 节：think_about_length_normalization、derive_difficulty_reweightings、think_about_advantage_normalization、derive_surrogate_objectives、think_about_importance_reweighting、try_your_own。
  2. 【自出】GRPO 的隐含难度加权。一题采样 G 个回答，正确率为 p：
     - GRPO 的优势是正确 (1−p)/s、错误 −p/s，s = √(p(1−p))；全组 |A| 之和为 2G·√(p(1−p))。Dr. GRPO 去掉 s，和为 2G·p(1−p)。
     - 两者之比 1/√(p(1−p))：p = 0.5 时为 2，p = 0.1 或 0.9 时为 3.33。
     - 对比 focal loss 的 (1−p)²：p = 0.9 时 0.01，p = 0.1 时 0.81。它只压低容易的题。
     - 配读 [4733](https://kexue.fm/archives/4733)、[7708](https://kexue.fm/archives/7708)。
  3. 【自出】OPD 的每 token 奖励 rₜ = log π_T − log π_S，在学生分布下的期望 = −KL(π_S‖π_T)。
- **动手：** 作业 5 的变体对比实验；[ARENA 2.4.2](https://learn.arena.education/chapter2_rl/042_rlvr/)

### COS 511：第 19 讲

- **材料：** 控制书第 13 章；[Spectral State Space Models](https://arxiv.org/abs/2312.06837)
- **推导：**
  1. 【复现】谱滤波的预测保证（控制书第 13 章）。
  2. 【自出】10×10 Hilbert 矩阵 Hᵢⱼ = 1/(i+j−1) 的特征值从约 1.75 降到 10⁻¹³ 量级。结合第 15 周推导 5（Eckart–Young），说明为什么取前几个特征向量就够了。

<h3 class="lab">代码实战与调参</h3>

- **调参（验证推导 2）：** 同一组提示，扫三个开关：
  - 优势是否除以组内标准差（GRPO 原版除，[Dr. GRPO](https://arxiv.org/abs/2503.20783) 不除）；
  - 长度归一化是按序列平均还是按 token 求和；
  - 每批的 off-policy 更新轮数 {1, 2, 4}。
  - 记录按难度分桶后的有效梯度权重、回答长度、准确率。推导 2 预言：除以标准差会同时放大最难和最容易的题。
- **大作业（新增）：** [CS224R 作业 2](https://cs224r.stanford.edu/material/hw2/CS224R_2026_Homework_2.pdf) 第 2–3 题：带 GAE、对 BC 参考策略加反向 KL 罚项的 PPO，以及离策略 actor-critic。作业要求比较"2 个 critic、UTD = 1"和"10 个 critic、UTD = 5"两组设置。
- **COS 511 实验（谱滤波）：** 生成一个转移矩阵特征值接近 1 的线性动力系统，比较 AR(k) 回归和谱滤波（用 Hilbert 型矩阵的前 k 个特征向量做特征）的预测误差，k ∈ {4, 8, 16, 24}。对照推导 2 的特征值衰减。
- **交付：** 归一化开关组合的准确率 / 长度表；谱滤波与 AR(k) 的误差对 k 的曲线。

### 科学空间导读

:::kx
顺序：4733 → 7708（配推导 2）→ 10137 → 10162 → 10180（配 COS 511）。
★ 4733 | 从"只学还没学好的样本"的硬截断，光滑化得到 focal loss | 权重 (1−p)^γ 怎样压低已经学好的样本 | 推导 2
★ 7708 | 调样本权重和改损失函数，本质上是一回事 | 两种做法之间的换算关系 | 作业 5 的 derive_difficulty_reweightings
★ 10137 | HiPPO 的若干细节 | 固定的基能记住多长的历史 | COS 511 推导 1
★ 10162 | 用"对角 + 低秩"高效计算 HiPPO | 卷积形式和递推形式怎样互相转换 | 和谱滤波的卷积实现对照
★ 10180 | 用传递函数（有理生成函数）理解 SSM | 它和第 13 周的生成函数是同一个工具 | 线性动力系统的频域描述
# 加权与损失
☆ 7615 | logit adjustment
☆ 8728 |
☆ 4293 | 硬截断损失的原始出处
☆ 9098 | 给准确率构造光滑近似，直接优化。RLVR 的 0/1 奖励就是准确率，可以对照"光滑化"和"策略梯度"两条路
# 多目标
☆ 8870,8896,8907 | 多任务学习漫谈（一）–（三）。GRPO 的目标同时包含 PG 项和 KL 项，也是多目标加权的问题
# 蒸馏
☆ 10085,10567 | 生成扩散模型漫谈（二十五）（二十六）基于恒等式的蒸馏：不需要真实数据的蒸馏，和 OPD 的"让学生在自己的分布上向老师学"对照着读
# 支线
优 11697,11710,11719 | 基于流式幂迭代的 Muon 实现（雕琢、原理、延伸）
:::

### 过关

比较 HiPPO、谱滤波、Mamba 三种长记忆方案；能说清 GRPO 的标准差归一化在按难度做什么加权。

=== 19 | 数据清洗与 boosting | 4/19–4/25 | 约 22 小时（主线 9、COS 511 5、科学空间 ★ 3、代码实战 5）
> **引子：** 主线是 CS336 作业 4：抽取、过滤、MinHash 去重。COS 511 讲 boosting。两者的共同点是"把很多弱信号组合成可靠的判断"。
>
> **科学空间补四块：**
> - JL 引理两篇是随机投影类 LSH 的数学基础。
> - 「疯牛病」一篇讨论生成数据混进语料的风险。
> - 「最小熵原理」系列和新词发现，代表了文本数据挖掘的老传统。
> - 「从 Boosting 学习到神经网络」接 COS 511 的 boosting。
>
> 第 3 周读过的 7076 这周重读，配推导 3。
>
> **新增：** 本周主线全部内容。

### 主线

- **材料：** [作业 4](https://github.com/stanford-cs336/assignment4-data)、[CS336 第 13 讲](https://cs336.stanford.edu/lectures/?trace=lecture_13)、[第 14 讲](https://cs336.stanford.edu/lectures/?trace=lecture_14)
- **推导：**
  1. 【自出】随机排列下，两个集合的 MinHash 相等的概率 = Jaccard 相似度。
  2. 【自出】20 带 × 5 行：s = 0.8 时选中概率 1 − (1 − 0.8⁵)²⁰ = 0.9996，s = 0.3 时 0.047，阈值约 (1/20)^(1/5) ≈ 0.55。
  3. 【自出】SimHash：随机超平面把两个向量分到同侧的概率是 1 − θ/π。余弦 0.8 对应 θ = 0.6435，概率 0.795。
  4. 【自出】JL 降维的维数（Dasgupta–Gupta 常数）：k ≥ 4·ln N/(ε²/2 − ε³/3)。N = 10⁶、ε = 0.1 时 k ≈ 11,842。
- **动手：** 【原题】作业 4（训练部分用单卡缩小版）；选做：参考 [8662](https://kexue.fm/archives/8662)，在有限内存下全局打乱一个大文件。

### COS 511：教材补充第 11 章

- **推导：** 【复现】用 OCO 推出 boosting 的保证（OCO 书第 11 章），配 2019 年 [boosting 笔记](https://drive.google.com/open?id=1pXjMEHqvmmi4WQ-R9u0TCM0Qm-RL7Ct0)。
- **作业：** 【原题】2019 年[作业 5](https://drive.google.com/open?id=1f6ypY79wHWrCqbVnB1bz2JjScRMytLrI)。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 读 [datatrove](https://github.com/huggingface/datatrove) 的 [fineweb.py](https://github.com/huggingface/datatrove/blob/main/examples/fineweb.py)（完整复现 FineWeb 的处理流程），和你在作业 4 里写的过滤、去重一步步对照。
- **调参（MinHash 的 S 曲线）：** 把哈希分成 b 个带、每带 r 个。两篇 Jaccard 相似度为 s 的文档成为候选对的概率是 1 − (1 − s^r)^b，阈值约为 (1/b)^(1/r)：
  - (b, r) = (16, 8)：阈值 0.707；s = 0.7 时概率 0.613，s = 0.8 时 0.947。
  - (32, 4)：阈值 0.42；s = 0.5 时已有 0.873，误报多。
  - (8, 16)：阈值 0.878；s = 0.8 时只有 0.204，漏报多。
  - 在作业 4 的数据上实测每组 (b, r) 的去重比例，和理论曲线对比。
- **COS 511 实验（boosting）：** 把几条启发式质量规则（长度、符号比例、重复行比例等）当作弱分类器，用 AdaBoost 组合，以 [FineWeb-Edu 分类器](https://huggingface.co/HuggingFaceFW/fineweb-edu-classifier)的打分作标签。扫轮数 T ∈ {5, 20, 100}，检查训练误差是否在 exp(−2Σγₜ²) 之下，γₜ = ½ − εₜ。
- **ARENA（新增）：** [1.5.4 Superposition](https://learn.arena.education/chapter1_transformer_interp/34_superposition/)：扫特征稀疏度和重要性，画出叠加的相图。
- **交付：** (b, r) 的理论与实测对比图；AdaBoost 训练误差与界的对比图。

### 科学空间导读

:::kx
顺序：8679 → 8706（配推导 3、4）→ 9687（数据质量）→ 3873（配 COS 511）。
★ 8679 | 高维数据可以随机降维，且距离几乎不变 | 维数只和 log N 有关，和原始维数无关 | 推导 4
★ 8706 | JL 引理在维度选择、注意力等问题上的应用 | 由它估算出的"够用的维数" | 推导 3、4
★ 9687 | 用生成数据训练生成模型会逐代退化 | 退化的机制 | 作业 4 的质量过滤为什么越来越重要
★ 3873 | 从 boosting 的加法模型看神经网络为什么要分层 | "弱学习器相加"和"层叠加"的区别 | COS 511 的 boosting
# 文本数据挖掘
☆ 3491 | 用凝固度和左右熵做无监督挖掘，思路和数据过滤里的统计启发式一样
☆ 5448,5476,5577,6191,7006 | 最小熵原理（一）–（五）
☆ 9595 |
☆ 6910 |
☆ 3380,5525 | 频繁项集挖掘
# 数据工程
☆ 8662 | 配动手选做
☆ 4176 | 语料获取和清洗的一个完整例子
# 支线
生 9969,6394,6549,7105 | IGN、GLANN、DCGAN 到 SELF-MOD、级联抑制
:::

### 过关

解释"20 带 × 5 行"的选择；说清 MinHash 和 SimHash 各自近似哪种相似度。

=== 20 | 评估的统计学 | 4/26–5/2 | 约 20 小时（主线 9、COS 511 2、科学空间 ★ 3、整理 2、代码实战 4）
> **引子：** 主线是 ARENA 第 3 章：一次评估的结果有多可信。科学空间这周补的正是你做量化最熟悉的问题：
> - 样本少的时候，平均分可不可信。
> - 验证集和测试集分布不一致怎么办。
> - "挑出最好的那个"会高估多少（第 0 周读过的 11390 在这里用上），这和回测里的多重检验是同一个问题。
>
> **新增：** 本周全部内容。

### 主线

- **材料：** [Error Bars for Evals](https://arxiv.org/abs/2411.00640)、[Harness Engineering](https://lilianweng.github.io/posts/2026-07-04-harness/)、CME 295 [第 6 讲](https://www.youtube.com/watch?v=nU2a2lm6vDE)、[第 7 讲](https://www.youtube.com/watch?v=uoSynlTDyMs)
- **推导：**
  1. 【自出】n = 200、p = 0.7 时，标准误 0.0324，95% 置信区间约 ±6.4 个百分点。
  2. 【自出】Var(A − B) = σ_A² + σ_B² − 2ρσ_Aσ_B。ρ = 0.6、σ_A = σ_B 时，配对比较让方差降低 60%。
  3. 【自出】Hoeffding：n = 200、ε = 0.1 时，P(|p̂ − p| ≥ 0.1) ≤ 2e⁻⁴ ≈ 0.037。和正态近似对比。
  4. 【自出】选择偏差：20 个变体的真实正确率都是 0.7，挑出的"最好"那个，期望观测值约 0.7 + 1.867 × 0.0324 = 76.1%，平均高估约 6 个百分点。渐近公式 √(2 ln 20) = 2.448 在 n = 20 时偏大。
  5. 【自出】（新增）小样本收缩。模型 A 只在 5 道题上测过，平均分 4.8；模型 B 在 200 道题上平均 4.5。
     - 取先验均值 4.0、先验权重 10，做贝叶斯平均。
     - A = (10×4 + 5×4.8)/15 = 4.267，B = (10×4 + 200×4.5)/210 = 4.476，B 反超。
     - 配读 [894](https://kexue.fm/archives/894)。
- **动手：** ARENA [3.1](https://learn.arena.education/chapter3_llm_evals/01_intro_evals/) 至 [3.5](https://learn.arena.education/chapter3_llm_evals/05_ai_control/)。
- **COS 511 选读：** OCO 书第 12–13 章，或控制书第 8–9 章。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 用 [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 评估你自己训过的模型：第 8 周的 GPT-2 124M，第 15–17 周 SmolLM2 的 SFT、DPO、GRPO 版本。
- **调参（评估本身也有超参）：** few-shot 数 {0, 5, 10} × 3 种提示模板，在同一个题集上评估：
  - 用推导 1 的标准误判断模板之间的差异是否显著；
  - 用推导 2 的配对差分比较两个模型，看同题配对让方差降了多少；
  - 用推导 4 量化选择偏差：在开发集上挑出最好的模板，再到留出集上重测，看高估了多少。
- **交付：** 一张带误差棒的"模型 × 模板"对比表。

### 科学空间导读

:::kx
★ 894 | 评分人数少时平均分可不可信 | 他怎样把样本量纳入排序 | 推导 5
★ 4638 | 三者各自的作用 | 为什么在验证集上反复调参之后，验证集分数就不能当最终成绩 | 推导 4
★ 6747 | 偏差与方差 | 样本方差为什么除以 n−1 | 推导 1 的标准误
★ 7805 | 对抗验证：训练一个分类器区分训练集和测试集，用它挑出最像测试集的验证样本 | 分类器的 AUC 能告诉你两个分布差多少 | 第 5 周 PAC 理论"独立同分布"假设被打破时的情形
★ 11693 | 中位数的性质 | 拿它当稳健基准的理由 | 评估结果有离群值时，用中位数还是均值
☆ 10902 |
☆ 8578 |
☆ 11910,11818 | 比较两个模型排名的一致程度，类似秩相关
☆ 11738 | 当评估指标本身被拿来优化时会发生什么，和第 16 周的 reward hacking 对照
:::

### 过关

给评估结果配上置信区间，对"挑最好"做偏差修正，对小样本做收缩。

=== 21 | 对齐科学与 COS 511 复习 | 5/3–5/9 | 约 19 小时（主线 7、COS 511 复习 6、科学空间 ★ 2、代码实战 4）
> **引子：** 主线是 ARENA 第 4 章，每一节都对应吴翼课件的某一部分：涌现性失对齐对应第 10 讲第 64–73 页，persona vectors 对应第 8 讲的词向量算术，推理模型解释对应第 10 讲第 78–91 页。苏剑林讲词向量的文章里也观察到向量加减带语义；归因方法（积分梯度）是理解模型内部的另一条路。
>
> COS 511 总复习的新做法：「让炼丹更科学一些」整个系列，就是把 OCO 工具用到 LLM 训练上。所以复习时挑其中四篇，先合上原文、用 COS 511 的工具自己证，再对照原文。
>
> **新增：** 本周主线全部内容。

### 主线

- ARENA [4.1](https://learn.arena.education/chapter4_alignment_science/1_emergent_misalignment/)、[4.2](https://learn.arena.education/chapter4_alignment_science/2_science_misalignment/)、[4.3](https://learn.arena.education/chapter4_alignment_science/3_reasoning_models/)、[4.4](https://learn.arena.education/chapter4_alignment_science/4_persona_vectors/)（4.5 移到第 22 周）
- 【自出】（新增）积分梯度的完备性。f(x) = x₁x₂，x = (1, 2)，基线取 0：
  - IG₁ = x₁·∫₀¹ (αx₂) dα = 1，IG₂ = x₂·∫₀¹ (αx₁) dα = 1。
  - 两者之和 2 = f(x) − f(0)。
  - 配读 [7533](https://kexue.fm/archives/7533)。

### COS 511 复习

- 【复现】闭卷重写 9 个核心证明，每个写完对照原书：Hedge（1.3 节）、OGD（3.1 节）、对数 regret（3.3 节）、ONS（4.4 节）、RFTL 和镜像下降（5.2–5.3 节）、EXP3（6.2 节）、极小极大定理（8.3 节）、online-to-batch（9.2 节）、值迭代（控制书 3.4 节）。
- 【复现·科学空间】闭卷证明以下四篇的主结论，再对照原文：[《让炼丹更科学一些（一）》](https://kexue.fm/archives/9902)、[《（三）》](https://kexue.fm/archives/11480)、[《（七）》](https://kexue.fm/archives/11804)、[《（九）》](https://kexue.fm/archives/11882)。

<h3 class="lab">代码实战与调参</h3>

- **ARENA（新增）：** [1.3.3 Sparse Autoencoders](https://learn.arena.education/chapter1_transformer_interp/13_saes/)：字典大小 {4×, 8×, 16×} × 三档 L1 系数，画 L0（每个 token 激活的特征数）对重构误差的 Pareto 前沿，并统计死特征的比例。
- **实现：** 积分梯度。黎曼和的步数 m ∈ {10, 50, 300}，看完备性误差 |Σ IGᵢ − (f(x) − f(x′))| 怎样随 m 下降。先在主线推导的 f = x₁x₂ 上验证，再用到真实模型上。
- **交付：** SAE 的 Pareto 前沿图。

### 科学空间导读

:::kx
★ 4368 | 区分"相关"和"可替换"两种相似 | 两种相似分别对应向量空间里的什么结构 | ARENA 4.4 的 persona vectors
★ 4677 | 向量模长代表词的重要程度，向量加减带语义 | 加减法为什么能成立 | ARENA 4.4
★ 7533 | 沿着从基线到输入的路径积分梯度 | 完备性：归因之和等于输出之差 | 上面的积分梯度推导
# 鲁棒性与泛化
☆ 7234 | 对 Embedding 加扰动，效果等价于梯度惩罚，和红队测试的思路相通
☆ 7466 |
☆ 8796 |
☆ 6051 |
☆ 5693 |
# 词向量的几何
☆ 8159 |
☆ 7063 |
# 支线
优 11767 |
:::

=== 22 | 收尾与自测期末 | 5/10–5/16 | 约 18 小时（含代码实战 4）
> **引子：** 两条线都收尾。主线补完前面欠下的推导卡片和作业。COS 511 做一次闭卷自测，检验整门课是否真正学会。2026 年的期末考题没有公开，所以这份自测由教材章末习题拼成。科学空间读优化理论系列的最新几篇作为结束：它们用到的工具，这时你已经全部学过。

- **主线：** 补完前面欠下的推导卡片和作业。
- **COS 511 自测期末：** 【原题】从 OCO 书第 1–11 章、控制书第 3–7 章和第 13 章的章末习题里，每章抽 1–2 题，组成一份 3 小时的闭卷考试。

<h3 class="lab">代码实战与调参</h3>

- **ARENA（新增，三选二）：** [1.3.4 Activation Oracles](https://learn.arena.education/chapter1_transformer_interp/14_activation_oracles/)、[1.4.2 SAE Circuits](https://learn.arena.education/chapter1_transformer_interp/22_sae_circuits/)、[4.5 Investigator Agents](https://learn.arena.education/chapter4_alignment_science/5_investigator_agents/)（从第 21 周移来）。
- **复跑：** 从前面的实验里挑一个结论最"意外"的，用 5 个种子重跑，报告均值 ± 标准误，看结论是否还成立。
- **整理：** 把 24 周的实验整理成一个代码作品集。每个实验一个 README，按"问题 → 理论预期 → 设置 → 结果图 → 结论"来写。

### 科学空间导读

:::kx
★ 11917 | 在"正交最慢下降"的框架下，Shampoo 类优化器趋向于 Muon | 预条件矩阵怎样退化成 msign |
★ 11964 | Adam 类优化器也趋向于 Muon | 和第 7 周推导 5 的"对偶范数"视角对照 |
★ 12014 | 基于对偶范数和光滑假设分析 Muon 的收敛 | 证明结构和 COS 511 镜像下降的证明有多像 |
★ 12003 | 不依赖学习率调度的训练方法 | 它怎样复用第（七）篇"调度等价于平均"的结论 |
:::

=== 23 | 综合项目，七选一 | 5/17–5/23 | 一周
> **硬性要求（新增）：** 不论选哪个，都要有一组系统的扫参，至少 3 个种子，结果带误差棒；README 按"问题 → 理论预期 → 设置 → 结果 → 结论"来写。

- **A. 订单流语言模型：** Transformer 和状态空间模型各做一版，生成结果放进 lob-engine 回放，再用 [LOB-Bench](https://arxiv.org/abs/2502.09172) 评测。
- **B. 迷你推理引擎：** 和 nano-vllm 比较 p99 延迟。
- **C. 前沿实验室方向：** 跑通 [nanochat](https://github.com/karpathy/nanochat)（8×H100 约 4 小时、约 100 美元，覆盖分词、预训练、SFT、评估、推理整条流水线），或完成作业 5 的 try_your_own。
- **D. COS 511 方向：** 用万能组合或 ONS 在真实股票数据上做在线组合；或者用 Hedge 在几种做市报价策略之间在线切换。
- **E. 复现一篇科学空间：**
  - 在 MuP 缩放下比较 Muon 和 AdamW（[11416](https://kexue.fm/archives/11416)、[10770](https://kexue.fm/archives/10770)）；
  - 或实现 Gated DeltaNet，验证 L2 归一化对稳定性的作用（[11486](https://kexue.fm/archives/11486)、[11823](https://kexue.fm/archives/11823)）；
  - 或复现 NTK-RoPE 的长度外推（[9675](https://kexue.fm/archives/9675)）。
- **F. ARENA 月度算法题（新增）：** 从 [Monthly Algorithmic Problems](https://learn.arena.education/chapter1_transformer_interp/monthly_algorithmic/) 里选一题：先训练一个小 Transformer 解出指定的算法任务，再完整解释它的机制。
- **G. 速通消融（新增）：** 在 [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) 上，按单卡缩小规模，挑一项改动（Muon、QK 归一化、logit 软截断……）做消融：在固定的 token 预算内比较验证损失，扫它的关键超参。
