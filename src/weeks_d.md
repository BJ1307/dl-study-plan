=== 12 | 分布式训练、量化与无投影方法 | 3/1–3/7 | 约 23 小时（主线 10、COS 511 5、科学空间 ★ 3、代码实战 5）
> **引子：** 主线讲 DDP、FSDP、张量并行和量化，COS 511 第 13 讲讲 Frank–Wolfe。
>
> **科学空间这周有两条线：**
> - **分布式：** 数据并行本质上是在放大批大小，学习率怎样跟着变，见「重新思考学习率与Batch Size」系列；梯度累积是大批量的另一种实现；AdaFactor 直接改变显存账。
> - **无投影：** Muon 的更新方向 UVᵀ 正好是谱范数球上 Frank–Wolfe 的线性最小化步骤（LMO）。msign 的 Newton–Schulz 迭代，就是不做 SVD、只用矩阵乘法算出 UVᵀ 的办法，这正是 Frank–Wolfe 想要的"用便宜的线性运算代替投影"。
>
> 量化部分借用 VQ 系列的直通估计（STE）：量化感知训练里，舍入操作的梯度也是这么处理的。
>
> **新增：** 本周主线全部内容。

### 本周学习路线

单卡的账算清以后，这周把模型放到多卡上，再把它压小。路线是：先算显存账，看清为什么 7B 模型一张卡放不下 → 数据并行、FSDP、张量并行各自切的是什么 → 数据并行放大了批大小，学习率怎样跟着变 → 省显存的另一条路：改优化器（AdaFactor）→ 最后是量化。COS 511 第 13 讲讲 Frank–Wolfe：不做投影，只做线性优化。它和主线的交点是 Muon：Muon 的 UVᵀ 正好是谱范数球上 Frank–Wolfe 的线性步骤，Newton–Schulz 迭代让这一步只用矩阵乘法就能算。

**第一步｜显存账：为什么要分布式。** 看 [Tri Dao 第 4 周](https://tridao.me/cos597a/COS597A_week4%20-%20Distributed%20Training.pdf)、[CS336 第 7 讲](https://cs336.stanford.edu/lectures/?trace=lecture_07) 和 scaling-book 的[训练章](https://jax-ml.github.io/scaling-book/training)。推导 1：混合精度 Adam 每个参数要 bf16 权重、bf16 梯度、fp32 主权重、两个 fp32 动量，合计 16 字节，7B 就是 112 GB；8 卡 FSDP 把它们切开，每卡 14 GB。

**第二步｜三种并行各切什么。** 数据并行复制模型、切数据，每步要同步梯度；推导 2 算出 ring all-reduce 每卡收发 2(N−1)/N 倍数据量，7B 的 bf16 梯度在 8 卡上每卡 24.5 GB。FSDP（ZeRO）连权重、梯度、优化器状态一起切。张量并行切单层的矩阵，见 [Megatron-LM](https://arxiv.org/abs/1909.08053)；[激活重计算](https://arxiv.org/abs/2205.05198) 处理激活显存。scaling-book 的[分片章](https://jax-ml.github.io/scaling-book/sharding) 和 [CS336 第 8 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_08.pdf) 把它们放在统一的符号下。然后做作业 2 第 5 节：naive_ddp、optimizer_state_sharding、fsdp，以及四道计算题。代码实战的 LLM-Training-Puzzles 和 picotron 是动手前后的两块补充：前者在模拟器里安排通信，后者每种并行一个不到 300 行的文件。

**第三步｜数据并行就是放大批大小。** 8 卡数据并行等于批大小放大 8 倍，学习率该怎么调？第 9 周的 η*(B) 公式在这里派上用场。{{11260}} 是「重新思考学习率与Batch Size」系列的第一篇，总结现有结论并说明 SGD 和 Adam 为什么不一样；续读 {{11280}}（平均场）、{{11285}}（Muon）、{{11301}}（EMA）。显存不够时用梯度累积凑大批量，{{8634}} 指出动量本身就带有梯度累积的效果，并给出"累积 k 步"和"放大批大小"的等价条件，正好对照作业 2 的 DDP；{{6794}} 是梯度累积的实现。

**第四步｜改优化器来省显存。** 推导 1 里 16 字节有 8 字节是 Adam 的两个动量。{{7302}} 讲 AdaFactor：对二阶矩做低秩分解，只存行和与列和；推导 5 算出 4096×4096 的矩阵二阶矩从 1678 万个数降到 8192 个，再去掉一阶矩，7B 从 112 GB 降到约 56 GB。{{9512}} 的 Tiger 只保留动量，是"抠"到极致的另一例；{{7575}} 用模块替换做模型压缩。

**第五步｜量化。** 推理受带宽限制（第 10–11 周），权重越小越快：推导 4 说明 int4 后 8B 权重只有 4 GB，解码速度下限提高到 4 倍。按 [GPTQ](https://arxiv.org/abs/2210.17323) → [AWQ](https://arxiv.org/abs/2306.00978) → [SqueezeLLM](https://arxiv.org/abs/2306.07629) 的顺序读：推导 3 复现 GPTQ 的逐列误差补偿（源自 OBS），AWQ 按激活大小保护重要通道，SqueezeLLM 用非均匀量化。量化感知训练有一个问题：舍入不可导。推导 6 用 w = 0.37 的例子说明直通估计（STE）：前向照常舍入，反向把 round 的导数当作 1。这个技巧来自 VQ 系列，按顺序读：{{6760}} 是 VQ-VAE 和 STE 的起点，{{9826}} 的 FSQ 直接取整、和权重量化最像，{{10489}} 把 STE 推广成旋转技巧（配推导 6），{{10519}}、{{11328}} 是另外两个 VQ 训练技巧。动手：把自己的模型量化到 int8、int4，测困惑度；代码实战再扫比特数和分组大小，并复现 AWQ 对缩放指数 α 的网格搜索。

**第六步｜COS 511：Frank–Wolfe 与 Muon。** 读 OCO 书第 7 章。推导 1 证明 Frank–Wolfe 的 O(1/t) 收敛率；推导 2 说明它为什么有用：投影到核范数球要完整 SVD，而线性优化只要幂迭代。{{11196}} 给出统一视角，和这一段平行读：优化器就是给更新量加约束后的最速下降，约束集的形状决定更新方向——Frank–Wolfe 同样是"在约束集上做线性优化"。推导 3 在同一个 G 上算两种球的 LMO：核范数球给出 −σ₁，谱范数球给出 −UVᵀ，后者就是 Muon 的更新方向（第 7 周推导 5 的同一个数 3.162）。剩下的问题是 UVᵀ 本身要 SVD。推导 4 的 Newton–Schulz 迭代 x ← 1.5x − 0.5x³ 从 0.5 出发五步收敛到 1，矩阵版对每个奇异值做同样的事，只用矩阵乘法。{{10922}} 用数值优化找迭代系数，{{10996}} 用等值振荡定理求最优迭代，{{10972}} 是这个定理本身。作业是 2019 年[作业 4](https://drive.google.com/file/d/1I71WsC5jq225GYCc1T1dNsyfWbX0Qafq/view)；代码实战在核范数球上比较 Frank–Wolfe 和投影梯度的每步耗时。

**支线。** 优化前沿支线是 msign 家族，这周读完：{{11006}}、{{11059}} 用 msign 计算奇异值裁剪，{{11025}} 求 msign 的导数，{{11056}} 讲矩阵符号函数，{{11158}}、{{11175}} 讲矩阵平方根和 r 次方根，{{11787}} 讲矩阵函数近似。

| 主题 | 主线 / COS 511 | 科学空间（平行读） |
|---|---|---|
| 数据并行与学习率 | 作业 2 第 5 节 | {{11260}}、{{11280}} |
| 梯度累积 | 作业 2 naive_ddp | {{8634}}、{{6794}} |
| AdaFactor 的显存账 | 主线推导 5 | {{7302}} |
| 直通估计 | 主线推导 6 | {{6760}}、{{10489}}、{{9826}} |
| 约束集上的线性优化 | OCO 书第 7 章；COS 511 推导 3 | {{11196}} |
| Newton–Schulz | COS 511 推导 4 | {{10922}}、{{10996}} |

### 主线

- **材料：** [Tri Dao 第 4 周](https://tridao.me/cos597a/COS597A_week4%20-%20Distributed%20Training.pdf)、[CS336 第 7 讲](https://cs336.stanford.edu/lectures/?trace=lecture_07)、[第 8 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_08.pdf)、[分片章](https://jax-ml.github.io/scaling-book/sharding)、[训练章](https://jax-ml.github.io/scaling-book/training)、[Megatron-LM](https://arxiv.org/abs/1909.08053)、[激活重计算](https://arxiv.org/abs/2205.05198)、[GPTQ](https://arxiv.org/abs/2210.17323)、[AWQ](https://arxiv.org/abs/2306.00978)、[SqueezeLLM](https://arxiv.org/abs/2306.07629)
- **推导：**
  1. 【自出】混合精度 Adam 每参数 2 + 2 + 4 + 4 + 4 = 16 字节；7B 共 112 GB，8 卡 FSDP 每卡 14 GB。
  2. 【自出】ring all-reduce 每卡收发 2(N−1)/N × 数据量；7B 的 bf16 梯度在 8 卡上，每卡 24.5 GB。
  3. 【复现】GPTQ 的逐列误差补偿（GPTQ 第 3 节，源自 OBS）。
  4. 【自出】int4 后 8B 权重只有 4 GB，解码速度下限提高到 4 倍。
  5. 【自出】（新增）AdaFactor 的显存账。
     - 4096×4096 的矩阵，二阶矩从 16,777,216 个数降到 8,192 个，少 2048 倍。
     - 再去掉一阶矩，每参数只剩约 8 字节，7B 从 112 GB 降到约 56 GB。
     - 配读 [7302](https://kexue.fm/archives/7302)。
  6. 【自出】（新增）直通估计（STE）。权重 w = 0.37，int4 对称量化、步长 0.1：
     - 前向：round(3.7) = 4，得到 0.4，误差 0.03。
     - 反向：把 round 的导数当作 1，梯度原样传给 w。
     - 思考：为什么这在量化感知训练里能用？配读 [10489](https://kexue.fm/archives/10489)。
- **作业：** 【原题】作业 2 第 5 节：naive_ddp、optimizer_state_sharding、fsdp，以及 data_parallel_calcs、fsdp_calcs、tp_calcs、fsdp_tp_calcs 四道计算题。
- **动手：** 【自出】把自己的模型量化到 int8 和 int4，测困惑度的变化。

### COS 511：第 13 讲

- **材料：** OCO 书第 7 章
- **推导：**
  1. 【复现】Frank–Wolfe 的收敛率是 O(1/t)（OCO 书 7.3 节）。
  2. 【自出】投影到 m×n 核范数球需要完整 SVD，复杂度 O(mn·min(m,n))；线性优化只需幂迭代，每轮 O(mn)。
  3. 【自出】（新增）两种球上的 LMO，G = [[2, 1], [0, 1]]：
     - 核范数球上的最优值是 −σ₁ = −2.288。
     - 谱范数球上的最优解是 −UVᵀ，最优值是 −‖G‖_* = −3.162。后者就是 Muon 的更新方向。
  4. 【自出】（新增）Newton–Schulz 迭代。标量版本 x ← 1.5x − 0.5x³，从 0.5 出发依次得到 0.6875、0.8688、0.9753、0.9991、1.0000。
     - 矩阵版本 X ← 1.5X − 0.5XXᵀX 对每个奇异值做同样的迭代，只用矩阵乘法就能逼近 UVᵀ，前提是初始奇异值落在 (0, √3) 内。
     - 配读 [10922](https://kexue.fm/archives/10922)。
- **作业：** 【原题】2019 年[作业 4](https://drive.google.com/file/d/1I71WsC5jq225GYCc1T1dNsyfWbX0Qafq/view)。

<h3 class="lab">代码实战与调参</h3>

- **热身（新增）：** [LLM-Training-Puzzles](https://github.com/srush/LLM-Training-Puzzles)：在模拟器里安排数据并行、ZeRO、流水线的通信和显存。
- **实现：** 读 [picotron](https://github.com/huggingface/picotron)。数据、张量、流水线、上下文四种并行各占一个文件，每个都不到 300 行。没有多卡就用它的 CPU 模式（`--use_cpu`），跑一个 2×2×2 的 3D 并行。配读 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)。
- **调参一（量化的账）：** int4 分组量化，每组另存一个 fp16 缩放因子，平均每个权重占 4 + 16/g 比特：g = 32、64、128 时为 4.5、4.25、4.125。扫 {int8, int4, int3} × g ∈ {32, 64, 128, 整行}，画"比特/权重–困惑度"曲线。
- **调参二：** AWQ 的核心步骤本身就是一次超参搜索：缩放取 s = s_X^α，在 α ∈ [0, 1] 上网格搜索，让量化误差最小。复现这一步，画误差对 α 的曲线。
- **大作业（新增）：** [MIT 6.5940](https://hanlab.mit.edu/courses/2024-fall-65940) 的剪枝和量化 lab；AWQ 的参考实现见 [llm-awq](https://github.com/mit-han-lab/llm-awq)。
- **COS 511 实验（无投影方法）：** 在核范数球约束下做矩阵补全，比较 Frank–Wolfe 和投影梯度。Frank–Wolfe 每步只要求最大奇异向量，投影要做完整 SVD。比较每步耗时和收敛曲线。
- **交付：** 比特/权重–困惑度曲线；AWQ 的误差–α 曲线。

### 科学空间导读

:::kx
顺序：11260 → 8634 → 7302（配分布式）→ 11196 → 10922（配 COS 511）→ VQ 和 STE 那几篇（配量化）。
★ 11260 | 学习率和批大小关系的现有结论 | SGD 和 Adam 为什么不一样 | 8 卡数据并行时批大小放大 8 倍，学习率该怎么调
★ 8634 | 动量本身就带有梯度累积的效果 | 累积 k 步和放大批大小的等价条件 | 作业 2 的 DDP
★ 7302 | 对二阶矩做低秩分解来省显存 | 用行和、列和重构二阶矩的公式 | 推导 5
★ 11196 | 优化器 = 给更新量加约束后的最速下降 | 约束集合的形状决定了更新方向 | COS 511 推导 3。Frank–Wolfe 也是"在约束集上做线性优化"
# 批大小续读
☆ 11280,11285,11301 | 平均场、Muon、EMA 三篇
☆ 6794 | 梯度累积的实现
# 省显存
☆ 9512 | 只保留动量
☆ 7575 |
# Newton–Schulz
☆ 10922 | 先用数值优化找迭代系数
☆ 10996 | 用等值振荡定理求最优迭代
☆ 10972 | 上一篇的数学基础
# 量化与 STE
☆ 6760 | 直通估计的起点
☆ 9826 | 直接取整的量化，和权重量化最像
☆ 10489 | 配推导 6
☆ 10519,11328 |
# 支线
优 11006,11059,11025,11056,11158,11175,11787 | msign 家族：奇异值裁剪、msign 的导数、mcsgn、矩阵平方根和 r 次方根、矩阵函数近似
:::

### 过关

算出 8 卡 FSDP 训练 7B 的显存和通信量；讲清"Muon 是谱范数球上的 LMO，Newton–Schulz 让它便宜"。

=== 13 | MDP 与值迭代 | 3/8–3/14 | 约 21 小时（主线 8、COS 511 6、科学空间 ★ 2、代码实战 5）
> **引子：** 主线和 COS 511 第 14 讲完全重合：同一个 Bellman 方程，一边从动态规划看，一边从线性规划和对偶看（第 8 周读过的 6280 这周回头看）。
>
> **科学空间给出两个视角：**
> - 「从马尔科夫过程到主方程」：马尔可夫链的基础。
> - 「当概率遇上复变：随机游走基本公式」：生成函数。折现回报 V = Σγᵗrₜ 本身就是奖励序列的生成函数在 z = γ 处的值，推导 3 把这一点写出来。
> - 「搜出来的文本」系列用 MCMC 做文本采样，是马尔可夫链的一个应用。
>
> **新增：** 本周主线全部内容；做市 MDP。

### 本周学习路线

从这周起进入强化学习。这周主线和 COS 511 第 14 讲完全重合：同一个 Bellman 方程，主线从动态规划看（值迭代），COS 511 从线性规划和对偶看。路线是：先把马尔可夫链本身弄清楚 → 再加上奖励和折扣，写出 Bellman 方程 → 用三种方法解同一个两状态 MDP（值迭代、矩阵求逆和生成函数、线性规划）→ 最后把它用到一个做市问题上。

**第一步｜马尔可夫链。** MDP 的骨架是马尔可夫链。{{4598}} 从离散的马尔可夫链推到连续时间的主方程，盯住转移矩阵每行和为 1 的含义——推导 2 里的 P = [[0.9, 0.1], [0.5, 0.5]] 就是这样一个矩阵。马尔可夫链的一个漂亮应用是 MCMC：「搜出来的文本」{{8062}}、{{8084}}、{{8119}}、{{8194}} 构造一条马尔可夫链，让它的平稳分布就是目标分布，用来做文本采样，有余力时读。

**第二步｜Bellman 方程和值迭代。** 读 Chi Jin 前三讲和 [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html) 第 3–6 章。推导 1 证明 Bellman 算子是 γ-压缩：‖TV − TV′‖∞ ≤ γ‖V − V′‖∞，所以值迭代一定收敛，γ = 0.9 时误差降到 1% 需要 44 轮。代码实战的调参一把 γ 换成 0.99 和 0.999，轮数变成 459 和 4603——折扣越接近 1，看得越远，收敛越慢。

**第三步｜同一个解的两种写法：矩阵求逆和生成函数。** 推导 2 直接解线性方程：V = (I − γP)⁻¹r = (8.594, 7.031)，再代回 Bellman 方程验证。推导 3 换一个角度：(I − γP)⁻¹ = Σₜ γᵗPᵗ，所以 V = Σₜ γᵗPᵗr，正是"矩阵版"的生成函数在 γ 处取值。{{2573}} 讲用生成函数求随机游走的概率，和推导 3 平行读，盯住自变量 z 的作用——在 MDP 里 γ 就是那个 z；第 0 周数学支线的生成函数两篇在这里用上了。{{2609}} 把随机游走和路径积分联系起来，接第 1 周的路径积分系列。

**第四步｜COS 511：把 RL 写成线性规划。** 读控制书第 1–3 章、scribe [第 16 讲](https://drive.google.com/file/d/1rYVt6etAyKa9DBfnNQlKXUka-J6saobW/view)、[第 17 讲](https://drive.google.com/file/d/1AyF-5h67E_yR5haE-DYx-o4THmrtP6Za/view)、2019 年 [RL 入门笔记](https://drive.google.com/file/d/17mCf4TTTOKU6d8v2qaMAiJIJOUoXIq3v/view) 和 [AJK](https://rltheorybook.github.io/rl_monograph_AJK.pdf) 第 1 章。推导 1 复现控制书 3.3.1 节：最优值函数是一个线性规划的解，它的对偶变量是状态–动作的占用测度。这里回头重读第 8 周的 [6280](https://kexue.fm/archives/6280)：它从零讲的线性规划对偶，正是这一步需要的工具。推导 2 给两状态 MDP 加第二个动作，用 scipy 解线性规划，结果和值迭代一致——到这里，同一个 MDP 已经用三种方法解过，这正是本周的过关标准。

**第五步｜从精确求解到学习：DQN。** 状态太多时没法列表，就用神经网络近似 Q 函数。做 ARENA [2.1](https://learn.arena.education/chapter2_rl/01_intro_rl/)、[2.2.1](https://learn.arena.education/chapter2_rl/21_dqn/)。代码实战的调参二在 CartPole 上扫目标网络更新间隔、回放缓冲和 ε 衰减，每组至少 5 个种子——RL 的结果方差很大，这是第一次必须认真对待种子。CS224R 作业 2 第 1 题的表格 Q-learning 是 DQN 之前的一步，可以先做。

**第六步｜应用：做市 MDP。** 动手：库存 q ∈ {−2, …, 2}，报价偏移 {−1, 0, +1}，奖励是价差收入减去库存惩罚 φq²。用值迭代求最优报价，再和 [Avellaneda–Stoikov](https://www.math.nyu.edu/~avellane/HighFrequencyTrading.pdf) 的保留价格 r = s − q·γσ²(T−t) 比较方向：库存为正时应该压低报价、尽快卖出。下周用策略梯度和 PPO 解同一个问题。代码实战里的 ARENA 1.5.3（OthelloGPT）是一个旁证：模型内部能不能读出"世界状态"，正对应 MDP 里"状态"的含义。

**支线。** 优化前沿支线的 {{11215}}、{{11221}} 是"流形上的最速下降"第二、三篇（Muon + 正交、Muon + Stiefel），接上周的 11196。生成支线的 {{10047}}、{{10055}}、{{10077}} 讲信噪比与大图生成。

| 主题 | 主线 / COS 511 | 科学空间（平行读） |
|---|---|---|
| 马尔可夫链与转移矩阵 | 主线推导 2 | {{4598}} |
| 折现回报 = 生成函数 | 主线推导 3 | {{2573}}、{{2609}} |
| RL 的线性规划与对偶 | 控制书 3.3.1 节；COS 511 推导 1 | [6280](https://kexue.fm/archives/6280)（第 8 周） |
| MCMC | — | {{8062}}、{{8084}} |

### 主线

- **材料：** Chi Jin 前三讲、[Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html) 第 3–6 章
- **推导：**
  1. 【自出】‖TV − TV′‖∞ ≤ γ‖V − V′‖∞；γ = 0.9 时误差降到 1% 需要 ⌈ln 0.01/ln 0.9⌉ = 44 轮。
  2. 【自出】两状态 MDP，P = [[0.9, 0.1], [0.5, 0.5]]，r = (1, 0)，γ = 0.9。解 V = (I − γP)⁻¹r = (8.594, 7.031)，再代回 Bellman 方程验证。
  3. 【自出】（新增）生成函数视角。
     - (I − γP)⁻¹ = Σₜ γᵗPᵗ，所以 V = Σₜ γᵗPᵗr，就是"矩阵版"的生成函数在 γ 处取值。
     - 验证：奖励恒为 1 时 V = 1/(1−γ) = 10；推导 2 的两个分量都介于 0 和 10 之间。
     - 配读 [2573](https://kexue.fm/archives/2573)。
- **动手：**
  - ARENA [2.1](https://learn.arena.education/chapter2_rl/01_intro_rl/)、[2.2.1](https://learn.arena.education/chapter2_rl/21_dqn/)。
  - 【自出】做市 MDP：库存 q ∈ {−2, …, 2}，报价偏移 {−1, 0, +1}，奖励为价差收入减 φq²。用值迭代求最优报价，和 [Avellaneda–Stoikov](https://www.math.nyu.edu/~avellane/HighFrequencyTrading.pdf) 的保留价格 r = s − q·γσ²(T−t) 对比方向。

### COS 511：第 14 讲

- **材料：** 控制书第 1–3 章；2024 年 scribe [第 16 讲](https://drive.google.com/file/d/1rYVt6etAyKa9DBfnNQlKXUka-J6saobW/view)、[第 17 讲](https://drive.google.com/file/d/1AyF-5h67E_yR5haE-DYx-o4THmrtP6Za/view)；2019 年 [RL 入门笔记](https://drive.google.com/file/d/17mCf4TTTOKU6d8v2qaMAiJIJOUoXIq3v/view)；[AJK](https://rltheorybook.github.io/rl_monograph_AJK.pdf) 第 1 章
- **推导：**
  1. 【复现】把 RL 写成线性规划（控制书 3.3.1 节）。
  2. 【自出】给两状态 MDP 加第二个动作，用 scipy 解线性规划，结果和值迭代一致。

<h3 class="lab">代码实战与调参</h3>

- **调参一（验证推导 1）：** 值迭代把误差降到 1% 需要 ⌈ln 0.01/ln γ⌉ 轮：γ = 0.9、0.99、0.999 时为 44、459、4603。在做市 MDP 上实测，和公式对照。
- **调参二：** 用 [CleanRL](https://github.com/vwxyzjn/cleanrl) 的单文件 dqn.py 在 CartPole 上扫：目标网络更新间隔 {1, 500, 5000} 步 × 回放缓冲 {10³, 10⁴, 10⁵} × ε 衰减长度。每组至少 5 个种子，报告均值和置信区间（第 20 周会讲为什么必须这样做）。
- **大作业（新增）：** [CS224R 作业 2](https://cs224r.stanford.edu/material/hw2/CS224R_2026_Homework_2.pdf) 第 1 题：网格世界上的表格 Q-learning，换三种奖励设定，解释学到的路径。这一题本身就是一次"奖励设计的扫参"。
- **ARENA（新增）：** [1.5.3 OthelloGPT](https://learn.arena.education/chapter1_transformer_interp/33_othellogpt/)：用线性探针从模型内部读出棋盘状态。"模型里有没有世界状态"，问的正是 MDP 里"状态"的含义。
- **交付：** 轮数–γ 表（实测与公式）；DQN 超参网格的学习曲线，带置信带。

### 科学空间导读

:::kx
★ 4598 | 从离散的马尔可夫链推到连续时间的主方程 | 转移矩阵每一行的和为什么是 1 | 推导 2 里的 P
★ 2573 | 用生成函数求随机游走的概率 | 生成函数里的自变量 z 起什么作用 | 推导 3，γ 就是那个 z
☆ 2609 |
☆ 8062,8084,8119,8194 | 【搜出来的文本】一至四：构造一条马尔可夫链，让它的平稳分布就是目标分布
# 支线
优 11215,11221 | 流形上的最速下降：Muon + 正交、Muon + Stiefel
生 10047,10055,10077 | 信噪比与大图生成（上、下）、少走捷径更快到达
:::

### 过关

同一个 MDP 能用值迭代、线性规划、生成函数三种方式写出解；能证明值迭代收敛。

=== 14 | 策略梯度与镜像下降 | 3/15–3/21 | 约 24 小时（主线 9、COS 511 6、科学空间 ★ 3、代码实战 6）
> **引子：** 主线讲策略梯度、baseline、GAE、PPO；COS 511 第 15 讲讲线性动力系统，同时，以熵为正则的镜像下降就是 softmax 策略的乘性更新。这是两门课理论上最深的一次交汇。
>
> **科学空间这周的四篇 ★ 是一条完整的链：**
> - 重参数技巧和 log-derivative 技巧的分工：动作离散时只能用后者。
> - 可导优化和不可导优化，在"采样"这一点上统一。
> - 在概率分布空间里做优化，也就是镜像下降所在的空间。
> - 指数梯度下降，即乘性更新。
>
> 第 9 周读过的 7737 这周正式用上：最优 baseline 的公式见推导 5。
>
> **新增：** 本周主线全部内容。

### 本周学习路线

上周的值迭代需要知道转移概率，这周换一条路：不建模环境，直接对策略求梯度。路线是：先解决"采样出来的动作怎样求导"（log-derivative 技巧）→ 再解决方差太大（baseline、GAE）→ 再解决步子太大（PPO 的 clip）→ 最后从 COS 511 看，限制步长的 KL 其实就是镜像下降的几何。科学空间这周的四篇 ★ 是一条完整的链，正好对应前三步和最后一步。这是两门课理论上最深的一次交汇。

**第一步｜采样怎样求导。** 读 Sutton & Barto 第 13 章、Chi Jin 讲策略优化的几讲，配 [Policy Gradient](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) 和 [Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)。RL 的目标 J(θ) = E_π[R] 里，参数在"采样分布"上，没法直接对奖励求导。科学空间的两篇先把这个问题讲透：{{7521}} 把一般的优化写成"对参数化分布的期望"，说明这一步怎样把不可导的问题变成可导的；{{6705}} 对比两种求导办法——连续分布可以重参数化，离散分布只能用得分函数（log-derivative）或 Gumbel 技巧，所以离散动作必须用 log-derivative。推导 1 在两臂 bandit 上验证：直接求导和 log-derivative 都得 σ(1−σ)。推导 6 验证 Gumbel-max：加 Gumbel 噪声再取 argmax，选中 i 的概率正好是 πᵢ。{{9085}} 从重参数的角度讲怎样构建离散分布，是 6705 的补充。

**第二步｜方差：baseline 和 GAE。** log-derivative 估计无偏但方差很大。推导 2 证明减去 baseline 不改变期望（E[∇log π·b] = 0），θ = 0 时 b = 0.5 把方差从 0.0625 降到 0。这里回头重读第 9 周的 [7737](https://kexue.fm/archives/7737) 讲 baseline 的一节：推导 5 跟着它证明，让方差最小的 baseline 是以 ‖∇log π‖² 为权重的奖励平均；θ = 1 时用平均奖励作 baseline 方差是 0.042，最优 baseline 能降到 0。结论是 GRPO 用的组内均值不是最优 baseline，这为第 17 周埋下伏笔。[GAE](https://arxiv.org/abs/1506.02438) 第 3 节（推导 3）在单步 TD 和蒙特卡洛之间插值：λ 控制偏差和方差的取舍。然后做 [CS336 作业 5](https://github.com/stanford-cs336/assignment5-alignment) 的 baseline_calcs。代码实战的大作业 CS285 作业 2 正好系统地扫这些开关：reward-to-go、优势归一化、价值基线、GAE 的 λ。

**第三步｜步子太大：PPO。** 策略梯度更新一步太大，策略就崩了。[PPO](https://arxiv.org/abs/1707.06347) 第 3 节（推导 4）用 clip 把概率比限制在 [1−ε, 1+ε] 内。动手：做 ARENA [2.2.2](https://learn.arena.education/chapter2_rl/22_vpg/)、[2.3](https://learn.arena.education/chapter2_rl/03_ppo/)，再用 PPO 解第 13 周的做市 MDP，和值迭代的最优报价对比。代码实战里对照 CleanRL 的 PPO 逐行检查，并扫 clip ε、λ 和更新轮数，同时看 approx_kl 和 clipfrac。[CS285](https://rail.eecs.berkeley.edu/deeprlcourse/) 的课程视频可以作为这三步的第二遍讲解。

**第四步｜COS 511：为什么"限制 KL"是对的几何。** 读控制书第 4 章、scribe [第 18 讲](https://drive.google.com/file/d/17E9Zr7WgayP6D7Yy5_QJQOAHwqNeg--r/view)、2019 年[策略梯度笔记](https://drive.google.com/open?id=1_JCZTOgPTSVIQ_TTkW1omj5WFxQAzF1E) 和 AJK 中 NPG 的部分。推导 1：以 KL 为 Bregman 距离做镜像下降，得到乘性更新 xₜ₊₁,ᵢ ∝ xₜ,ᵢ·exp(−η·gₜ,ᵢ)，写成策略形式就是 π₊ ∝ π·exp(η·A)——这就是自然策略梯度，也就是第 0 周的 Hedge、第 7 周推导 2 的"熵正则 RFTL"。PPO 的 KL 约束因此不是工程上的权宜之计，而是策略空间里正确的几何。科学空间的另两篇 ★ 和这一步平行读：{{10289}} 讲在概率分布空间里做最小化，说明单纯形约束下的最优解为什么是指数形式，这也为下周的 π⋆ 打底；{{8968}} 讲指数梯度下降，也就是乘性更新，盯住它和加性更新的区别。代码实战的 COS 511 实验把它落到 3 臂 bandit 上：普通策略梯度在最优臂初始概率很小时会在平台上卡很久，乘性更新不会。{{8009}} 讲梯度下降的隐式偏置，是另一个角度。

**第五步｜COS 511：线性动力系统。** 推导 2 是控制的入门：A = [[1.1, 0], [0, 0.5]]、B = (1, 0)ᵀ，反馈 u = −Kx 让系统稳定的条件是 k₁ ∈ (0.1, 2.1)。重读第 5 周的 [10114](https://kexue.fm/archives/10114)，它用的是同一套 x′ = Ax + Bu 记号；下周的 LQR 在这里求最优的 K。

**支线。** 优化前沿支线的 {{11241}}、{{11388}} 是"流形上的最速下降"第四、五篇，后者讲对偶梯度下降，可以和 COS 511 的对偶视角对照。生成支线的 {{10617}}、{{10633}} 讲把步长作为条件输入和一致性模型。代码实战的 ARENA 2.3.2（目标误泛化）说明：奖励学对了，不等于学到了你想要的目标。

| 主题 | 主线 / COS 511 | 科学空间（平行读） |
|---|---|---|
| 不可导目标写成期望 | RL 的目标 J(θ) | {{7521}} |
| log-derivative 与 Gumbel | 主线推导 1、6 | {{6705}}、{{9085}} |
| 最优 baseline | 主线推导 2、5 | [7737](https://kexue.fm/archives/7737)（第 9 周） |
| 镜像下降 = 乘性更新 = NPG | COS 511 推导 1；AJK 的 NPG | {{10289}}、{{8968}} |

### 主线

- **材料：** Chi Jin 讲策略优化的几讲、Sutton & Barto 第 13 章、[CS285](https://rail.eecs.berkeley.edu/deeprlcourse/)、[Policy Gradient](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/)、[Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)
- **推导：**
  1. 【自出】两臂 bandit，π(a₁) = σ(θ)，r = (1, 0)：直接求导和 log-derivative 都得 ∇J = σ(1−σ)。
  2. 【自出】E[∇log π·b] = 0；θ = 0 时，不加 baseline 的方差是 0.0625，b = 0.5 把它降到 0。
  3. 【复现】GAE：λ = 0 退化为单步 TD，λ = 1 退化为蒙特卡洛（[GAE](https://arxiv.org/abs/1506.02438) 第 3 节）。
  4. 【复现】PPO 的 clip 目标（[PPO](https://arxiv.org/abs/1707.06347) 第 3 节）。
  5. 【复现·科学空间】让方差最小的 baseline 是以 ‖∇log π‖² 为权重的奖励平均（[7737](https://kexue.fm/archives/7737)）。
     - 【自出】θ = 1，σ = 0.731：用平均奖励作 baseline，方差是 0.042；最优 baseline 是 b* = 1 − σ = 0.269，这时方差为 0，梯度估计恒等于 0.197。
     - 结论：GRPO 用的组内均值不是最优 baseline，这为第 17 周埋下伏笔。
  6. 【自出】（新增）Gumbel-max。对 log πᵢ 加上独立的 Gumbel 噪声再取 argmax，选中 i 的概率正好是 πᵢ。用 π = (0.731, 0.269) 模拟 10⁶ 次验证。配读 [6705](https://kexue.fm/archives/6705)。
- **作业：** 【原题】[CS336 作业 5](https://github.com/stanford-cs336/assignment5-alignment) 的 baseline_calcs。
- **动手：** ARENA [2.2.2](https://learn.arena.education/chapter2_rl/22_vpg/)、[2.3](https://learn.arena.education/chapter2_rl/03_ppo/)；【自出】用 PPO 解第 13 周的做市 MDP，和值迭代对比。

### COS 511：第 15 讲

- **材料：** 控制书第 4 章；2024 年 scribe [第 18 讲](https://drive.google.com/file/d/17E9Zr7WgayP6D7Yy5_QJQOAHwqNeg--r/view)；2019 年[策略梯度笔记](https://drive.google.com/open?id=1_JCZTOgPTSVIQ_TTkW1omj5WFxQAzF1E)；AJK 中 NPG 的部分
- **推导：**
  1. 【自出】以 KL 为 Bregman 距离的镜像下降，得到 xₜ₊₁,ᵢ ∝ xₜ,ᵢ·exp(−η·gₜ,ᵢ)；写成策略形式就是 π₊ ∝ π·exp(η·A)。
  2. 【自出】A = [[1.1, 0], [0, 0.5]]，B = (1, 0)ᵀ。A − BK 稳定，当且仅当 k₁ ∈ (0.1, 2.1)，k₂ 任意。
- 重读第 5 周的 [10114](https://kexue.fm/archives/10114)，它用的是同一套 x′ = Ax + Bu 记号。

<h3 class="lab">代码实战与调参</h3>

- **大作业（新增）：** [CS285 作业 2](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw2.pdf)（[代码](https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/main/hw2)，配[第 3 次习题课笔记](https://rail.eecs.berkeley.edu/deeprlcourse/static/sections/section-3.pdf)）。作业自带四组扫参：
  - CartPole：批大小 × reward-to-go × 优势归一化，共 8 组；
  - HalfCheetah：有无价值基线，以及基线的步数和学习率；
  - LunarLander：GAE 的 λ ∈ {0, 0.95, 0.98, 0.99, 1}；
  - InvertedPendulum：自由调参，在 10 万步内达到回报 1000。
- **实现：** 对照 [CleanRL 的 PPO 文档](https://docs.cleanrl.dev/rl-algorithms/ppo/)和 [HF Deep RL 第 8 单元](https://huggingface.co/learn/deep-rl-course/unit8/hands-on-cleanrl)，逐行检查你在主线里写的 PPO。
- **调参：** clip ε ∈ {0.1, 0.2, 0.3} × GAE λ ∈ {0.9, 0.95, 0.99} × 每批更新轮数 {4, 10}，同时记录 approx_kl 和 clipfrac。λ 控制偏差和方差的取舍：λ → 1 是蒙特卡洛回报，无偏但方差大；λ → 0 是一步 TD，方差小，但受价值函数误差的影响。
- **COS 511 实验（推导 1：镜像下降）：** 3 臂 bandit，softmax 策略。比较普通策略梯度（直接对 logits 做梯度上升）和自然策略梯度 π₊ ∝ π·exp(η·A)，后者就是推导 1 的 KL 镜像下降，也就是 Hedge。初值让最优臂的概率很小，看普通策略梯度会不会在平台上卡很久。
- **ARENA（新增）：** [2.3.2 Goal Misgeneralization](https://learn.arena.education/chapter2_rl/032_goal_misgen/)。
- **交付：** CS285 作业 2 的报告；PPO 超参网格的回报曲线和 approx_kl 曲线。

### 科学空间导读

:::kx
顺序：6705 → 7521 → 10289 → 8968，读完回头重读 7737 讲 baseline 的那一节。
★ 6705 | 连续分布能重参数化；离散分布要么用 Gumbel 技巧，要么用得分函数 | 动作离散时为什么必须用 log-derivative | 推导 1、6
★ 7521 | 把优化写成"对参数化分布的期望" | 这一步怎样把不可导的问题变成可导的 | RL 的目标 J(θ) = E_π[R]
★ 10289 | 在概率分布空间里做最小化 | 单纯形约束下的最优解为什么是指数形式 | COS 511 推导 1，也为第 15 周的 π⋆ 打底
★ 8968 | 指数梯度下降就是乘性更新，这里用它来调学习率 | 乘性更新和加性更新的区别 | COS 511 推导 1 的 π·exp(ηA) 就是指数梯度下降
☆ 9085 |
☆ 8009 | 梯度下降的隐式偏置
# 支线
优 11241,11388 | 流形上的最速下降：Muon + 谱球面、对偶梯度下降（和 COS 511 的对偶视角对照）
生 10617,10633 | 将步长作为条件输入、分步理解一致性模型
:::

### 过关

从零推出 REINFORCE 和最优 baseline；讲清 Hedge、镜像下降、PPO 里 KL 约束三者的关系。

=== 15 | RLHF 与 LQR | 3/22–3/28 | 约 23 小时（主线 9、COS 511 5、科学空间 ★ 4、代码实战 5）
> **引子：** 主线讲 Bradley–Terry 奖励模型和带 KL 正则的 RLHF。π⋆ ∝ π_ref·exp(r/β) 就是第 0、7、14 周反复出现的那一步 Hedge 更新，这是 COS 511 对这份计划最大的回报。COS 511 第 16 讲讲 LQR。
>
> **科学空间补两块：**
> - 「熵（二）」用拉格朗日乘子求最大熵分布，得到指数族。π⋆ 是同一个计算，只是把熵换成了相对 π_ref 的 KL。
> - LoRA：梯度视角、LoRA+、LoRA-GA/Pro，再加上「低秩近似之路」讲 SVD 最优性的两篇。
>
> **新增：** RLHF 的数学；LoRA。

### 本周学习路线

这周把 RL 用到语言模型上。路线是：先有奖励（用人类偏好训练 Bradley–Terry 奖励模型）→ 再优化带 KL 正则的目标，推出最优策略 π⋆ ∝ π_ref·exp(r/β) → 认出它就是第 0、7、14 周反复出现的那一步 Hedge 更新 → 最后解决"微调太贵"，学 LoRA 和它背后的低秩近似。COS 511 第 16 讲讲 LQR，用 Riccati 方程求最优反馈。

**第一步｜奖励模型：从偏好到分数。** 看 [CME 295 第 3 讲](https://www.youtube.com/watch?v=S3bCDcJhz4s) 和 [CS336 第 15 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf)，读 [InstructGPT](https://arxiv.org/abs/2203.02155) 了解 SFT → 奖励模型 → PPO 的三阶段流程。人类给的是"哪个更好"，不是分数。推导 1 用 Bradley–Terry 模型把偏好变成分数：P(y_w ≻ y_l) = σ(r_w − r_l)，损失 −log σ(Δ) 的梯度是 −(1 − σ(Δ))——已经分对的样本梯度小，分错的梯度大。

**第二步｜带 KL 正则的最优策略。** 只追求奖励，模型会钻奖励模型的空子，所以要加一项 KL(π‖π_ref) 把它拉住。推导 2 在单纯形上用拉格朗日乘子求 max E_π[r] − β·KL(π‖π_ref)，得到 π⋆ ∝ π_ref·exp(r/β)。科学空间的 {{3552}} 先读：它用拉格朗日乘子求最大熵分布，得到指数形式；把熵换成相对 π_ref 的 KL，就是推导 2，两者是同一个计算——这正是本周的过关标准。上周的 [10289](https://kexue.fm/archives/10289) 讲过单纯形上最优解为什么是指数形式，这里是它的直接应用。π⋆ 就是 η = 1/β 的 Hedge 一步：β 越小越贪心，β = 0.1 时几乎全押在高奖励的回答上。读 [RLHF 书第 6 章](https://rlhfbook.com/c/06-policy-gradients) 和配套的[课程第 3 讲](https://rlhfbook.com/teach/course/lec3-chap6-p1/)，看实际训练怎样用策略梯度逼近这个 π⋆。动手做 [ARENA 2.4.1](https://learn.arena.education/chapter2_rl/04_rlhf/)；代码实战在一个 4 动作的玩具上用梯度上升验证闭式解，再在 ARENA 里扫 β 画"奖励–KL"前沿。

**第三步｜SFT 和 LoRA：先让模型会说话，再便宜地改它。** RLHF 之前要先做 SFT。做[作业 5 补充讲义](https://github.com/stanford-cs336/assignment5-alignment)的 SFT 部分。全参数微调太贵，[LoRA](https://arxiv.org/abs/2106.09685) 只训练一个低秩增量 ΔW = BA：推导 3 算出 d = 4096、r = 16 时只训练约 0.78% 的参数。{{9590}} 从梯度的角度解释 LoRA：它的更新相当于对全量梯度做了一次投影，对应推导 3、4。推导 4 指出初始化的不对称：B = 0 时 A 的梯度为零，第一步只有 B 在学；{{10001}} 由此推出 LoRA+——B 的学习率应远大于 A，和推导 4 平行读。代码实战从零写 LoRA，在 SmolLM2-135M 上做 SFT，扫秩和学习率，并和全参数微调比较。

**第四步｜LoRA 为什么有效：低秩近似。** LoRA 好不好用，取决于 ΔW 本身有多"低秩"。「低秩近似之路」前两篇打底：{{10366}} 用最小二乘理解伪逆，为 SVD 做准备；{{10407}} 证明 SVD 给出最优低秩近似（Eckart–Young 定理）。推导 5 用奇异值 (5, 3, 1, 0.5) 算出最优秩 2 近似的相对误差 18.8%，结论是：LoRA 的效果取决于 ΔW 的奇异值衰减得有多快。{{10847}} 定义有效秩，正好衡量这件事；{{10878}} 求 SVD 的导数。续读 {{10427}}、{{10501}}、{{10662}} 是 CR、ID、CUR 三种分解；第 18 周的谱滤波还会用到 SVD。LoRA 的改进：{{10226}}（LoRA-GA，用梯度的 SVD 初始化）、{{10266}}（LoRA-Pro）；其他参数高效方法 {{8295}}、{{9138}}、{{8764}}（P-tuning、Ladder Side-Tuning、ChildTuning）。

**第五步｜COS 511：LQR。** 读控制书第 5 章和 scribe [第 19–20 讲](https://drive.google.com/file/d/1mzm4bSKTZv26B8NzMplTtYsGW7SJ_y9x/view)。上周找的是"能稳定"的 K，这周找"代价最小"的 K。推导：标量系统 x′ = x + u、单步代价 x² + u²，Riccati 方程化为 P² − P − 1 = 0，P = 1.618（黄金比例），最优增益 0.618。代码实战用 Riccati 迭代验证，并扫控制代价 R，看控制力度怎样变化。LQR 和 RLHF 的结构相同：都是在"目标"和"代价或偏离"之间取平衡，β 和 R 是同一类旋钮。

**支线。** 优化前沿支线的 {{11777}}、{{11864}} 是"流形上的最速下降"第六、七篇。生成支线的 {{10711}}、{{10958}}、{{11428}} 讲用 DDPM 离散编码、MeanFlow、预测数据而非噪声。

| 主题 | 主线 / COS 511 | 科学空间（平行读） |
|---|---|---|
| 最大熵与 π⋆ | 主线推导 2；RLHF 书第 6 章 | {{3552}}、[10289](https://kexue.fm/archives/10289)（第 14 周） |
| LoRA 的梯度视角 | 主线推导 3–4；LoRA 论文 | {{9590}}、{{10001}} |
| 最优低秩近似 | 主线推导 5 | {{10366}}、{{10407}}、{{10847}} |

### 主线

- **材料：** [CME 295 第 3 讲](https://www.youtube.com/watch?v=S3bCDcJhz4s)、[CS336 第 15 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf)、[InstructGPT](https://arxiv.org/abs/2203.02155)、[LoRA](https://arxiv.org/abs/2106.09685)、[RLHF 书第 6 章](https://rlhfbook.com/c/06-policy-gradients)、[课程第 3 讲](https://rlhfbook.com/teach/course/lec3-chap6-p1/)
- **推导：**
  1. 【自出】Bradley–Terry：P(y_w ≻ y_l) = σ(r_w − r_l)，损失 −log σ(Δ) 对 Δ 的梯度是 −(1 − σ(Δ))。
  2. 【自出】在单纯形上用拉格朗日乘子求 max E_π[r] − β·KL(π‖π_ref)，得 π⋆ ∝ π_ref·exp(r/β)。π_ref = (½, ½)、r = (1, 0)：β = 1 时为 (0.731, 0.269)，β = 0.1 时约为 (0.99995, 0.00005)。指出它就是 η = 1/β 的 Hedge 一步。先读 [3552](https://kexue.fm/archives/3552) 的最大熵求解，再把熵换成 KL 重做一遍。
  3. 【自出】d = 4096、r = 16 时，LoRA 训练 131,072 个参数，约占 0.78%。
  4. 【自出】LoRA 初始化：B = 0 时 ∂L/∂A = Bᵀ(∂L/∂W′) = 0，第一步只有 B 在学。配读 [10001](https://kexue.fm/archives/10001)。
  5. 【自出】（新增）Eckart–Young 定理。奇异值为 (5, 3, 1, 0.5) 的矩阵：
     - 最优秩 2 近似的 Frobenius 误差是 √(1² + 0.5²) = 1.118，相对误差 18.8%。
     - LoRA 的效果取决于"更新量 ΔW 的奇异值衰减得有多快"。
     - 配读 [10407](https://kexue.fm/archives/10407)。
- **作业：** 【原题】[作业 5 补充讲义](https://github.com/stanford-cs336/assignment5-alignment)的 SFT 部分。
- **动手：** [ARENA 2.4.1](https://learn.arena.education/chapter2_rl/04_rlhf/)

### COS 511：第 16 讲

- **材料：** 控制书第 5 章；2024 年 scribe [第 19–20 讲](https://drive.google.com/file/d/1mzm4bSKTZv26B8NzMplTtYsGW7SJ_y9x/view)
- **推导：** 【自出】标量 LQR：x′ = x + u，单步代价 x² + u²。Riccati 方程化为 P² − P − 1 = 0，P = 1.618；最优增益 K = P/(1+P) = 0.618，闭环系数 0.382。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 从零写 LoRA（[Raschka 的从零系列](https://sebastianraschka.com/from-scratch/)里有 LoRA 和 DoRA），在 [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) 上做 SFT，用 [smol-course](https://huggingface.co/learn/smol-course/) 指令微调单元里 TRL 的结果作对照。
- **调参一：** LoRA 秩 r ∈ {4, 16, 64} × 学习率 {1e-4, 3e-4, 1e-3}，α/r 固定，再和全参数微调比较。记下每组可训练参数的比例。
- **调参二（验证 π⋆ ∝ π_ref·exp(r/β)）：** 4 个动作，π_ref 均匀，r = (1, 0.5, 0, 0)。闭式解：
  - β = 0.1：π⋆ = (0.993, 0.007, 0, 0)，E[r] = 0.997，KL = 1.345。
  - β = 1：π⋆ = (0.427, 0.259, 0.157, 0.157)，E[r] = 0.556，KL = 0.092。
  - 用梯度上升直接优化 E[r] − β·KL，确认收敛到闭式解，且目标值等于 β·log Z。
  - 然后在 ARENA 2.4.1 里扫 KL 系数 β ∈ {0.01, 0.1, 0.5}，画"奖励–KL"前沿。
- **COS 511 实验（LQR）：** 标量 A = B = Q = R = 1，Riccati 迭代收敛到 P = 1.618（黄金比例），增益 0.618。再扫 R ∈ {0.1, 1, 10}，看控制力度怎样随控制代价变化。
- **选做：** [UIUC ECE 498JH](https://courses.grainger.illinois.edu/ECE498JH) 的后训练 MP。
- **交付：** LoRA 秩–损失表；奖励–KL 前沿图。

### 科学空间导读

:::kx
顺序：3552（配推导 2）→ 10366 → 10407（配推导 5）→ 9590 → 10001（配推导 4）。
★ 3552 | 用拉格朗日乘子求最大熵分布 | 指数形式是从哪一步来的 | 推导 2
★ 10366 | 用最小二乘的视角理解伪逆 | 伪逆为什么是"最优解" | 为下一篇的 SVD 打底
★ 10407 | SVD 给出最优低秩近似 | Eckart–Young 定理的证明 | 推导 5；第 18 周谱滤波还会用
★ 9590 | 从梯度的角度看 LoRA 等价于什么 | LoRA 的更新相当于对全量梯度做了一次投影 | 推导 3、4
★ 10001 | LoRA+：B 的学习率应远大于 A | 不对称是从哪里来的 | 推导 4
# LoRA 与参数高效微调
☆ 10226 | LoRA-GA，用梯度的 SVD 来初始化
☆ 10266 | LoRA-Pro
☆ 8295,9138,8764 | P-tuning、Ladder Side-Tuning、ChildTuning
# 低秩近似续读
☆ 10427,10501,10662 | 低秩近似之路（三）CR、（四）ID、（五）CUR
☆ 10847 | 衡量 ΔW 实际上"有多低秩"
☆ 10878 |
# 支线
优 11777,11864 | 流形上的最速下降：Muon + 双旋转、Stiefel 的解析解
生 10711,10958,11428 | 用 DDPM 来离散编码、MeanFlow、预测数据而非噪声
:::

### 过关

三行推出 π⋆，并指出它和最大熵分布是同一个计算。

=== 16 | DPO 与在线控制 | 3/29–4/4 | 约 22 小时（主线 9、COS 511 5、科学空间 ★ 3、代码实战 5）
> **引子：** 主线讲幻觉、RAG、DPO；COS 511 第 17 讲讲 GPC。两者用的是同一个技巧：换一种参数化，让问题变得好解。DPO 把奖励换成策略的对数比，GPC 把控制器换成扰动反馈。
>
> **科学空间补三块：**
> - **DPO 的损失函数早就在他的博客里出现过。** 「多标签 Softmax+交叉熵」和 CoSENT 都是"正样本分数要高于负样本"的排序损失，只有一对样本时，它们就是 Bradley–Terry/DPO 损失（推导 3）。
> - **幻觉：** 交叉熵过度自信。
> - **RAG 的检索端：** SimBERT、CoSENT、BERT-whitening，以及前缀树约束下的生成式检索。
>
> 检索部分的 ☆ 是一套句向量方法，做 RAG 时当手册查。
>
> **新增：** DPO。

### 本周学习路线

上周的 RLHF 要先训奖励模型、再跑 PPO，链条长、不稳定。这周的 DPO 用一个代数技巧把两步合成一步。路线是：先从上周的 π⋆ 反解出奖励，推出 DPO 损失 → 认出它和苏剑林博客里早就有的排序损失是同一族 → 再看对齐要解决的实际问题：幻觉和奖励被钻空子 → 最后是 RAG 的检索端。COS 511 第 17 讲讲 GPC（在线控制），和 DPO 用的是同一个思路：换一种参数化，让问题变得好解——DPO 把奖励换成策略的对数比，GPC 把控制器换成扰动反馈。

**第一步｜推出 DPO。** 读 [DPO](https://arxiv.org/abs/2305.18290) 第 4 节。推导 1：上周得到 π⋆ ∝ π_ref·exp(r/β)，反过来解出 r = β·log(π⋆/π_ref) + β·log Z；代入 Bradley–Terry 模型，两个回答共享同一个 Z，配分函数相消，剩下一个只含策略的损失。这一步把"训奖励模型 + RL"变成了"直接做分类"。推导 2 代一组数：β = 0.1、被选回答对数比 0.5、被拒回答 −0.3，损失 0.654。然后做作业 5 补充讲义的 dpo_loss 和 DPO 训练，以及 [ARENA 2.4.3](https://learn.arena.education/chapter2_rl/043_rlaif/)。代码实战用 TRL 的 DPOTrainer 和自己写的 dpo_loss 逐 batch 对齐，再扫 β，同时看 margin、chosen 的对数概率和 KL——margin 变大不等于 chosen 变得更可能。

**第二步｜DPO 的损失早就在博客里出现过。** 推导 3 把它和两篇 ★ 接起来，平行读：{{7359}} 把"Softmax + 交叉熵"推广到多标签，目标是"所有正类分数大于所有负类分数"，用 logsumexp 把所有正负对汇总成一个损失；{{8847}} 的 CoSENT 用排序式损失直接优化余弦相似度，只关心相对顺序、不关心绝对值。只有一个正样本和一个负样本时，这个损失就是 −log σ(s_w − s_l)，即 Bradley–Terry；再令 s = β·log(π/π_ref) 就是 DPO。同族的变体：{{9064}} 是软标签版本，对应偏好强度不同的情形；{{11784}} 强制正类比负类至少高出一个间隔；{{8656}} 从三角不等式推出 Margin Softmax；{{9797}} 用最优传输设计分类损失；{{11854}} 问"除了交叉熵，LM 损失还能是什么"，和 DPO"换一个训练目标"的思路对照着读。

**第三步｜对齐要解决什么：幻觉和奖励被钻空子。** 看 [Schulman 讲座](https://news.berkeley.edu/2023/04/24/berkeley-talks-chatgpt-developer-john-schulman/)，读 [幻觉](https://lilianweng.github.io/posts/2024-07-07-hallucination/) 和 [Reward Hacking](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) 两篇。{{9526}} 从训练目标解释幻觉的一个来源：交叉熵会把模型推向过度自信，于是"错得很肯定"——对应第 10 讲第 64–73 页。Reward hacking 则说明为什么上周和这周都离不开那项 KL。代码实战里的 ARENA 1.3.1 线性探针，可以用来看模型内部是否"知道"自己在编。

**第四步｜RAG 的检索端。** 减少幻觉的另一条路是让模型查资料（第 10 讲第 74–77 页）。{{7427}} 的 SimBERT 让一个模型同时做检索和生成，盯住检索向量是怎么训练的；{{8802}} 给出另一种做法：用前缀树约束解码，只允许生成库里存在的条目，从根本上避免编造（生成式检索）。句向量方法当手册查：{{8454}}、{{8541}}（SimBERTv2 / RoFormer-Sim），{{8069}}、{{9079}}（BERT-whitening），{{8321}}、{{8348}}（评测和 SimCSE），{{8860}}、{{9341}}（CoSENT 续篇），{{9336}}（用 CUR 分解加速，接上周的低秩近似），{{9368}}、{{7388}}（测地线距离、序列相似度）。对比学习有两个训练细节：{{8471}} 说明批内负样本让梯度累积不再等价（对照第 12 周的 8634），{{8586}} 发现小批次效果差可能来自浮点误差。

**第五步｜COS 511：GPC。** 读控制书第 6–7 章和 2019 年[基于模型的 RL 笔记](https://drive.google.com/open?id=1R1AqLAqJtIX2D9Kon4BAL3TtLXnX_C9L)。LQR 假设噪声是随机的，扰动是对抗的时候怎么办？推导 1：把控制器写成 uₜ = −Kxₜ + Σᵢ Mᵢ·wₜ₋ᵢ，状态关于 M 是线性的，二次代价关于 M 是凸的——于是在线控制变成了一个 OCO 问题，前 15 周的工具全都能用。推导 2 复现 GPC 的 regret 界。代码实战在正弦扰动下比较固定 LQR 增益和 GPC 的累积代价。

**支线。** NLP 支线的 {{8373}}、{{8877}}、{{8888}}、{{8926}} 是 GlobalPointer 与 GPLinker，讲信息抽取，是 RAG 的结构化端。生成支线的 {{7343}}、{{7574}}、{{8475}}、{{8404}}、{{8791}} 是 VAE 的几个进阶版本。

| 主题 | 主线 / COS 511 | 科学空间（平行读） |
|---|---|---|
| 排序损失 = Bradley–Terry = DPO | 主线推导 1、3；DPO 第 4 节 | {{7359}}、{{8847}}、{{9064}} |
| 过度自信与幻觉 | Lilian《幻觉》；第 10 讲第 64–73 页 | {{9526}} |
| RAG 检索端 | 第 10 讲第 74–77 页 | {{7427}}、{{8802}} |

### 主线

- **材料：** [DPO](https://arxiv.org/abs/2305.18290)、[Schulman 讲座](https://news.berkeley.edu/2023/04/24/berkeley-talks-chatgpt-developer-john-schulman/)、[幻觉](https://lilianweng.github.io/posts/2024-07-07-hallucination/)、[Reward Hacking](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)
- **推导：**
  1. 【复现】从 π⋆ 反解出 r，代入 Bradley–Terry 模型，配分函数相消，得到 DPO 损失（DPO 第 4 节）。
  2. 【自出】β = 0.1，被选回答对数比 0.5、被拒回答 −0.3，DPO 损失 = −log σ(0.08) = 0.654。
  3. 【自出】（新增）排序损失的统一。
     - 苏剑林的多标签损失有一种成对形式：log(1 + Σ_{负 i, 正 j} e^(sᵢ − sⱼ))。
     - 只有一个正样本 w、一个负样本 l 时，它等于 log(1 + e^(s_l − s_w)) = −log σ(s_w − s_l)，正好是 Bradley–Terry 损失。
     - 再令 s = β·log(π/π_ref)，就得到 DPO。
     - 配读 [7359](https://kexue.fm/archives/7359)、[8847](https://kexue.fm/archives/8847)。
- **作业：** 【原题】作业 5 补充讲义的 dpo_loss 和 DPO 训练。
- **动手：** [ARENA 2.4.3](https://learn.arena.education/chapter2_rl/043_rlaif/)

### COS 511：第 17 讲

- **材料：** 控制书第 6–7 章；2019 年[基于模型的 RL 笔记](https://drive.google.com/open?id=1R1AqLAqJtIX2D9Kon4BAL3TtLXnX_C9L)
- **推导：**
  1. 【自出】控制器写成 uₜ = −Kxₜ + Σᵢ Mᵢ·wₜ₋ᵢ，证明 xₜ 关于 M 是线性的，所以二次代价关于 M 是凸的。
  2. 【复现】GPC 的 regret 界（控制书第 7 章）。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 用 [TRL 的 DPOTrainer](https://huggingface.co/docs/trl/main/en/dpo_trainer) 在第 15 周的 SFT 模型上做 DPO，并和你在作业 5 里从零写的 dpo_loss 逐个 batch 对齐数值。
- **调参：** β ∈ {0.01, 0.1, 0.5} × 三档学习率。记录：
  - chosen 和 rejected 的隐式奖励 β·log(π/π_ref)，以及两者之差（margin）；
  - KL(π‖π_ref)；
  - chosen 回答本身的对数概率是不是也在下降——margin 变大，不等于 chosen 变得更可能。
  - 再换 TRL 支持的其他损失（如 IPO）各跑一次。
- **COS 511 实验（在线控制）：** x′ = 0.9x + u + w，扰动 w 取正弦序列而不是随机噪声。比较固定 LQR 增益和控制书里基于扰动的在线控制器（GPC）的累积代价。
- **ARENA（新增）：** [1.3.1 Linear Probes](https://learn.arena.education/chapter1_transformer_interp/11_probing/)：逐层训练线性探针，L2 正则 ∈ {10⁻⁴, 10⁻², 1}，看信息在哪一层最"线性可读"。
- **交付：** β 扫描下的 margin、chosen 对数概率、KL 三条曲线。

### 科学空间导读

:::kx
顺序：7359 → 8847（配推导 3）→ 9526（幻觉）→ 7427 → 8802（检索）。
★ 7359 | 损失函数的目标是"所有正类分数大于所有负类分数" | logsumexp 怎样把"所有正负对"汇总成一个损失 | 推导 3
★ 8847 | 用排序式损失直接优化余弦相似度 | 损失只关心相对顺序，不关心绝对值。DPO 也是如此 | 推导 3
★ 9526 | 交叉熵会把模型推向过度自信 | 为什么过度自信会让模型"错得很肯定" | 第 10 讲第 64–73 页的幻觉
★ 7427 | 一个模型同时做检索和生成 | 检索向量是怎么训练出来的 | 第 10 讲第 74–77 页的 RAG 检索端
★ 8802 | 用前缀树约束解码，只允许生成库里存在的条目 | 约束解码怎样从根本上避免"编造" | RAG 的另一种做法：生成式检索
# 句向量与检索
☆ 8454,8541 | SimBERTv2 与 RoFormer-Sim
☆ 8069 | BERT-whitening
☆ 9079 |
☆ 8321,8348 | 无监督语义相似度评测、SimCSE 补充实验
☆ 8471 | 批内负样本让梯度累积不再等价
☆ 8586 |
☆ 8860,9341 | CoSENT（二）（三）
☆ 9336 |
☆ 9368 |
☆ 7388 |
# 损失函数
☆ 11854 | 和 DPO"换一个训练目标"的思路对照着读
☆ 9797 |
☆ 8656 |
☆ 9064 | 推导 3 的软标签推广，对应偏好强度不同的情形
☆ 11784 | 保证正类分数比负类至少高出 m
# 支线
N 8373,8877,8888,8926 | GlobalPointer 与 GPLinker：信息抽取，RAG 的结构化端
生 7343,7574,8475,8404,8791 | EAE、NVAE、UniVAE、vMF-VAE、VAE 估计样本概率密度
:::

### 过关

写出 DPO 损失；说清它和 CoSENT、多标签交叉熵是同一族损失；说清 GPC 为什么能用 OCO 解。
