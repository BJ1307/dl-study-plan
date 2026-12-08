=== 8 | 训练、KV cache 实现与博弈 | 2/1–2/7 | 约 24 小时（主线 10、COS 511 5、科学空间 ★ 3、代码实战 6）
> **引子：** 主线动手：训练、消融、实现 KV cache 和 GQA。COS 511 第 10 讲：两个无悔玩家的平均策略收敛到均衡。
>
> **科学空间配实战：**
> - DyT 配"去掉 RMSNorm"的消融。
> - QK-Clip 讲 MaxLogit 爆炸，你去掉 Norm 以后很可能碰上。
> - Muon 指南给出可以直接照着做的设置。
> - 博弈这边：「从 Wasserstein 距离、对偶理论到 WGAN」从零讲线性规划对偶；「从动力学角度看优化算法（四）」把 GAN 训练写成两人博弈的梯度动力学，正好配推导 3。
>
> ☆ 大多是训练技巧，碰到问题时当手册查。
>
> **新增：** 本周主线全部内容。

### 主线

- **动手：**
  1. 作业 1 第 5–7 节：在 TinyStories 上训练，做四组消融（去掉 RMSNorm、Post-norm、去掉位置编码、SwiGLU 换 SiLU）。选做（新增）：RMSNorm 换成 DyT；AdamW 与 Muon 对比。
  2. 【自出】实现 KV cache，断言输出一致，画每个 token 的耗时随上下文长度的变化。
  3. 【自出】改成 GQA，验证显存按"头数 ÷ KV 头数"下降。
  4. [ARENA 1.2](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/)。
  5. 【自出】（新增）Muon 的学习率换算。按 [11416](https://kexue.fm/archives/11416) 的做法，把 Muon 每步更新的 RMS 对齐到 Adam 的约 0.2（[11267](https://kexue.fm/archives/11267)）。
     - 对 m×n 的矩阵，UVᵀ 的 Frobenius 范数是 √min(m,n)，所以它的 RMS = 1/√max(m,n)。
     - 要让 RMS = 0.2，缩放系数取 0.2·√max(m,n)；768×3072 的矩阵约为 11.1。
- **阅读：** [Mathematical Framework](https://transformer-circuits.pub/2021/framework/index.html)、[Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
- **自测：** 【原题】[CME 295 期中](https://cme295.stanford.edu/exams/fall26-cme295-midterm.pdf)，对照[答案](https://cme295.stanford.edu/exams/fall26-cme295-midterm-solutions.pdf)。

### COS 511：第 10 讲

- **材料：** OCO 书第 8 章；2024 年 scribe [第 9 讲](https://drive.google.com/file/d/1KOjdH9WOZcnQCKV7I8bNqLX2xKcCmmpn/view)、[第 10 讲](https://drive.google.com/file/d/1jjeJj-2IzlDANhRsvBHFEGOHCnzzX-Si/view)
- **推导：**
  1. 【复现】用 regret 证明极小极大定理：两个玩家的平均策略构成 (R₁+R₂)/T 近似均衡（OCO 书 8.3 节）。
  2. 【自出】matching pennies 和石头剪刀布：两边用 η = 0.1 的 Hedge 对打 10⁴ 轮，平均策略收敛到均匀分布。
  3. 【自出】（新增）把推导 2 换成"同时做梯度下降-上升"：f(x, y) = xy，步长 η。
     - 一步更新是 (x, y) ← (x − ηy, y + ηx)，矩阵 [[1, −η], [η, 1]] 的特征值模长是 √(1+η²) > 1，所以轨迹向外螺旋发散。
     - 但平均策略仍然会收敛。这就是 GAN 训练不稳定、而 COS 511 只证明平均策略收敛的原因。
     - 配读 [6583](https://kexue.fm/archives/6583)。

<h3 class="lab">代码实战与调参</h3>

- **调参一：** [CS336 作业 1](https://github.com/stanford-cs336/assignment1-basics) 自带的 learning_rate 和 batch_size_experiment 两题。
  - 学习率按 3 倍间隔，从很小一直扫到发散，检验"最优学习率就在发散边缘附近"这句经验之谈。
  - 批大小从 1 扫到显存上限，每个批大小重新调学习率，和第 9 周推导 3 的 η*(B) 对照。
- **训练里程碑 1（选做，但推荐）：** 复现 GPT-2 124M。
  - 两条路：[build-nanogpt](https://github.com/karpathy/build-nanogpt)（PyTorch，配 Karpathy 的 4 小时视频），或 [llm.c](https://github.com/karpathy/llm.c)（C/CUDA）。[llm.c 讨论 #481](https://github.com/karpathy/llm.c/discussions/481) 记录了在 8×A100 上约 90 分钟、约 20 美元跑完的过程。
  - 在第 6 周准备好的 FineWeb-Edu 上训练，用 HellaSwag 评估。
  - 之后读 [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) 的速通记录，看 Muon 等每项改动各省了多少时间。
- **COS 511 实验（博弈）：** f(x, y) = xy，x 下降、y 上升，η = 0.1，从 (1, 1) 出发。我用代码跑出的结果：
  - 无约束、同时更新：每步半径乘 √(1 + η²)，100 步后是 1.645 倍。平均迭代也不收敛。原因是梯度无界，无悔定理的前提（有界域）不成立。
  - 投影到 [−1, 1]² 再同时更新：最后一步一直贴着边界（范数约 1.02），平均迭代却收敛到 0，1000 步后 0.016，10⁴ 步后 0.0018。这正是第 10 讲说的"收敛的是平均，不是最后一步"。
  - 乐观梯度（OGDA，无约束）：最后一步本身收敛，1000 步后半径 0.0089。
- **ARENA（新增）：** [1.4.1 Indirect Object Identification](https://learn.arena.education/chapter1_transformer_interp/21_ioi/)，接着 1.2 做电路分析；[0.5.2 GANs](https://learn.arena.education/chapter0_fundamentals/52_gans/)，GAN 就是一个两人博弈，扫判别器与生成器的学习率比 {1, 2, 4}，观察振荡和模式坍塌。
- **选做：** [UIUC ECE 498JH](https://courses.grainger.illinois.edu/ECE498JH) 的预训练 MP。
- **交付：** 学习率–损失曲线（标出发散点）；GPT-2 124M 的 HellaSwag 曲线（如果做了）；三种博弈动力学的轨迹图。

### 科学空间导读

:::kx
顺序：11416 → 10831 → 11126（配消融实验）→ 6280（配 COS 511）。
★ 11416 | 几个 Muon 版本的区别、学习率怎么缩放、哪些参数不该用 Muon | 嵌入层和输出层为什么仍用 Adam | 动手 1、5
★ 10831 | DyT 的由来 | tanh 怎样模仿 LayerNorm 的梯度行为 | 动手 1 的"去掉 RMSNorm"
★ 11126 | 抑制注意力 MaxLogit 爆炸，Kimi K2 的训练靠它稳住 | 只在 logit 超过阈值时才缩放 Q、K 权重 | 去掉 Norm 后 loss 发散时的诊断思路
★ 6280 | 从线性规划对偶推出 WGAN | 原问题和对偶问题怎样构成极小极大 | COS 511 推导 1；第 13 周把 MDP 写成线性规划时会再用
# 博弈与对偶
☆ 6583 | GAN 训练的博弈动力学，配推导 3
☆ 6016 | 用 Fenchel 对偶把散度写成极小极大
# 训练稳定性
☆ 10657 |
☆ 11664 | 用注意力聚合各层输出，代替简单相加的残差
☆ 9736 |
# MoE 续读
☆ 11619 | 把负载均衡当作最优分配问题
☆ 11626 |
☆ 11760 |
☆ 11782 | Router 用 Softmax 还是 Sigmoid
☆ 11750 |
# 权重衰减与 Adam
☆ 11307,11404 | 权重 RMS 和学习率、权重衰减的关系
☆ 11459 |
☆ 11593 |
☆ 11875 |
☆ 7681 |
# 优化器动力学
☆ 9344 |
☆ 7787 | 隐式梯度正则
☆ 7980 |
☆ 6869 |
# 正则化
☆ 7643 | Flooding
☆ 4521 |
☆ 8496 | R-Drop
# 支线
生 6387,6409,7210,6214 | 巧断梯度、O-GAN、Designing GANs、BiGAN-QP
:::

### 过关

讲清 induction head 的机制；能说清梯度下降-上升为什么发散，而平均策略照样收敛；能用 regret 证明极小极大定理。

=== 9 | 自己做 scaling law 与 bandit | 2/8–2/14 | 约 23 小时（主线 9、COS 511 5、科学空间 ★ 4、代码实战 5）
> **引子：** 主线自建一次 IsoFLOP 实验。COS 511 第 11 讲进入 bandit。
>
> **科学空间这周有三处关键帮助：**
> - 每个尺寸的模型都要调到合适的学习率，否则拟合出来的不是 scaling law，而是"调参好坏"。MuP 解决的就是小模型的超参怎样迁移到大模型。
> - 批大小和学习率的关系有一个公式（推导 3）。
> - 「殊途同归的策略梯度与零阶优化」把零阶梯度估计（也就是 FKM）和策略梯度证成一回事，是本周和第 14 周之间的桥。
>
> **新增：** 自建 scaling law 实验。

### 主线

- **动手：** 【自出】3 个算力预算 × 5 个模型尺寸，拟合 N_opt ∝ Cᵃ，外推后再实际训练检验。学习率按 MuP 迁移。
- **推导：**
  1. 【自出】C = 10¹⁵ 时最优是 500 万参数，C = 10¹⁷ 时是 5000 万参数，求得 a = 0.5。
  2. 【自出】斜率的标准误是 0.05 时，外推到 100 倍算力，2σ 误差是 100^0.1 ≈ 1.585 倍，也就是 ±58%。
  3. 【复现·科学空间】η* ≈ η_max/(1 + B_noise/B)（[10542](https://kexue.fm/archives/10542)，原始结果见 [arXiv 1812.06162](https://arxiv.org/abs/1812.06162)）。
     - 【自出】B_noise = 256 时：B = 64 得 0.2·η_max，B = 256 得 0.5，B = 4096 得 0.941。
  4. 【自出】（新增）MuP 的宽度缩放。基准宽度 256 时 Adam 的最优学习率是 3×10⁻³；按 MuP，隐层矩阵的学习率与宽度成反比，宽度 1024 时应取 7.5×10⁻⁴。配读 [10770](https://kexue.fm/archives/10770)。
- **阅读：** [CS336 第 11 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf)；Lilian《Scaling Laws, Carefully》中讲拟合陷阱的一节

### COS 511：第 11 讲

- **材料：** OCO 书第 6 章；2024 年 scribe [第 11 讲](https://drive.google.com/file/d/1gAD1POkjSici2ZORys3nesseAqNZXar0/view)
- **推导：**
  1. 【复现】EXP3 的 regret 是 O(√(T·N·log N))（OCO 书 6.2 节）。
  2. 【复现】单点梯度估计 (n/δ)·E[f(x+δu)·u]（OCO 书 6.4 节）。
  3. 【自出】一维 f = x²，u = ±1 时，单点估计是精确无偏的，期望等于 2x。
  4. 【复现·科学空间】零阶梯度 E[(f(x+εu) − f(x))·u/ε]，减去 f(x) 不改变期望（[7737](https://kexue.fm/archives/7737)）。
  5. 【自出】（新增）baseline 的威力。第 3 题取 x = 1、δ = 0.1：不减 baseline 时方差是 [(x+δ)⁴ + (x−δ)⁴]/(2δ²) − 4x² = 102.01；减去 f(x) 后两个取值是 2x ± δ，方差只有 0.01，降了约一万倍。
- **作业：** 【原题】2019 年[作业 3](https://drive.google.com/file/d/1Sfa-REyAWfslK_8AtEJjzfeL5AW0JL9J/view)。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 在自建 scaling law 之前，先做 μP 的 coordinate check（[microsoft/mup](https://github.com/microsoft/mup)）：宽度取 {128, 256, 512, 1024}，训练前几步各层激活的 RMS 在 μP 下应不随宽度变化，在标准参数化下会随宽度增大。
- **调参一（验证推导 4）：** 在标准参数化和 μP 下各扫"学习率 × 宽度"，画损失对 log 学习率的曲线族。预期：标准参数化下最优学习率随宽度左移，μP 下基本不动（[Tensor Programs V](https://arxiv.org/abs/2203.03466) 图 1）。
- **COS 511 实验（把调参当 bandit）：** 实现 successive halving，即 [Hyperband](https://arxiv.org/abs/1603.06560) 的内层。
  - 27 个学习率配置，每轮淘汰 2/3，留下的预算 ×3。
  - 总预算 108 个单位；全部训满要 729 个单位，省 6.75 倍。
  - 检验它选出的配置和全网格选出的是否一致。
- **ARENA（新增）：** [1.5.2 Grokking](https://learn.arena.education/chapter1_transformer_interp/32_grokking/)：权重衰减 λ ∈ {0, 0.3, 1} × 训练集比例 {0.3, 0.5, 0.7}，记录测试准确率突然跃升的步数；看 λ = 0 时还会不会 grok。
- **交付：** μP 与标准参数化的学习率迁移图；successive halving 和全网格的对比表。

### 科学空间导读

:::kx
顺序：10770 → 10795（MuP）→ 10542 → 11879（学习率）→ 7737（配 COS 511）。
★ 10770 | 让超参数在模型宽度变化时保持最优 | 前向、反向、更新三种量级各自要求什么缩放 | 推导 4
★ 10795 | 用谱范数条件重新表述 MuP | 它和第 7 周 Muon 的谱范数视角其实是同一件事 | 推导 4
★ 10542 | SGD 的二阶展开给出 η*(B)；Adam 是另一种情形 | B_noise 的定义 | 推导 3
★ 11879 | 分阶段训练时学习率怎么排 | 它和 WSD 调度的关系 | 动手里每个模型的训练调度
★ 7737 | 两种不可导优化的梯度方向本质相同 | baseline 怎样降方差，以及最优 baseline 是什么（第 14 周推导 5 会用） | COS 511 推导 4、5
# 学习率调度
☆ 11540 |
☆ 11885 |
☆ 12010 | 把训练简化成一维微分方程，再用变分法求最佳调度
# MuP 深入
☆ 10563 |
☆ 11335 | MuP 用到的 √n + √m 就来自这里
☆ 11736 |
☆ 11340,11605,11647,11729 | MuP之上 1–4
☆ 11772 |
☆ 11985 |
# 支线
生 9280,9305,9370,9379 | "硬刚"扩散 ODE、从万有引力到扩散、构建 ODE 的一般步骤（上、中）
:::

### 过关

说清 IsoFLOP 实验里为什么必须用 MuP 或逐个调学习率；能说清外推 100 倍算力时误差会被放大多少；能推出 baseline 降方差的那个数。

=== 10 | GPU 与 FlashAttention | 2/15–2/21 | 约 21 小时（主线 10、COS 511 4、科学空间 ★ 2、代码实战 5）
> **引子：** 系统部分开始：roofline 和 FlashAttention。COS 511 第 12 讲继续讲 bandit 凸优化，可以放轻。
>
> 科学空间在系统方面文章不多，但有两篇正好对口：
> - 「线性 Transformer 应该不是你要等的那个模型」用 FLOPs 的账说明，常见长度下线性注意力并不更快，推导 4 用 roofline 检验它。
> - 「低精度 Attention」配 CS336 的 mixed_precision_accumulation 题。
>
> 这是全计划较轻的一周，可以补读第 5 周积压的 ☆。
>
> **新增：** 本周全部内容。

### 主线

- **材料：** Tri Dao [第 1 周](https://tridao.me/cos597a/COS597A_lec1.pdf)、[第 3 周](https://tridao.me/cos597a/COS597A_week3%20-%20Scaling%20on%20GPUs.pdf)；[CS336 第 5 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_05.pdf)、[第 6 讲](https://cs336.stanford.edu/lectures/?trace=lecture_06)；[Go Brrrr](https://horace.io/brrr_intro.html)、[GPU 章](https://jax-ml.github.io/scaling-book/gpus/)、[Roofline 章](https://jax-ml.github.io/scaling-book/roofline)、[GPU MODE](https://github.com/gpu-mode/lectures)
- **推导：**
  1. 【自出】批大小 B 的解码矩阵乘，算术强度约等于 B；H100 约 989 TFLOPS、3.35 TB/s（近似值），拐点约 295。
  2. 【自出】online softmax：分数 [2, 4] 分两块处理，处理第二块时旧分母和输出乘以 e^(2−4)，最终权重 [0.119, 0.881]，与一次算完相同。
  3. 【复现】FlashAttention 的显存读写量：标准注意力是 Θ(Nd + N²)，FlashAttention 是 Θ(N²d²/M)（[FlashAttention](https://arxiv.org/abs/2205.14135) 定理 2）。
  4. 【自出】（新增）每层、每个 token 的 FLOPs：
     - 投影 8d²，宽 4d 的 FFN 16d²，合计 24d²；QKᵀ 和 AV 合计 4nd。
     - 4nd > 24d² 等价于 n > 6d：d = 768 时约 4600，d = 4096 时约 24,600。
     - 配读 [8610](https://kexue.fm/archives/8610)。
  5. 【自出】（新增）bf16 累加误差。bf16 有 8 位有效位，相对精度约 2⁻⁸ ≈ 0.0039。
     - 用 bf16 把 4096 个 1.0 逐个累加：和到 256 时，最小间隔是 2，再加 1.0 恰好是半个间隔；按"就近舍入、平局取偶"的规则舍回 256。所以结果卡在 256（已用代码模拟验证）。
     - 这就是作业里 mixed_precision_accumulation 要求用 fp32 累加的原因。配读 [11371](https://kexue.fm/archives/11371)。
- **作业：** 【原题】[CS336 作业 2](https://github.com/stanford-cs336/assignment2-systems) 前 4 节：benchmarking_script、nsys_profile、mixed_precision_accumulation、memory_profiling、gradient_checkpointing、flash_forward、flash_backward、flash_benchmarking。
- **阅读：** [FlashAttention-2](https://arxiv.org/abs/2307.08691)、[FA-3](https://tridao.me/blog/2024/flash3/)、[Ring Attention](https://arxiv.org/abs/2310.01889)、[Triton](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)、[PyTorch 2](https://pytorch.org/assets/pytorch2-2.pdf)

### COS 511：第 12 讲

- **材料：** 2024 年 scribe [第 12 讲](https://drive.google.com/file/d/1m02sWWk8WR3xlCPqUWRlbe-0ZmkaMbsr/view)；选读 [Lattimore](https://arxiv.org/abs/2402.06535) 第 1–2 章

<h3 class="lab">代码实战与调参</h3>

- **热身（新增）：** [GPU-Puzzles](https://github.com/srush/GPU-Puzzles)（用 Numba 写 CUDA kernel，从 map 一路到 matmul），然后 [Triton-Puzzles](https://github.com/srush/Triton-Puzzles)。
- **实现：** [Triton 官方教程](https://triton-lang.org/main/getting-started/tutorials/)的 fused softmax、matrix multiplication、fused attention 三篇。逐行读完，再自己重写 matmul。
- **调参一（roofline）：** matmul 取 M = N = K = 4096、bf16，扫 BLOCK_M/N/K ∈ {32, 64, 128} × num_warps {4, 8} × num_stages {2, 3, 4}，画 TFLOP/s。
  - 算术强度 = 2MNK / [2(MK + KN + MN)] = 4096/3 ≈ 1365 FLOP/字节，远高于 GPU 峰值算力与带宽之比，所以应该是算力瓶颈。
  - softmax 每个元素只有几次运算，是带宽瓶颈。两者在 roofline 图上各标一个点。
- **调参二：** 作业 2 里你写的 FlashAttention 前向，tile 大小 {16, 32, 64, 128}，测吞吐，并记下哪些 tile 大小因共享内存不够而编译失败。
- **ARENA（新增）：** [1.5.1 Balanced Bracket Classifier](https://learn.arena.education/chapter1_transformer_interp/31_brackets/)。本周推导较重，选这节相对轻的解释性练习。
- **选做：** [CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2025springhw/) 的 CUDA 作业；[CMU 10-714](https://dlsyscourse.org/assignments/) 的 needle（自己写一个带 GPU 后端的深度学习框架）。
- **交付：** matmul 配置–TFLOP/s 表；roofline 图。

### 科学空间导读

:::kx
★ 8610 | 在常见长度下，线性复杂度既不更快，效果还更差 | 他怎样数 FLOPs | 推导 4
★ 11371 | Kimi K2 训练中遇到的有偏舍入现象 | 误差为什么"有偏"，而不只是噪声 | 推导 5、作业 2 的混合精度题
☆ 10249 | Tri Dao 组提出的结构化矩阵，为硬件效率而设计
☆ 6853 |
☆ 9059 | 混合精度的工程细节
☆ 7367 | 重计算的原理，对应作业 2 的 gradient_checkpointing
☆ 7991 | 低精度算术的一个趣味例子
# 支线
生 9467,9497,9509 | W 距离 ≤ 得分匹配；构建 ODE（下）：ReFlow；得分匹配 = 条件得分匹配
:::

### 过关

用 roofline 解释 FlashAttention 为什么多算反而更快；说出 n > 6d 和 bf16 累加卡在 256 是怎么来的。

=== 11 | KV cache 与推理服务 | 2/22–2/28 | 约 23 小时（主线 11、COS 511 3、科学空间 ★ 4、代码实战 5）
> **引子：** 系统部分的重心：PagedAttention、前缀缓存、chunked prefill、Flash-Decoding、KV 压缩、prefill/decode 分离、speculative decoding。COS 511 读 OCO 书第 10 章：KV 淘汰和自适应 regret，都是在非平稳环境里做取舍。
>
> **科学空间给出两个视角：**
> - 「时空之章」（第 5 周读过）说明：注意力的状态就是 KV cache。
> - 「升级之路」长度外推系列说明：上下文越长，KV cache 越大，所以长上下文技术和 KV 压缩是同一个问题的两面。
>
> 本周 ☆ 主要是「Transformer升级之路」第 7–19 篇，可以看作一门完整的长上下文小课。
>
> **新增：** 本周全部内容。

### 主线

- **材料：** [CS336 第 10 讲](https://cs336.stanford.edu/lectures/?trace=lecture_10)、[推理章](https://jax-ml.github.io/scaling-book/inference)、[推理实例章](https://jax-ml.github.io/scaling-book/applied-inference)、[PagedAttention](https://arxiv.org/abs/2309.06180)、[SGLang](https://arxiv.org/abs/2312.07104)、[Sarathi-Serve](https://arxiv.org/abs/2403.02310)、[Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)、[Inside vLLM](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)
- **推导：**
  1. 【自出】8B 模型、bf16 权重 16 GB、带宽 3.35 TB/s，批大小 1 时每个 token 至少约 4.8 毫秒，最多约 210 token/s。
  2. 【自出】32 条序列 × 4096 个 token × 128 KiB = 16 GiB，和权重一样大。
  3. 【自出】每个请求预留 4096 个位置、平均只用 500，浪费 88%；按 16 个 token 一块分配后，每条序列最多浪费 15 个位置。
  4. 【自出】100 个请求共享 2000 token 的前缀，前缀缓存省下 198,000 个 token 的 prefill。
  5. 【自出】Flash-Decoding 的合并：m = max(m₁, m₂)，ℓ = ℓ₁e^(m₁−m) + ℓ₂e^(m₂−m)，o = (ℓ₁e^(m₁−m)o₁ + ℓ₂e^(m₂−m)o₂)/ℓ。
  6. 【复现·科学空间】NTK-aware RoPE：b′ = b·s^(d/(d−2))（[9675](https://kexue.fm/archives/9675)）。
     - 【自出】d = 128、b = 10⁴：最长波长约 54,410 个 token；s = 4 时 b′ ≈ 40,890，s = 8 时 b′ ≈ 82,685。
     - 上下文扩 4 倍，KV cache 也扩 4 倍：32k 时 4 GiB，128k 时 16 GiB。
  7. 【自出】（新增）滑动窗口注意力的显存。窗口 4096 + 4 个 sink token 时，每条序列的 KV cache 封顶在 4100 个 token，约 513 MiB，和总长度无关；全注意力在 128k 时是 16 GiB，约为 32 倍。配读 [9431](https://kexue.fm/archives/9431)。
- **选读：** [Medusa](https://arxiv.org/abs/2401.10774)、[EAGLE](https://arxiv.org/abs/2401.15077)、[StreamingLLM](https://arxiv.org/abs/2309.17453)、[H2O](https://arxiv.org/abs/2306.14048)、[KIVI](https://arxiv.org/abs/2402.02750)、[DistServe](https://arxiv.org/abs/2401.09670)、[Mooncake](https://arxiv.org/abs/2407.00079)
- **动手：** 读 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)；【自出】实现分页 KV cache 和 continuous batching，测 p50/p99 延迟；实现 Flash-Decoding（断言输出一致）和 spec decoding（统计接受率）。

### COS 511：教材补充第 10 章

- **推导：**
  1. 【自出】专家 1 前 T/2 轮损失为 0、后 T/2 轮为 1，专家 2 相反。固定 η 的 Hedge 相对"前半跟 1、后半跟 2"这个切换序列的 regret 是 Ω(T)。
  2. 【复现】fixed-share 的界（OCO 书 10.3 节）。

<h3 class="lab">代码实战与调参</h3>

- **调参一（speculative decoding 的最优 γ）：** 接受率 α = 0.8 时，每轮期望生成 (1 − α^(γ+1))/(1 − α) 个 token，γ = 1、2、4、8 时为 1.80、2.44、3.36、4.33。草稿模型一次前向的成本是大模型的 c 倍时，加速比是上式除以 (γc + 1)：
  - c = 0.05：γ = 4 时 2.80，γ = 8 时 3.09，还在上升。
  - c = 0.2：γ = 4 最好，为 1.87。
  - 实测你自己的 α 和 c，找出最优 γ，和公式对比。
- **调参二：** continuous batching 的最大并发数 {8, 32, 128} × chunked prefill 的块大小 {256, 512, 2048}，记录吞吐、首 token 延迟（TTFT）和 token 间延迟（ITL）的 p50 / p99，对照 Sarathi-Serve 讲的取舍。
- **大作业（新增）：** [UW CSE 599K 作业 1](https://courses.cs.washington.edu/courses/cse599k/24au/assignments/assignment_1.pdf)：在 nanoGPT 上实现 KV cache，分析每 token 生成时间的趋势，和第 8 周的实现互相印证。
- **选做：** 对照 [Raschka 的 KV cache 附录](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache)检查索引：这里很容易写错，而且错了也能跑。
- **交付：** γ–加速比曲线（实测与公式）；TTFT / ITL 的取舍图。

### 科学空间导读

:::kx
顺序：先把第 5 周的 10017 和第 4 周的 10091 带着系统视角重读一遍，再读 9431 → 9675 → 10122 → 9948。
★ 9431 | 长度外推失败的本质是训练和预测不一致 | 局部注意力怎样消除这种不一致 | 推导 7，思路和 StreamingLLM 的滑动窗口相通
★ 9675 | 把 RoPE 看成 β 进制，由此推出 NTK-aware 缩放 | "高频外推、低频内插"这句话的含义 | 推导 6
★ 10122 | 上下文越长，RoPE 底数的下界越大 | 下界的推导思路 | 推导 6 的 b′ 为什么必须变大
★ 9948 | 把整个外推系列串成一张图 | 哪些方法不需要再训练 | 部署时选外推方案的依据
# 长度外推细节（升级之路续）
☆ 9444 | 训练时随机采样位置
☆ 9603 | HWFA
☆ 9706 | 混合进制
☆ 9708 | 窗口外的相对位置做截断
☆ 9728,9731 |
☆ 9859 |
☆ 10040,10862 |
# 其他长上下文方法
☆ 9577 |
☆ 9617,9632 | 分块各算、再合并，可以和推导 5 的 Flash-Decoding 合并方式对照
☆ 7947 |
☆ 9787 |
# 支线
N 9984,10197,10352 | "闭门造车"之多模态思路浅谈（一）–（三）
生 9662,9668,9881 | 作为扩散 ODE 的 GAN、从 ReFlow 到 WGAN-GP、中值定理加速 ODE 采样
:::

### 过关

给定模型配置、显卡和批大小，能估算同时服务的请求数和吞吐；能说清上下文扩展和 KV 显存之间的取舍。
