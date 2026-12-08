=== 4 | Transformer、KV cache 与万能组合 | 1/4–1/10 | 约 22 小时（主线 8、COS 511 5、科学空间 ★ 3、支线 1、代码实战 5）
> **引子：** 主线是第 9 讲后半和作业 7，第一次算 KV cache 的账。COS 511 讲万能组合和 ONS。两边都是在约束下求最省：KV cache 受显存约束，组合受资金约束。
>
> **科学空间补三块：**
> - Pre-LN 与 Post-LN 之争的另一面：Pre-LN 稳定，但有效深度打了折扣。
> - 「突破瓶颈」：头数多、每个头维度小，会造成低秩瓶颈。
> - 「缓存与效果的极限拉扯」：KV cache 最好的中文入门，这周读到 GQA 为止。
>
> 数学支线的"行列式的导数"（Jacobi 公式）正好是 ONS 里 log det 势函数的求导工具。
>
> **新增：** KV cache 的账、MQA/GQA、用数值验证 speculative decoding。

### 主线

- **材料：** 第 9 讲第 57–101 页、[CME 295 第 5 讲](https://www.youtube.com/watch?v=25KIyaeI_Fg)、[Pre-LN](https://arxiv.org/abs/2002.04745)、[MQA](https://arxiv.org/abs/1911.02150)、[GQA](https://arxiv.org/abs/2305.13245)
- **推导：**
  1. 【自出】d = 768、h = 12 时，四个投影的参数共 4d² = 2,359,296，与头数无关。
  2. 【自出】Pre-LN 的 ∂x_L/∂x_l 中含恒等项 I。对照 [Xiong 等人](https://arxiv.org/abs/2002.04745)第 3 节，再读 [9009](https://kexue.fm/archives/9009)，写一段话说明两种看法如何同时成立。
  3. 【自出】KV cache 每个 token = 2·L·n_kv·d_head·字节数。L = 32、n_kv = 8、d_head = 128、bf16 时，每个 token 128 KiB，32k 上下文 4 GiB；改成 32 头 MHA 为 16 GiB（新增）。
  4. 【复现】speculative decoding 每轮期望生成 (1 − α^(γ+1))/(1 − α) 个 token（[Leviathan](https://arxiv.org/abs/2211.17192) 定理 3.8），α = 0.8、γ = 4 时是 3.36。
  5. 【自出】（新增）低秩瓶颈。
     - 单个头的 QKᵀ = (XW_Q)(XW_K)ᵀ，秩不超过 d_head。
     - n = 512、d_head = 64 时，512×512 的 logit 最多只有 64 个自由维度。
     - 配读 [7325](https://kexue.fm/archives/7325)。
- **作业：** 【原题】[作业 7](https://github.com/openpsi-project/deeplearning2025/blob/master/static_files/homework/Homework_7.pdf) 三题，分别对照 [Transformer-XL](https://arxiv.org/abs/1901.02860)、[Parallel WaveNet](https://arxiv.org/abs/1711.10433)、Leviathan。
- **动手：**
  - ARENA 1.1 后半。
  - 【自出】用 Monte Carlo 验证 speculative decoding 不改变分布：p = (0.8, 0.2)，q = (0.5, 0.5)，采样 10⁶ 次，频率应接近 0.8 和 0.2。
  - 支线：订单流模型改用 Transformer。

### COS 511：第 6 讲 + 教材补充第 4 章

- **材料：** 2024 年 scribe [第 6 讲](https://drive.google.com/file/d/1gqOc0ejP7NvTMDF4cApmsrwzCPGVCJJi/view)；OCO 书第 4 章
- **推导：**
  1. 【自出】一只股票交替 ×2、×½，另有现金。每期调回"b 股票 + (1−b) 现金"，两期乘数 (1+b)(1−b/2)，b = ½ 时为 1.125，20 期后 3.25 倍；一直持有股票则是 1 倍。
  2. 【复现】−log(rₜ·x) 是 exp-concave 的（OCO 书 4.2 节）。
  3. 【复现】ONS 的 regret 是 O(n·log T)（OCO 书 4.4 节）。
  4. 【自出】（新增）用 Jacobi 公式 ∂ log det A/∂A = A⁻ᵀ，验证 ONS 分析里 log det(Aₜ) 的一步增量 ≤ gₜᵀAₜ⁻¹gₜ。配读 [2383](https://kexue.fm/archives/2383)。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 给第 3 周的模型加两个开关：Pre-LN / Post-LN，MHA / MQA / GQA。
- **调参一（验证推导 2）：** 6 层模型，{Pre-LN, Post-LN} × warmup 步数 {0, 200, 2000} × 峰值学习率 {3e-4, 1e-3, 3e-3}。
  - [Xiong 等人](https://arxiv.org/abs/2002.04745)的结论是 Post-LN 在输出层附近梯度大，必须靠 warmup。预期 Post-LN 在"无 warmup + 大学习率"时发散，Pre-LN 都能训。
  - 两者都收敛时，比较谁的最终损失更低，对照科学空间 [9009](https://kexue.fm/archives/9009) 关于"有效深度打折"的说法。
- **调参二（验证推导 5）：** d_model = 384 固定，头数 h ∈ {1, 6, 24, 96}，即 d_head = 384、64、16、4，比较验证损失。d_head = 4 时，用 torch.linalg.matrix_rank 实测每个头的 512×512 logit 矩阵，秩应不超过 4。
- **COS 511 实验（万能组合 / ONS）：** 两个资产，一个是现金，另一个每期交替 ×2、×½。
  - 单持任一资产都不增长；固定再平衡比例 b 时，每两期增长 (1 + b)(1 − b/2)，b = ½ 时最大，为 1.125 倍。
  - 实现 ONS（OCO 书 4.4 节），跑 T = 1000 期。它与最优固定比例的 log 财富之差应只按 log T 增长。
- **选做：** [Raschka《LLMs from Scratch》](https://github.com/rasbt/LLMs-from-scratch) 第 4 章及 [KV cache 附录](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache)（第 8 周自己实现 KV cache 时对照）。
- **交付：** Pre/Post-LN 的"能否收敛"网格图；ONS 与最优固定比例的财富曲线。

### 科学空间导读

:::kx
顺序：先读 7325 和 10091（配推导 3、5），再读 9009 和 8620（配推导 2）。
★ 9009 | Pre-LN 的"深度"打了折扣 | 他如何把 Pre-LN 的 L 层改写成"更宽、更浅"的网络 | 推导 2，和 Xiong 等人的看法正好互补
★ 8620 | 初始化方差、参数化方式、Norm 三者的关系 | 为什么残差分支要乘一个小系数 | 推导 2，也为第 8 周的消融实验打底
★ 7325 | head size 太小造成低秩瓶颈 | 他建议增大 key_size 的理由 | 推导 5；第 5 周 MLA 加大 head_dim 也和这件事有关
★ 10091 | 减少 KV cache 的几条路线，这周读到 GQA | 每一步省下的是哪个维度 | 推导 3
# 深度、残差与归一化
☆ 8978 | DeepNet
☆ 8994 |
☆ 6992 | 从"让损失面更光滑"的角度分析，对上 COS 511 里的 β-光滑
☆ 8027 |
# 初始化
☆ 8747 |
☆ 7180 | 高维向量几乎正交，由此解释 Xavier/He 初始化
☆ 8725 |
# 其他
☆ 8444 | 在保持函数不变的前提下加宽、加深模型
☆ 9105 | 相对位置编码让 Transformer 失去了万能拟合性
# 支线
数 2383 | COS 511 推导 4 要用
数 6377 | 第 0 周流模型的 log-det 也能从这里理解
数 1777 | 特征值的几何直觉
生 6110 | 相对判别器
生 6139 | 不需要 L 约束的 WGAN
生 6163 | GAN-QP
生 8244 | 起作用的主要是 L 约束本身
生 8757 |
:::

### 过关

当场算出 KV cache 的大小；能讲清"头数增加，参数不变，表达能力却下降"；能讲清"等比例调仓"为什么能从一只不涨的股票里赚到钱。

=== 5 | 新架构与统计学习 | 1/11–1/17 | 约 23 小时（主线 9、COS 511 5、科学空间 ★ 5、代码实战 4）
> **引子：** 主线全部是新增内容。线性注意力是一个 RNN，delta rule 是一步 OGD，所以第 1 周的特征值分析和 COS 511 的 OGD 在这里合成"序列内部的在线学习"。COS 511 第 7 讲转到统计学习理论。
>
> **线性注意力和 DeltaNet 是苏剑林近两年写得最多的方向，本周 ★ 是一条完整的链：**
> - 线性 attention 的探索
> - 线性注意力简史
> - 时空之章：注意力是一个状态线性增长的 RNN
> - DeltaNet 为什么要做 L2 归一化
> - 从 softmax 注意力线性化出 GDN
> - MLA 好在哪里
>
> 这是全计划最重的一周，☆ 可以推到第 10 周或第 17 周这种轻的周去读。
>
> **新增：** 线性注意力、Mamba-2、Gated DeltaNet、Titans、MLA、扩散语言模型。

### 主线

- **材料：** Raschka 的 [Beyond Standard LLMs](https://magazine.sebastianraschka.com/p/beyond-standard-llms)、[Full to Hybrid](https://sebastianraschka.com/blog/2026/full-to-hybrid-attention.html)、[10 月汇总](https://sebastianraschka.com/blog/2026/open-october-llm-architecture-releases.html)；[Mamba](https://arxiv.org/abs/2312.00752)、[Mamba-2](https://arxiv.org/abs/2405.21060)、[Titans](https://arxiv.org/abs/2501.00663)、[Gated DeltaNet](https://arxiv.org/abs/2412.06464)、[DeepSeek-V2](https://arxiv.org/abs/2405.04434)、[LLaDA](https://arxiv.org/abs/2502.09992)；[Annotated S4](https://srush.github.io/annotated-s4/)、[CME 295 第 8 讲](https://www.youtube.com/watch?v=rkByitBwAQo)
- **推导：**
  1. 【自出】因果线性注意力可以递推计算：Sₜ = Sₜ₋₁ + vₜφ(kₜ)ᵀ。转移矩阵是 I，所以永不遗忘。
  2. 【自出】加衰减 α 后，第 s 步写入的内容在第 t 步只剩 α^(t−s)，有效记忆长度约 1/(1−α)；α = 0.99 时约 100 步。
  3. 【自出】对 ½‖S·k − v‖² 做一步梯度下降，就得到 delta rule：S(I − βkkᵀ) + βvkᵀ。‖k‖ = 1、β = 1 时是精确写入。
  4. 【自出】（新增）delta rule 的稳定性。
     - I − βkkᵀ 的特征值是 1（d−1 重）和 1 − β‖k‖²。
     - ‖k‖ = 1、β ∈ [0, 2] 时稳定。
     - 若 ‖k‖² = 4、β = 1，出现特征值 −3，状态按 3ᵗ 爆炸。
     - 配读 [11486](https://kexue.fm/archives/11486)。
  5. 【复现·科学空间】MLA 的 KV cache（[10091](https://kexue.fm/archives/10091)、[10907](https://kexue.fm/archives/10907)）。按 DeepSeek-V3 的配置，每层每个 token 存 576 个数，同头数的 MHA 存 40,960 个；每个 token 合计约 68.6 KiB。
  6. 【复现】LLaDA 的掩码扩散目标是负对数似然的上界（LLaDA 第 2 节）。
- **动手：**
  - 【自出】实现线性注意力的并行形式和递推形式，断言两者一致；再加衰减和 delta rule。
  - 故意不做 L2 归一化，观察状态范数爆炸。
  - 支线：订单流模型做一个状态空间版本。

### COS 511：第 7 讲

- **材料：** Shalev-Shwartz 第 2–6 章；2024 年 scribe [第 7 讲](https://drive.google.com/file/d/1Ak34UW6Au0DjqmoGJdiaHinkZA-U2s1V/view)；2019 年[第 2 讲](https://drive.google.com/file/d/1h2w5_NySVSsScQCsborb8dw4LoPZorAM/view)、[第 3 讲](https://drive.google.com/open?id=1VQxeT6m2h8PMi8Hc9XfQyycOX-oJWsd3)
- **推导：**
  1. 【复现】有限假设类：m ≥ ln(2|H|/δ)/(2ε²)（Shalev-Shwartz 第 4 章）。
  2. 【自出】|H| = 1000、ε = δ = 0.05 时，一致收敛需要 2120 个样本，ERM 需要 8478 个。
  3. 【复现】Sauer 引理与 VC 维（Shalev-Shwartz 第 6 章）。
- 第 20 周的 [7805](https://kexue.fm/archives/7805) 讨论验证集与测试集分布不一致，正是 PAC 理论里"独立同分布"假设被打破时的情形，届时回头看。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 先读 [mamba-minimal](https://github.com/johnma2006/mamba-minimal)（单文件 Mamba，前向和反向的数值都与官方实现一致）和 [Raschka 的 Gated DeltaNet 附录](https://sebastianraschka.com/llms-from-scratch/ch04/08_deltanet/)。然后在主线"动手"的线性注意力 / delta rule 代码上做一个关联回忆任务：先给若干 key–value 对，隔 Δ 个 token 后用 key 去查 value。
- **调参一（验证推导 2）：** 衰减 α ∈ {0.9, 0.99, 0.999}，有效记忆长度 1/(1 − α) 分别为 10、100、1000 步。预期 Δ 明显超过这个数以后，回忆准确率掉下来。
- **调参二（验证推导 4）：** delta rule 的 β ∈ {0.5, 1, 1.5, 2.5} × key {做 L2 归一化, 不做}。
  - 理论上稳定的条件是 β‖k‖² ∈ [0, 2]。
  - 所以归一化之后 β = 2.5 也会发散（特征值 1 − 2.5 = −1.5）；不归一化时 ‖k‖ 偏大，β = 0.5 也可能发散。
- **选做：**
  - [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)：GLA、DeltaNet、Gated DeltaNet 的 Triton 实现。第 10 周学完 Triton 再回来读它的 kernel。
  - CS231n [作业 3](https://cs231n.github.io/assignments2025/assignment3/)（2025 版）的 DDPM 一题：连续扩散；LLaDA 可以看成它的离散掩码版本。
- **交付：** 回忆准确率对 (α, Δ) 的热力图；β × 归一化的稳定性表。

### 科学空间导读

:::kx
顺序：7546 → 11033 → 10017（整体图景）→ 11486（配推导 4）→ 11823 → 10907（配推导 5）。
★ 7546 | 去掉 softmax，用核函数换来线性复杂度 | 先算 KᵀV 的结合律技巧 | 推导 1
★ 11033 | 从模仿 softmax 到 DeltaNet、GDN 的演化 | 每一代新加的东西：衰减、门控、delta 规则 | 推导 2、3
★ 10017 | 注意力是一个状态随长度线性增长的 RNN | 这个"状态"就是 KV cache | 第 11 周还会带着系统视角重读
★ 11486 | 保证更新矩阵的谱范数不超过 1，训练才稳定 | 稳定性条件 | 推导 4
★ 11823 | 从 softmax 注意力一步步近似出 GDN | 每一步近似丢掉了什么 | 推导 3。读之前先读 11814
★ 10907 | 消融实验：加大 head_dim、Partial RoPE、KV 共享各自的贡献 | 它和第 4 周"低秩瓶颈"的关系 | 推导 5
# 线性注意力与 DeltaNet 续读
☆ 11111 | 从理论上解释上篇的实验
☆ 11993 | 以"平均"为线索走到 TTT；TTT 就是在序列内部做在线学习，和 COS 511 是同一个问题设定
☆ 11814 | 线性化的数学前置
☆ 10114 | 第 15、18 周的 COS 511 线性动力系统要用，先读一遍
☆ 9889 | 线性注意力在"专注"能力上差在哪里
☆ 11320 |
☆ 11563 |
☆ 11072 | DeltaNet 分块并行要用
☆ 11945,12029 | GDN2 的稳定性问题和修正
☆ 11980 |
# 线性化的其他路线
☆ 7921 |
☆ 8338 | 线性注意力怎样加 RoPE
☆ 8601 |
☆ 8180 | 矩阵分解路线
☆ 9844,9862 | VQ 路线
# 2021–2022 年的高效架构，当作历史读
☆ 8431 |
☆ 8934 | GAU 加分块线性注意力
☆ 8990 |
☆ 9052 |
# 支线
生 7038 | 去噪自编码器学到的其实是得分函数
生 9119,9152,9164 | DDPM 的三种推导。读完再看 LLaDA，会明白掩码扩散和 DDPM 的对应关系
:::

### 过关

能从特征值出发解释 L2 归一化；能说清 TTT 和 OGD 是什么关系；能当场算出有限假设类需要的样本量。

=== 6 | 预训练、tokenizer 与 online-to-batch | 1/18–1/24 | 约 22 小时（主线 8、COS 511 5、科学空间 ★ 4、代码实战 5）
> **引子：** 主线是第 10 讲前半（BERT、T5、GPT、ICL），再从零写 BPE。COS 511 第 8 讲讲 online-to-batch。
>
> **科学空间补三块：**
> - 三种预训练范式只是注意力掩码不同；Decoder-only 为什么胜出，另有一篇从"注意力矩阵满秩"的角度解释。
> - tokenizer 的另一条路线：Unigram 语言模型加 EM（BytePiece），和你写的 BPE 对照。
> - online-to-batch 给的是"平均迭代"的保证，实际训练用的却是最后一步。「让炼丹更科学一些」第三、七篇处理的正是这个落差。
>
> NLP 支线的 15 篇是一整套中文分词史，有兴趣再读。
>
> **新增：** 实现 BPE、手算 GPT-2 参数、现代组件（RMSNorm、SwiGLU、GQA）。

### 主线

- **材料：** [第 10 讲课件](https://openpsi-project.github.io/DeepLearning2025/static_files/ppt/lec10-4-21-watermark.pdf)第 1–26 页、[CS336 第 1 讲](https://cs336.stanford.edu/lectures/?trace=lecture_01)、[第 3 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf)、[CME 295 第 2 讲](https://www.youtube.com/watch?v=GaIeu3npx04)、[Karpathy 讲分词](https://www.youtube.com/watch?v=zduSFxRajkE)、[Raschka 架构对比](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- **推导：**
  1. 【自出】GPT-2 small：12 层 × 12d² = 84,934,656，词嵌入 38,597,376，位置嵌入 786,432，合计 124,318,464（输入输出共享权重）。
  2. 【自出】（新增）输出层不共享权重时是 162,915,840，多 31%。配读 [9698](https://kexue.fm/archives/9698)。
  3. 【原题】[CS336 作业 1 讲义](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf)的 transformer_accounting。
  4. 【原题】讲义第 2 节的 BPE 例子：先手算合并过程，再写代码。
  5. 【自出】（新增）SwiGLU 的参数量。隐层宽 d_ff 时，三个矩阵共 3·d·d_ff 个参数；要和 d_ff = 4d 的普通 FFN 持平，需要 d_ff = 8d/3，d = 768 时约为 2048。
- **动手：** [作业 1](https://github.com/stanford-cs336/assignment1-basics) 第 2 节（BPE）；选做：在同一份语料上对比 BPE 和 Unigram 的压缩率。

### COS 511：第 8 讲

- **材料：** OCO 书第 9 章
- **推导：**
  1. 【复现】E[f(x̄)] − min f ≤ Regret_T/T（OCO 书 9.2 节）。
  2. 【自出】代入 OGD 的界得 (3/2)·GD/√T；G = 1、D = 2、T = 10⁴ 时为 0.03。
- **作业：** 【原题】2019 年[作业 2](https://drive.google.com/file/d/1nyL5op0WrtET0KPrlDmZr2OMWJs1AbZ4/view)。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 主线已经做了 BPE（CS336 作业 1 第 2 节）。对照 [minbpe](https://github.com/karpathy/minbpe) 的 exercise.md，把你的实现补到能复现 GPT-4 的切分规则：regex 预切分加特殊 token。
- **调参（词表大小）：** V ∈ {512, 2k, 8k, 32k}：
  - 在 TinyStories、一段代码、一段中文上分别算压缩率（字节 / token）。
  - 用同一个小模型、同样多的训练字节各训一次，**用 bits-per-byte 比较**，不要直接比每个 token 的损失。V 越大，每个 token 装的字节越多，每 token 的损失天然就越大。
  - 记下嵌入矩阵占总参数的比例 V·d/N 怎样随 V 变化（配读 ★ [9698](https://kexue.fm/archives/9698)，输入输出共享权重）。
- **COS 511 实验（online-to-batch）：** 单遍流式训练时，同时记录"最后一步的权重"和"权重的滑动平均"（EMA 衰减取 {0.99, 0.999}）在验证集上的损失。
  - online-to-batch 定理保证的是平均迭代：期望超额风险 ≤ regret/T。
  - 对照 ★ [11480](https://kexue.fm/archives/11480)（最后一步迭代的收敛）和 ★ [11804](https://kexue.fm/archives/11804)（学习率调度等价于权重平均）。
- **ARENA（新增）：** [1.3.2 Function Vectors](https://learn.arena.education/chapter1_transformer_interp/12_function_vectors/)：in-context learning 在激活里怎样表示成一个向量。
- **训练准备：** 按 [build-nanogpt](https://github.com/karpathy/build-nanogpt) 的脚本下载并分词 [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 的 10B token 样本，给第 8 周复现 GPT-2 用。
- **交付：** 压缩率表；bits-per-byte 对 V 的曲线。

### 科学空间导读

:::kx
顺序：6933 → 9529（预训练范式）→ 3956 → 9752（tokenizer）→ 9698（配推导 2）→ 11480 → 11804（配 COS 511）。
★ 6933 | 换一种注意力掩码，同一个 Transformer 就能在语言模型和 Seq2Seq 之间切换（UniLM） | BERT、T5、GPT 三种掩码矩阵各长什么样 | 第 10 讲第 6–26 页
★ 9529 | 双向注意力会出现低秩问题，因果注意力的矩阵是满秩的 | 三角矩阵的行列式就是对角元之积，和第 0 周流模型用的是同一个事实 | 第 10 讲第 16–26 页
★ 3956 | Unigram 语言模型加 EM | 切分概率最大化和 EM 的配合方式 | BytePiece 的算法源头，和 BPE 的贪心合并对照
★ 9752 | 一个基于 Unigram 的 tokenizer | 它为什么不需要预分词 | 动手里的 BPE/Unigram 对比
★ 9698 | 输入嵌入和输出层共享权重的利弊 | 共享权重时，初始化方差对输出 logits 的影响 | 推导 1、2
★ 11480 | 最后一步迭代的收敛保证 | 比平均迭代多出的那个 log T 因子 | COS 511 推导 1
★ 11804 | 学习率调度和权重平均是等价的，并联系 Schedule-Free | 学习率衰减为什么相当于在做平均 | COS 511 推导 1 里的 x̄
# 预训练范式
☆ 9547 |
☆ 7764 | PET，可以和 GPT-3 的 ICL 对照
☆ 8671 |
☆ 9648 | 把注意力看成广义的朴素贝叶斯
# Tokenizer
☆ 12024 | 重写后 Unigram 的压缩率和速度都超过 BPE
☆ 9768,9811 | BPE-dropout 的 Unigram 版本
☆ 9762 |
☆ 12036 |
# 输出层与激活函数（配 SwiGLU 和推导 5）
☆ 9046 |
☆ 7309 |
☆ 8833 |
☆ 11233 |
☆ 4647 |
# 学习率
☆ 11494 | 推出实践中常用的学习率形状
# 支线
N 3908,3913,3922,3924,4195,4245,4256 | 中文分词系列其余 7 篇
N 6920,7476 | 新词发现重写版；用 BERT 做无监督分词和句法分析
N 7846,7867,8770,8209,8998 | 预训练模型：ALBERT/ELECTRA、T5、MLM 与 MAE、T5 PEGASUS、RoFormerV2
N 7758 | 词表粒度对速度的影响，配 tokenizer
数 4182 | n-gram 计数平滑，语言模型的老问题
数 3731 |
生 9181,9209,9228 | DDIM、SDE、ODE
生 9461 | 上面两篇（SDE、ODE）的数学前置，物理背景读起来会很顺
:::

### 过关

BPE 测试通过；能说清"平均迭代有保证，最后一步要额外论证"。

=== 7 | scaling law、MoE 与正则化 | 1/25–1/31 | 约 24 小时（主线 9、COS 511 6、科学空间 ★ 4、代码实战 5）
> **引子：** 主线讲 Chinchilla 公式、MoE 和 AdamW，COS 511 讲 FTRL、镜像下降、AdaGrad。这一周科学空间和 COS 511 的重合度最高：
> - Muon 是谱范数下的最速下降，signSGD/Lion 是 ℓ∞ 范数下的最速下降，普通梯度下降是 ℓ₂ 范数下的最速下降。最速下降的"价值"总是对偶范数（推导 5），COS 511 里镜像下降的 regret 界也是用对偶范数来度量梯度。
> - 「让炼丹（九）」以 AdaGrad 为源头建立收敛框架，正对 OCO 书 5.6 节。
> - 「MoE环游记」第 2、3 篇正好对应推导 3、4。
>
> **新增：** Chinchilla 公式、DeepSeekMoE 与无辅助损失的负载均衡、CS336 作业 3、Muon。

### 主线

- **材料：** 第 10 讲第 27–39 页、[Tri Dao 第 2 周](https://tridao.me/cos597a/COS597A_week2%20-%20scaling%20laws.pdf)、[CS336 第 4 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf)、[第 9 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf)
- **推导：**
  1. 【自出】训练 FLOPs ≈ 6ND：前向每参数每 token 一次乘加算 2 FLOPs，反向约为前向的 2 倍。
  2. 【复现】设 L = E + A/N^α + B/D^β，约束 6ND = C，用拉格朗日乘子求 N_opt（[Chinchilla](https://arxiv.org/abs/2203.15556) 3.3 节、[Lilian](https://lilianweng.github.io/posts/2026-06-24-scaling-laws/)）。
     - 【自出】代入论文拟合值，C = 10²¹ 时 N ≈ 18 亿；按 20 token/参数的经验法则是 29 亿。
  3. 【复现·科学空间】辅助负载均衡损失 α·E·Σfᵢ·Pᵢ（[10735](https://kexue.fm/archives/10735)）。【自出】E = 4，均匀时为 α；f = P = (0.7, 0.1, 0.1, 0.1) 时为 2.08α。
  4. 【复现·科学空间】无辅助损失的负载均衡（[10757](https://kexue.fm/archives/10757)、[论文](https://arxiv.org/abs/2408.15664)）。DeepSeek-V3：256 个路由专家选 8 个，加 1 个共享专家；总参数 6710 亿，每个 token 激活 370 亿。
  5. 【自出】（新增）三种"最速下降"。取 G = [[2, 1], [0, 1]]，奇异值 2.288 和 0.874。
     - Frobenius 范数：最大值 ‖G‖_F = √6 = 2.449。
     - ℓ∞ 范数（逐元素 sign）：最大值 ‖G‖₁ = 4。
     - 谱范数（Muon）：最优方向 UVᵀ = [[0.949, 0.316], [−0.316, 0.949]]，最大值是核范数 √10 = 3.162。
     - 证明一般结论：最大值总是对偶范数 ‖G‖_*。
     - 配读 [10592](https://kexue.fm/archives/10592)、[11549](https://kexue.fm/archives/11549)。
- **作业：** 【原题】[CS336 作业 3](https://github.com/stanford-cs336/assignment3-scaling) 的 chinchilla_isoflops。
- **阅读：** [Kaplan](https://arxiv.org/abs/2001.08361)、[GPT-3](https://arxiv.org/abs/2005.14165)、[Switch](https://arxiv.org/abs/2101.03961)、[DeepSeekMoE](https://arxiv.org/abs/2401.06066)、[DeepSeek-V3](https://arxiv.org/abs/2412.19437)、[MoE 图解](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)、[Transformer Math 101](https://blog.eleuther.ai/transformer-math/)
- **动手：** 作业 1 第 3–4 节，包括 AdamW。

### COS 511：第 9 讲 + 教材补充第 5 章

- **推导：**
  1. 【复现】RFTL 和镜像下降（OCO 书 5.2–5.3 节）。
  2. 【自出】单纯形上以熵为正则的 RFTL 就是 Hedge。**第 15 周还会用到。**
  3. 【复现·科学空间】AdaGrad 的界（OCO 书 5.6 节；[11882](https://kexue.fm/archives/11882)）。
  4. 【自出】Adam 的 vₜ 是带指数遗忘的 AdaGrad 分母；在稀疏坐标上比较两者的有效步长。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 一个 top-k MoE 前馈层（8 个专家选 2 个），两种负载均衡都实现：
  - 辅助损失（推导 3）。
  - 无辅助损失的专家偏置（推导 4）：每步把过载专家的偏置减 u、欠载的加 u。偏置只影响"选谁"，不进入加权求和。
  - 可对照 [Raschka 书](https://github.com/rasbt/LLMs-from-scratch)附录里 Qwen3 MoE 的从零实现。
- **调参一：** 辅助损失系数 α ∈ {0, 10⁻³, 10⁻², 10⁻¹}，对比偏置更新速率 u ∈ {10⁻⁴, 10⁻³, 10⁻²}。
  - 记录 MaxVio =（最大负载 − 平均负载）/ 平均负载，以及验证损失。
  - [论文](https://arxiv.org/abs/2408.15664)的结论：辅助损失要靠大 α 才能压低 MaxVio，代价是损失变差；偏置法能两者兼顾。再看 u 太小、太大时负载各是什么样子。
- **COS 511 联系：** 偏置更新就是对"各专家负载相等"这组约束做一步对偶（次）梯度上升，u 就是对偶步长。见 [Han & Zhong](https://arxiv.org/abs/2512.03915) 的原始-对偶分析。
- **调参二（正则化）：** AdamW 的权重衰减 λ ∈ {0, 0.01, 0.1, 0.3}，学习率固定，记录验证损失和权重 RMS 的稳态值，对照 ★ [11267](https://kexue.fm/archives/11267) 对 Adam 每步更新量的估算。
- **COS 511 实验（AdaGrad）：** 在稀疏特征的在线逻辑回归上，比较对角 AdaGrad 和固定步长 OGD 的 regret（OCO 书 5.6 节，配 ★ [11882](https://kexue.fm/archives/11882)）。
- **选做：** [CS231n 作业 2](https://cs231n.github.io/assignments2026/assignment2/) 的 BatchNorm 和 Dropout 两题；dropout p ∈ {0, 0.25, 0.5}，看训练和验证的差距。
- **交付：** 两种负载均衡方案在"MaxVio–验证损失"平面上的散点图。

### 科学空间导读

:::kx
顺序：MoE 三篇（10699 → 10735 → 10757）→ 优化器（10588 → 11267 → 10592）→ 11882（配 COS 511）。
★ 10699 | 把 MoE 看作对 dense 模型的最佳逼近 | 为什么 top-k 路由是一种"投影" | 第 10 讲第 34–39 页
★ 10735 | 用辅助损失做负载均衡 | f·P 这种写法为什么可导、又能惩罚不均衡 | 推导 3
★ 10757 | DeepSeek 的无辅助损失方案 | 偏置项只影响路由、不影响输出加权 | 推导 4
★ 10588 | Adam 的二阶矩近似 Hessian 的平方，所以它本质上是近似的二阶方法 | 平方根是从哪里来的 | COS 511 推导 4，也可以和第 4 周的 ONS 对照
★ 11267 | 估算 Adam 每步更新量的大小 | β₁、β₂ 怎样决定这个数 | 作业 1 的 AdamW；第 8 周对齐 Muon 和 Adam 的学习率时要用
★ 10592 | Muon 就是谱范数约束下的最速下降 | msign(G) = UVᵀ 是怎么推出来的 | 推导 5
★ 11882 | 以 AdaGrad 为源头建立收敛框架 | 每个坐标的步长为什么取累积梯度平方和的平方根倒数 | COS 511 推导 3
# MoE 续读
☆ 10815 | 难的 token 多分几个专家
☆ 10945 | 理解共享专家和细粒度专家，对应 DeepSeekMoE
☆ 11848 | Kimi K3 的 KDA + MLA 混合架构，也呼应第 5 周的内容
# Scaling law
☆ 9607 | 幂律是从哪里来的
☆ 11833 |
☆ 11928 | 拉格朗日乘子的直观，配推导 2
# 优化器
☆ 9473 | 用符号函数更新，就是推导 5 里的 ℓ∞ 情形
☆ 10739 | Moonlight 的实践经验
☆ 10648 |
☆ 11549 | 推导 5 的推广
☆ 6234,6261 | 从动力学角度看优化算法（二）（三）
☆ 7094,7387 |
☆ 11530 |
# 支线
生 9245,9257,9262,9271 | 最优扩散方差、条件控制生成（CFG）、统一扩散模型理论篇和应用篇
:::

### 过关

pytest 全部通过；能用"对偶范数"一个概念同时解释 Muon、Lion 和镜像下降；能从 RFTL 推出 Hedge。
