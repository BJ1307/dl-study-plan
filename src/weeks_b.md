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

### 本周学习路线

上周把注意力本身拆开了，这周把它装回一个完整的 Transformer 块，然后第一次算部署的账。顺序是：先数参数（训练时的成本）→ 再看残差和归一化（能不能训深）→ 再看头数（表达能力）→ 最后算 KV cache 和 speculative decoding（推理时的成本）。COS 511 讲万能组合和 ONS。两边的共同主题是"在约束下求最省"：KV cache 受显存约束，投资组合受资金约束。

**第一步｜一个块有多少参数。** 看第 9 讲第 57–101 页和 [CME 295 第 5 讲](https://www.youtube.com/watch?v=25KIyaeI_Fg)。先做主线推导 1：d = 768 时四个投影共 4d² 个参数，和头数无关。记住这个结论，第三步会用到——头数不改变参数量，却会改变表达能力。

**第二步｜残差和归一化：Pre-LN 还是 Post-LN。** 推导 2 先从 Pre-LN 的结构看出 ∂x_L/∂x_l 里含恒等项 I，梯度能直通底层，这是 [Pre-LN](https://arxiv.org/abs/2002.04745)（[Xiong 等人](https://arxiv.org/abs/2002.04745)第 3 节）的看法：Pre-LN 更稳定。科学空间给出另一面，平行读：{{9009}} 把 Pre-LN 的 L 层改写成"更宽、更浅"的网络，说明它的有效深度打了折扣，所以同样层数效果不如 Post-LN。推导 2 要求你写一段话，说明这两种看法怎样同时成立。{{8620}} 把初始化方差、参数化方式和 Norm 放在一起讲，解释残差分支为什么要乘一个小系数，也为第 8 周的消融实验打底。想往深处走：{{8978}} 讲训练 1000 层的 DeepNet，{{8994}} 从 DeepNet 的角度解释为什么需要残差，{{6992}} 说明 BN 让损失面更光滑——正好对上 COS 511 的 β-光滑，{{8027}} 把残差搬到注意力矩阵上。初始化的三篇 {{8747}}、{{7180}}、{{8725}} 解释 BERT 的 0.02、Xavier/He 的几何来历、非方阵怎样取平均，其中 7180 用的"高维几乎正交"就是上周第二步的结论。读完这一步做代码实战的调参一：Pre-LN / Post-LN × warmup × 学习率，看哪些格子发散。

**第三步｜头数：参数不变，表达能力却下降。** 推导 5：单个头的 logit 矩阵 QKᵀ 秩不超过 d_head，n = 512、d_head = 64 时，512×512 的矩阵最多只有 64 个自由维度。头分得越细，每个头越"低秩"。{{7325}} 讲的正是这个瓶颈，并建议增大 key_size；第 5 周的 MLA 加大 head_dim 也和这件事有关。代码实战的调参二把它变成实验：固定 d_model，头数从 1 扫到 96，并用 matrix_rank 实测秩。

**第四步｜推理的账：KV cache。** 自回归生成每一步都要用到之前所有 token 的 K、V，缓存起来就省掉重算，代价是显存。推导 3 给出公式：每个 token = 2·L·n_kv·d_head·字节数，按题中配置是 128 KiB，32k 上下文 4 GiB，换成 32 头 MHA 则是 16 GiB。省显存的思路是减少 n_kv：[MQA](https://arxiv.org/abs/1911.02150) 让所有头共用一组 K、V，[GQA](https://arxiv.org/abs/2305.13245) 折中为分组共用。{{10091}} 是这条路线最好的中文入门，盯住"每一步省下的是哪个维度"；这周读到 GQA 为止，MLA 留到第 5 周。

**第五步｜speculative decoding：用小模型猜，大模型验。** 推导 4 复现 [Leviathan](https://arxiv.org/abs/2211.17192) 定理 3.8：每轮期望生成 (1 − α^(γ+1))/(1 − α) 个 token，α = 0.8、γ = 4 时是 3.36。关键性质是它不改变输出分布，"动手"里用 Monte Carlo 验证：p = (0.8, 0.2)、q = (0.5, 0.5)，采样 10⁶ 次，频率应接近 0.8 和 0.2。然后做[作业 7](https://github.com/openpsi-project/deeplearning2025/blob/master/static_files/homework/Homework_7.pdf) 三题，分别对照 [Transformer-XL](https://arxiv.org/abs/1901.02860)、[Parallel WaveNet](https://arxiv.org/abs/1711.10433) 和 Leviathan；同时做完 ARENA 1.1 后半。订单流支线这周把模型换成 Transformer。

**第六步｜两个延伸问题。** {{8444}} 问：能不能在保持函数不变的前提下把模型加宽、加深？{{9105}} 指出相对位置编码会让 Transformer 失去万能拟合性——这是上周 RoPE 之后值得知道的代价。

**第七步｜COS 511：万能组合和 ONS。** 读 scribe [第 6 讲](https://drive.google.com/file/d/1gqOc0ejP7NvTMDF4cApmsrwzCPGVCJJi/view) 和 OCO 书第 4 章。先做推导 1 建立直觉：一只交替 ×2、×½ 的股票，一直持有不赚钱，每期调回"一半股票一半现金"，两期乘 1.125 倍，20 期后 3.25 倍——赚的是波动的钱。然后推导 2 证明对数财富损失 −log(rₜ·x) 是 exp-concave 的，这比强凸弱，但足够让推导 3 的 ONS 拿到 O(n·log T) regret。ONS 的分析里有一个 log det(Aₜ) 势函数，求导要用 Jacobi 公式，数学支线的 {{2383}} 正好讲这个，配推导 4 用；{{6377}} 的 det(exp(A)) = exp(Tr(A)) 能让你从另一个角度理解第 0 周流模型的 log-det，{{1777}} 补特征值的几何直觉。代码实战的 COS 511 部分把 ONS 跑在同一个两资产例子上，看它和最优固定比例的差是否只按 log T 增长。

**支线。** 生成支线这周是 WGAN 一族，主题是"L 约束"：{{6110}} 的相对判别器，{{6139}} 和 {{6163}} 不需要 L 约束的两种方案，{{8244}} 认为 WGAN 起作用的主要是 L 约束本身而不是 Wasserstein 距离，{{8757}} 用梯度归一化实现 L 约束。

| 主题 | 主线 / COS 511 | 科学空间（平行读） |
|---|---|---|
| Pre-LN 与 Post-LN | 主线推导 2；Xiong 等人第 3 节 | {{9009}}、{{8620}} |
| 头数与低秩瓶颈 | 主线推导 5 | {{7325}} |
| KV cache 与 MQA/GQA | 主线推导 3；MQA、GQA 论文 | {{10091}} |
| ONS 里的 log det | OCO 书 4.4 节；COS 511 推导 4 | {{2383}}、{{6377}} |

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

### 本周学习路线

这是全计划最重的一周，主线全部是新增内容。贯穿全周的一句话是：**线性注意力是一个 RNN，delta rule 是一步 OGD**。所以第 1 周的特征值分析（RNN 梯度）和 COS 511 第 3 讲的 OGD，在这里合成"序列内部的在线学习"。路线按"先看全景 → 把注意力改写成 RNN → 加遗忘 → 加纠错 → 保证稳定 → 回头看 KV cache 的另一条路（MLA）→ 再看非自回归的扩散语言模型"推进。☆ 很多，可以推到第 10 周或第 17 周这种轻的周去读。COS 511 第 7 讲转到统计学习理论。

**第一步｜先看全景。** 读 Raschka 的 [Beyond Standard LLMs](https://magazine.sebastianraschka.com/p/beyond-standard-llms)、[Full to Hybrid](https://sebastianraschka.com/blog/2026/full-to-hybrid-attention.html) 和 [10 月汇总](https://sebastianraschka.com/blog/2026/open-october-llm-architecture-releases.html)，再看 [CME 295 第 8 讲](https://www.youtube.com/watch?v=rkByitBwAQo)，知道现在的开源模型里哪些层换成了线性注意力或 SSM、为什么要混合。科学空间的 {{11033}} 是同一张全景图的理论版：从模仿 softmax 一路演化到 DeltaNet、GDN，盯住每一代新加的东西——衰减、门控、delta 规则。后面每一步都对应其中一代。

**第二步｜把注意力改写成 RNN。** {{7546}} 讲去掉 softmax、换成核函数后，利用结合律先算 KᵀV，复杂度就变成线性。主线推导 1 把它写成递推：Sₜ = Sₜ₋₁ + vₜφ(kₜ)ᵀ，这就是一个 RNN，转移矩阵是 I，所以永不遗忘。{{10017}} 从反方向看同一件事：普通 softmax 注意力也是 RNN，只不过状态随长度线性增长，这个状态就是第 4 周算过的 KV cache——第 11 周还会带着系统视角重读这篇。

**第三步｜加遗忘：衰减和状态空间模型。** 永不遗忘意味着状态会被塞满。推导 2 加入衰减 α：第 s 步写入的内容在第 t 步只剩 α^(t−s)，有效记忆约 1/(1−α) 步。这正是第 1 周推导 2 的 w^T，只是现在 α < 1 是有意设计的。[Mamba](https://arxiv.org/abs/2312.00752)、[Mamba-2](https://arxiv.org/abs/2405.21060) 让衰减依赖输入（选择性），[Annotated S4](https://srush.github.io/annotated-s4/) 从连续时间线性系统讲起；{{10114}} 讲线性系统和 HiPPO 矩阵，第 15、18 周的 COS 511 线性动力系统要用，这周先读一遍。代码实战的调参一检验这一步：α = 0.9、0.99、0.999 时，关联回忆准确率应在间隔超过 10、100、1000 步后掉下来。

**第四步｜加纠错：delta rule 就是一步 OGD。** 衰减只会整体遗忘，不会"改写错的那条记忆"。推导 3：对 ½‖S·k − v‖² 做一步梯度下降，就得到 delta rule S(I − βkkᵀ) + βvkᵀ——状态 S 是参数，每个 token 是一轮在线学习，这就是 COS 511 的 OGD。[Gated DeltaNet](https://arxiv.org/abs/2412.06464) 把衰减和 delta rule 合在一起，[Titans](https://arxiv.org/abs/2501.00663) 把这个想法推到更一般的"测试时学习"。{{11993}} 以"平均"为线索从注意力走到 TTT，TTT 就是在序列内部做在线学习，和 COS 511 是同一个问题设定——这是本周过关要讲清的一点。

**第五步｜保证稳定：为什么要 L2 归一化。** 推导 4：I − βkkᵀ 的特征值是 1 和 1 − β‖k‖²，只有 β‖k‖² ∈ [0, 2] 时才稳定；‖k‖² = 4、β = 1 时出现特征值 −3，状态按 3ᵗ 爆炸。{{11486}} 讲的正是这个结论，和推导 4 平行。"动手"里故意不做归一化看状态爆炸，代码实战的调参二再系统地扫 β × 是否归一化。相关的细节：{{11563}} 证明 DeltaNet 核心逆矩阵的元素总在 [−1, 1] 内，{{11072}} 给出分块并行要用的三角阵求逆，{{11945}}、{{12029}} 讨论 GDN2 的稳定性修正，{{11320}} 解释为什么线性注意力要加 short conv，{{9889}} 说明线性注意力在"专注"能力上差在哪里。读到这里先做"动手"：实现线性注意力的并行和递推两种形式并断言一致，再加衰减和 delta rule；同时读 [mamba-minimal](https://github.com/johnma2006/mamba-minimal) 对照。

**第六步｜从 softmax 注意力"线性化"出 GDN。** 前面是从线性注意力往上加东西，{{11823}} 走反方向：从 softmax 注意力一步步近似出 Gated DeltaNet，盯住每一步近似丢掉了什么。它的数学前置是 {{11814}}（LogSumExp 和 Softmax 的泰勒展开），要先读。{{11980}} 把 softmax 注意力连续化，是同一思路的延伸。其他线性化路线当作对照：随机投影的 {{7921}}，怎样给线性注意力加 RoPE 的 {{8338}}，作为无限维线性注意力的 {{8601}}，矩阵分解路线的 {{8180}}，VQ 路线的 {{9844}}、{{9862}}。2021–2022 年的高效架构当历史读：{{8431}}、{{8934}}、{{8990}}、{{9052}}（FLASH / GAU）。

**第七步｜KV cache 的另一条路：MLA。** 线性注意力是"把状态压成固定大小"，[DeepSeek-V2](https://arxiv.org/abs/2405.04434) 的 MLA 是"保留 softmax 注意力，但把 K、V 压进低维潜变量"。这接着第 4 周的 {{10091}}（这周读完 MLA 部分）。推导 5 按 DeepSeek-V3 配置算出每层每个 token 只存 576 个数，同头数的 MHA 要 40,960 个。{{10907}} 用消融实验拆开 MLA 的三个成分（加大 head_dim、Partial RoPE、KV 共享），其中"加大 head_dim"正是第 4 周低秩瓶颈的延续；{{11111}} 从理论上解释上篇的实验。

**第八步｜扩散语言模型。** 最后换一个完全不同的方向：不按顺序生成，而是从全掩码开始逐步去掩码。[LLaDA](https://arxiv.org/abs/2502.09992) 第 2 节证明掩码扩散的目标是负对数似然的上界（推导 6）。要看懂它，先补连续扩散：生成支线的 {{7038}} 说明去噪自编码器学到的其实是得分函数，{{9119}}、{{9152}}、{{9164}} 给出 DDPM 的三种推导；读完再看 LLaDA，会明白掩码扩散和 DDPM 的对应关系。CS231n 作业 3 的 DDPM 一题是配套的选做。

**第九步｜COS 511：统计学习理论。** 读 Shalev-Shwartz 第 2–6 章和 scribe [第 7 讲](https://drive.google.com/file/d/1Ak34UW6Au0DjqmoGJdiaHinkZA-U2s1V/view)，以及 2019 年[第 2 讲](https://drive.google.com/file/d/1h2w5_NySVSsScQCsborb8dw4LoPZorAM/view)、[第 3 讲](https://drive.google.com/open?id=1VQxeT6m2h8PMi8Hc9XfQyycOX-oJWsd3)。之前五周都是在线设定（数据可以是对抗的），这里换成"数据独立同分布"的批量设定。推导 1 证明有限假设类的样本复杂度，推导 2 算出 |H| = 1000、ε = δ = 0.05 时要 2120（一致收敛）或 8478（ERM）个样本，推导 3 用 Sauer 引理和 VC 维处理无限假设类。第 6 周的 online-to-batch 会把在线和批量两种设定接起来。第 20 周的 [7805](https://kexue.fm/archives/7805) 讨论验证集与测试集分布不一致，正是"独立同分布"被打破的情形，届时回头看。订单流支线这周做一个状态空间版本。

| 主题 | 主线 / COS 511 | 科学空间（平行读） |
|---|---|---|
| 线性注意力 = RNN | 主线推导 1 | {{7546}}、{{10017}} |
| 衰减与 SSM | 主线推导 2；Mamba、Annotated S4 | {{11033}}、{{10114}} |
| delta rule = 一步 OGD | 主线推导 3；Gated DeltaNet、Titans | {{11033}}、{{11993}} |
| delta rule 的稳定性 | 主线推导 4 | {{11486}} |
| MLA 的 KV cache | 主线推导 5；DeepSeek-V2 | {{10907}}、{{11111}} |
| 掩码扩散 | 主线推导 6；LLaDA 第 2 节 | {{9119}}、{{9152}}、{{9164}} |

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

### 本周学习路线

前五周讲的是"模型长什么样"，这周开始讲"模型怎样被训练出来"。主线是第 10 讲前半，顺序是：先看三种预训练范式，弄清为什么今天几乎都是 Decoder-only → 再数清一个 GPT-2 的每一个参数 → 最后回到最前端，把文本切成 token 的那一步（BPE）亲手写出来。COS 511 第 8 讲讲 online-to-batch：把在线算法的 regret 变成批量学习的泛化保证，这正好回答了"SGD 训练出来的模型为什么能泛化"。

**第一步｜三种预训练范式只是掩码不同。** 看[第 10 讲课件](https://openpsi-project.github.io/DeepLearning2025/static_files/ppt/lec10-4-21-watermark.pdf)第 1–26 页（BERT、T5、GPT、ICL），配 [CS336 第 1 讲](https://cs336.stanford.edu/lectures/?trace=lecture_01) 和 [CME 295 第 2 讲](https://www.youtube.com/watch?v=GaIeu3npx04)。科学空间的 {{6933}} 和课件第 6–26 页平行：同一个 Transformer，换一种注意力掩码，就能在语言模型和 Seq2Seq 之间切换，读的时候把 BERT、T5、GPT 的三种掩码矩阵画出来。接着问"为什么最后是 Decoder-only 胜出"：{{9529}} 从注意力矩阵的秩给出解释——双向注意力会低秩，因果注意力的矩阵是下三角、满秩的，用的是第 0 周流模型里"三角阵行列式等于对角元之积"同一个事实；{{9547}} 是它的 FAQ。课件里的 ICL 可以和 {{7764}} 对照：BERT 的 MLM 加上模板（PET）也能小样本学习；{{8671}} 讲 NSP 的零样本效果，{{9648}} 把注意力看成广义的朴素贝叶斯。

**第二步｜数清 GPT-2 的每一个参数。** 有了结构，就要会算账。读 [CS336 第 3 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf) 和 [Raschka 架构对比](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)，然后做推导 1：12 层 × 12d²、词嵌入、位置嵌入，合计 124,318,464——前提是输入嵌入和输出层共享权重。推导 2 问不共享会怎样：多 31%。{{9698}} 专门讨论共享的利弊，盯住共享时初始化方差怎样影响输出 logits；{{9046}} 问一个相关的问题：语言模型里有没有"无法预测的词"。推导 3 是 [CS336 作业 1 讲义](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf)的 transformer_accounting，把 FLOPs 也算进来。

**第三步｜现代组件：SwiGLU 怎样保持参数量不变。** 今天的模型把 LayerNorm 换成 RMSNorm、FFN 换成 SwiGLU、MHA 换成 GQA（第 4 周）。推导 5：SwiGLU 有三个矩阵，要和 4d 宽的普通 FFN 参数持平，隐层要取 8d/3，d = 768 时约 2048。激活函数这一组是背景：{{4647}} 讲激活函数的设计原则，{{7309}} 推导 GELU 的初等近似，{{8833}} 是最简单的 ReLU 光滑近似，{{11233}} 给出 ReLU、GeLU、Swish 之间的一个恒等式。

**第四步｜tokenizer：从贪心合并到概率切分。** 最后回到最前端。先看 [Karpathy 讲分词](https://www.youtube.com/watch?v=zduSFxRajkE)，再做推导 4：讲义第 2 节的 BPE 例子先手算合并过程，然后写[作业 1](https://github.com/stanford-cs336/assignment1-basics) 第 2 节的 BPE；代码实战里再对照 minbpe 补上 GPT-4 的切分规则。BPE 是贪心合并，科学空间给出另一条路线，按顺序读：{{3956}} 是源头，用 Unigram 语言模型加 EM 做无监督分词，盯住"切分概率最大化"和 EM 怎样配合；{{9752}} 是基于这个思路的 BytePiece，说明它为什么不需要预分词；{{12024}} 是重写后的版本，压缩率和速度都超过 BPE。延伸：{{9768}}、{{9811}} 讲随机分词（BPE-dropout 的 Unigram 版本），{{9762}} 讲大词表在续写上的问题，{{12036}} 讲无监督分词的边界校准。选做的"BPE 对 Unigram 压缩率"和代码实战的词表大小扫描都接在这里：比较不同词表时要用 bits-per-byte，而不是每 token 的损失。

**第五步｜COS 511：online-to-batch。** 读 OCO 书第 9 章。推导 1 证明：在线算法在 i.i.d. 数据上跑一遍，取平均迭代 x̄，就有 E[f(x̄)] − min f ≤ Regret_T/T；推导 2 代入 OGD 的界，G = 1、D = 2、T = 10⁴ 时是 0.03。这把第 3 周的在线结论和上周的统计学习接了起来。但这里有一个落差：定理保证的是平均迭代，实际训练用的是最后一步。「让炼丹更科学一些」系列正好处理这个落差，和 OCO 书第 9 章平行读：{{11480}} 给出最后一步迭代的收敛保证，比平均迭代多一个 log T 因子；{{11804}} 说明学习率调度和权重平均等价，学习率衰减本身就在做平均，并联系到 Schedule-Free；{{11494}} 从中推出实践中常用的学习率形状。代码实战把它变成实验：单遍训练时同时记录最后一步和 EMA 的验证损失。作业是 2019 年[作业 2](https://drive.google.com/file/d/1nyL5op0WrtET0KPrlDmZr2OMWJs1AbZ4/view)。

**第六步｜为第 8 周准备数据。** 按 build-nanogpt 的脚本下载并分词 FineWeb-Edu，第 8 周复现 GPT-2 时直接用。ARENA 1.3.2 讲 in-context learning 在激活里怎样表示成一个向量，接第一步的 ICL。

**支线。** NLP 支线是一整套中文分词史，有兴趣再读：{{3908}}、{{3913}}、{{3922}}、{{3924}}、{{4195}}、{{4245}}、{{4256}} 是中文分词系列其余 7 篇，{{6920}} 是新词发现的重写版，{{7476}} 用 BERT 做无监督分词和句法分析，{{7758}} 讲词表粒度对速度的影响。预训练模型的几篇 {{7846}}、{{7867}}、{{8770}}、{{8209}}、{{8998}} 配第一步读。数学支线的 {{4182}} 是 n-gram 计数平滑，语言模型的老问题；{{3731}} 讲斯特灵公式与渐近级数。生成支线接着上周的 DDPM：{{9181}}（DDIM）、{{9209}}（SDE）、{{9228}}（ODE），数学前置是 {{9461}}，用测试函数法推连续性方程和 Fokker-Planck 方程，有物理背景读起来会很顺。

| 主题 | 主线 / COS 511 | 科学空间（平行读） |
|---|---|---|
| 三种掩码 | 第 10 讲第 6–26 页 | {{6933}} |
| 为什么 Decoder-only | 第 10 讲第 16–26 页 | {{9529}}、{{9547}} |
| 输入输出共享权重 | 主线推导 1–2 | {{9698}} |
| BPE 与 Unigram | 主线推导 4；作业 1 第 2 节；Karpathy 讲分词 | {{3956}}、{{9752}}、{{12024}} |
| 平均迭代与最后一步 | OCO 书第 9 章；COS 511 推导 1 | {{11480}}、{{11804}} |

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

### 本周学习路线

上周会数参数了，这周问三个更大的问题：给定算力，模型该多大、数据该多少（scaling law）？参数能不能多而计算不多（MoE）？参数该怎样更新（优化器）？第三个问题和 COS 511 第 9 讲几乎完全重合——FTRL、镜像下降、AdaGrad 讲的就是"在什么几何下做梯度下降"。这一周科学空间和 COS 511 的重合度是全计划最高的，所以优化器部分放在最后，和 COS 511 一起读。

**第一步｜先会算训练的总成本。** 推导 1：训练 FLOPs ≈ 6ND。前向每个参数每个 token 一次乘加，算 2 FLOPs；反向约是前向的 2 倍，合计 6。这是后面所有 scaling 计算的单位，[Transformer Math 101](https://blog.eleuther.ai/transformer-math/) 把显存、通信也一起算了，可以当手册。

**第二步｜scaling law：给定 C，怎样分配 N 和 D。** 看第 10 讲第 27–39 页、[Tri Dao 第 2 周](https://tridao.me/cos597a/COS597A_week2%20-%20scaling%20laws.pdf) 和 [CS336 第 9 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf)，按时间顺序读 [Kaplan](https://arxiv.org/abs/2001.08361) → [GPT-3](https://arxiv.org/abs/2005.14165) → [Chinchilla](https://arxiv.org/abs/2203.15556)：Kaplan 认为该优先加参数，Chinchilla 修正为 N 和 D 同比例增长。推导 2 是 Chinchilla 3.3 节（配 [Lilian](https://lilianweng.github.io/posts/2026-06-24-scaling-laws/)）：在 6ND = C 约束下用拉格朗日乘子求 N_opt，C = 10²¹ 时约 18 亿参数，而"20 token/参数"的经验法则给出 29 亿。{{11928}} 用微扰分析讲拉格朗日乘子的直观，配推导 2 读。幂律本身从哪里来？{{9607}} 用"量子化假设"给出一种推导，{{11833}} 把 scaling law 拆成优化、架构、数据三部分。然后做 [CS336 作业 3](https://github.com/stanford-cs336/assignment3-scaling) 的 chinchilla_isoflops，第 9 周自己做 IsoFLOP 实验时还会回来。

**第三步｜MoE：参数多，计算不多。** 看 [CS336 第 4 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf) 和 [MoE 图解](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)，再按 [Switch](https://arxiv.org/abs/2101.03961) → [DeepSeekMoE](https://arxiv.org/abs/2401.06066) → [DeepSeek-V3](https://arxiv.org/abs/2412.19437) 的顺序读论文。「MoE环游记」和这条线逐篇对应，平行读：{{10699}} 把 MoE 看成对 dense 模型的最佳逼近，top-k 路由是一种"投影"（对应第 10 讲第 34–39 页）；MoE 的核心难题是负载不均，{{10735}} 讲辅助损失，说明 f·P 这种写法为什么既可导又能惩罚不均——这是推导 3，四个专家时均匀为 α，偏斜到 (0.7, 0.1, 0.1, 0.1) 时为 2.08α；{{10757}} 讲 DeepSeek 的无辅助损失方案，偏置只影响"选谁"、不影响输出加权——这是推导 4，对照[论文](https://arxiv.org/abs/2408.15664)和 DeepSeek-V3 的 256 选 8 加 1 个共享专家。续读：{{10815}} 让难的 token 多分几个专家，{{10945}} 解释共享专家和细粒度专家（对应 DeepSeekMoE），{{11848}} 讲 Kimi K3 的 KDA + MLA 混合架构，呼应第 5 周。代码实战在这一步之后：实现 top-k MoE，比较辅助损失和偏置法在"负载不均–验证损失"平面上的位置；偏置更新可以理解为对偶上升，这一点要等第五步讲完对偶范数再回头体会。

**第四步｜AdamW：先把最常用的优化器写对。** 做作业 1 第 3–4 节，实现 AdamW。{{11267}} 估算 Adam 每步更新量的 RMS 约为 0.2，盯住 β₁、β₂ 怎样决定这个数——第 8 周对齐 Muon 和 Adam 的学习率时要用，代码实战里扫权重衰减时也拿它作对照。{{10588}} 说明 Adam 的二阶矩近似 Hessian 的平方，所以 Adam 本质上是近似的二阶方法，平方根就是这样来的；可以和第 4 周的 ONS 对照。

**第五步｜最速下降与对偶范数：Muon、Lion 和梯度下降是一回事。** 推导 5 是本周的核心：在不同范数的单位球里找"下降最快"的方向。Frobenius 范数给出普通梯度下降，ℓ∞ 范数给出逐元素 sign（signSGD、Lion），谱范数给出 UVᵀ（Muon）；三种情况下最大下降量都是对偶范数 ‖G‖_*，在 G = [[2, 1], [0, 1]] 上分别是 2.449、4、3.162。科学空间三篇平行读：{{10592}} 推导 Muon 的 msign(G) = UVᵀ，{{9473}} 介绍 Lion（就是推导 5 的 ℓ∞ 情形），{{11549}} 把推导 5 推广到"为什么偏爱各向同性"。{{10739}} 是 Moonlight 用 Muon 的实践经验，{{10648}} 从谱范数梯度引出新的权重衰减。

**第六步｜COS 511：RFTL、镜像下降、AdaGrad。** 有了对偶范数，COS 511 第 9 讲就顺了。推导 1 复现 RFTL 和镜像下降（OCO 书 5.2–5.3 节）：选一个正则函数，就选定了一种几何，regret 界用对偶范数度量梯度——和第五步是同一个结构。推导 2 证明单纯形上以熵为正则的 RFTL 就是 Hedge，第 0 周的 Hedge 在这里找到了来历，第 15 周还会用到。推导 3 是 AdaGrad 的界（OCO 书 5.6 节），和 {{11882}} 平行：它以 AdaGrad 为源头建立收敛框架，解释每个坐标的步长为什么取累积梯度平方和的平方根倒数。推导 4 把它接回第四步：Adam 的 vₜ 是带指数遗忘的 AdaGrad 分母。代码实战里在稀疏特征上比较 AdaGrad 和固定步长 OGD，就是推导 4 的实验版。优化器的其他视角：{{6234}}、{{6261}} 接第 2 周的动力学视角，{{7094}}、{{7387}} 是几个派生优化器，{{11530}} 用梯度精调学习率。

**支线。** 生成支线这周读扩散模型的条件控制和统一理论：{{9245}} 讲最优扩散方差，{{9257}} 讲条件控制生成（CFG），{{9262}}、{{9271}} 是统一扩散模型的理论篇和应用篇。可选的 CS231n 作业 2 的 BatchNorm 和 Dropout 两题，对应本周标题里的"正则化"。

| 主题 | 主线 / COS 511 | 科学空间（平行读） |
|---|---|---|
| Chinchilla 与拉格朗日乘子 | 主线推导 2；Chinchilla 3.3 节 | {{11928}}、{{9607}} |
| MoE 的几何意义 | 第 10 讲第 34–39 页 | {{10699}} |
| 辅助损失负载均衡 | 主线推导 3 | {{10735}} |
| 无辅助损失负载均衡 | 主线推导 4；论文 | {{10757}} |
| 最速下降与对偶范数 | 主线推导 5；OCO 书 5.2–5.3 节 | {{10592}}、{{9473}}、{{11549}} |
| AdaGrad 与 Adam | OCO 书 5.6 节；COS 511 推导 3–4 | {{11882}}、{{10588}} |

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
