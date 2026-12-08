=== 0 | 流模型与专家问题 | 12/7–12/13 | 约 19 小时（主线 5、COS 511 5、科学空间 ★ 3、配置环境 1、代码实战 5）
> **引子：** 两条线从同一个问题开始：怎样用几行公式算出复杂对象的"分数"。主线是第 7 讲的变量替换公式，COS 511 是第 1–2 讲的专家问题和 Hedge。两者在"指数加权"上第一次重合：softmax 就是 Hedge 的权重，第 15 周它会以 π⋆ ∝ π_ref·exp(r/β) 的样子再出现。
>
> **科学空间的作用：**
> - 「细水长flow」系列把变量替换公式一直讲到代码实现。
> - logsumexp 两篇说明了 Hedge regret 里那一项 ln N/η 是从哪来的。
> - "n 个正态最大值"一篇说明 Hedge 的上界几乎是紧的。
>
> **新增：** COS 511 整条线；einops。

### 主线

- **材料：** [第 7 讲课件](https://openpsi-project.github.io/DeepLearning2025/static_files/ppt/lec7-mar-31-watermark.pdf)、[B 站视频](https://www.bilibili.com/video/BV156dRY8E9g/)、[Lilian 讲流模型](https://lilianweng.github.io/posts/2018-10-13-flow-models/)
- **推导：**
  1. 【自出】x = μ + σz，证明 log p(x) = log N((x−μ)/σ) − log σ。μ = 1、σ = 2、x = 3 时，两种算法都得 −2.112。
  2. 【复现·科学空间】雅可比矩阵是三角阵时，行列式等于对角元之积，所以似然很便宜（[NICE](https://kexue.fm/archives/5776)、Lilian 的"Change of Variable"一节）。
  3. 【自出】xₜ = μₜ(x₍<ₜ₎) + σₜ(x₍<ₜ₎)·zₜ 是一个流，log p(x) = Σₜ[log N(zₜ) − log σₜ]。这是作业 6 第 2 题的雏形；配读 [TARFLOW](https://kexue.fm/archives/10667)。
- **动手：** [Tensor Puzzles](https://github.com/srush/Tensor-Puzzles) 或 [ARENA 0.0](https://learn.arena.education/chapter0_fundamentals/00_prereqs/)（新增）；开一个 Modal 账户。

### COS 511：第 1+2 讲

- **材料：** OCO 书第 1 章；2024 年 scribe [第 1 讲](https://drive.google.com/file/d/1GrItU7sg_4Pr5mNWDoCYfKMJqbJrAJK0/view)、[第 2 讲](https://drive.google.com/file/d/1h6NquH8vtbzF3Gxw725fqdwGCCWHxbVi/view)
- **推导：**
  1. 【复现】加权多数算法的犯错上界（OCO 书 1.3 节）。
  2. 【复现】Hedge 的 regret ≤ ln N/η + ηT/8（OCO 书 1.3 节）。
  3. 【复现·科学空间】max(x) < logsumexp(x) ≤ max(x) + ln n（[9070](https://kexue.fm/archives/9070)）。
  4. 【自出】令 Φ_T = −(1/η)·logsumexp(−η·L_T)，用第 3 题证明 min L − ln N/η ≤ Φ_T ≤ min L。x = (3, 1, 0) 时 logsumexp = 3.170，落在 (3, 4.099] 之内。
  5. 【自出】2 个专家、η = 1，三轮的损失依次是 (1,0)、(1,0)、(0,1)。权重依次是 (0.5, 0.5)、(0.269, 0.731)、(0.119, 0.881)；Hedge 总期望损失 1.650，regret 0.650 ≤ 上界 1.068。
  6. 【自出】Hedge 的界有多紧。N = 100、T = 10⁴，损失独立取 Bernoulli(½)。
     - 100 个标准正态最大值的期望精确值是 2.508，渐近公式 √(2 ln 100) 给出 3.035。
     - 预测 regret ≈ 50 × 2.508 = 125.4；上界 √(T·ln N/2) = 151.7。
     - 模拟 200 次得到 125.6 ± 0.5，所以上界只差一个常数。
- **作业：** 【原题】OCO 书 1.5 节习题。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 在二维 two-moons 数据上从零写一个 RealNVP（仿射耦合层，掩码交替），log-det 用主线推导 3 的 −Σ log σ。正确性检验：在 [−4, 4]² 上取 400×400 网格，Σ p(x)·Δx·Δy 应接近 1。
- **调参：** 耦合层数 K ∈ {2, 4, 8} × 隐层宽度 {64, 256} × 学习率 {1e-4, 3e-4, 1e-3}，画测试 NLL。再把 log σ 的 tanh 截断去掉，看大学习率下是否出现 NaN。
- **COS 511 实验：** N = 100、T = 10⁴ 的 Hedge，η ∈ {0.003, 0.01, 0.03, 0.061, 0.1, 0.3, 1, 3}，两种损失序列各重复 20–40 次（数字是我用代码跑出来的）：
  - 全部专家都是 Bernoulli(½)：regret 都在 125–130 左右，与 η 无关。原因是权重只依赖过去，本轮的期望损失恒为 ½。
  - 专家 1 是 Bernoulli(0.45)，其余 Bernoulli(½)：η = 0.003 时约 480；最坏情况最优的 η* = √(8 ln N/T) = 0.061 时约 92；η 在 0.3–3 之间约 35–45。
  - 结论：理论 η* 是为最坏情况调的，遇到有信号的实例就偏保守。
- **ARENA（新增）：** [0.1 Ray Tracing](https://learn.arena.education/chapter0_fundamentals/01_ray_tracing/)（批量张量运算和 einops）、[0.4 Backprop](https://learn.arena.education/chapter0_fundamentals/04_backprop/)（自己写一个 autograd）。
- **选做：**
  - [micrograd](https://github.com/karpathy/micrograd)，以及 [Zero to Hero](https://karpathy.ai/zero-to-hero.html) 的 makemore 第 4 讲（手写反向传播）。
  - [CS231n 作业 1](https://cs231n.github.io/assignments2026/assignment1/)：kNN、softmax、两层网络，手推梯度并做梯度检验。
- **交付：** 一张 NLL 扫参表；一张 Hedge 的 regret–η 曲线，两种序列画在同一张图上。

### 科学空间导读

:::kx
顺序：先读 NICE，再读 RealNVP，然后读光滑最大值和 logsumexp，最后读正态最大值。前两篇服务主线，后三篇服务 COS 511。
★ 5776 | 流模型为什么能精确算似然，以及加性耦合层 | 加性耦合层的雅可比行列式为什么恒等于 1 | 主线推导 2
★ 5807 | 仿射耦合、多尺度结构、1×1 可逆卷积 | 仿射耦合的 log-det 为什么只是 Σ log σ | 主线推导 3 的 −Σ log σₜ
★ 3290 | max 的光滑近似，也就是 logsumexp 的来历 | 温度趋于 0 时 logsumexp 回到 max | Hedge 里 η 的角色，η 大相当于温度低
★ 9070 | 上下界、Lipschitz 性、凸性等一组不等式 | 那个与输入无关的误差项 log n | COS 511 推导 3、4
★ 11390 | 最大值约按 √(2 ln n) 增长 | n 较小时这个渐近式偏大，偏多少 | COS 511 推导 6
☆ 10667 | 用 Transformer 做自回归流，就是主线推导 3 的现代版
☆ 5977 | 流模型和 VAE 怎样结合
☆ 6482 | 用 Lipschitz 约束让残差块可逆。第 4 周讲残差时会再碰到
☆ 5239 | 流模型能直接做最大似然，有隐变量的模型却要靠 EM，原因在这里
☆ 3534 | 熵的定义从哪里来，为第 15 周的最大熵分布打底
数 3638 | 熵的直观来源
数 2550 | 用生成函数计算概率，第 13 周算折现回报时会用到
数 3188 |
生 5253 | VAE 最直观的入门，和流模型对照着读
生 5343 | 从联合分布的 KL 推出 VAE
生 5716 | 用一个框架统一 VAE、GAN、AAE、ALI
:::

### 过关

能讲清"自回归高斯模型为什么是流"，以及 ln N/η 这一项从哪来。

=== 1 | RNN 的梯度与在线梯度下降 | 12/14–12/20 | 约 22 小时（主线 7、COS 511 6、科学空间 ★ 2、支线 LOBSTER 2、代码实战 5）
> **引子：** 主线是第 8 讲前半：因果卷积，以及 RNN 梯度按特征值的 T 次方缩放。COS 511 第 3 讲讲 OGD 的 √T regret。第 5 周会看到两者合成同一件事：delta rule 是一步 OGD，它的状态更新又是一个 RNN。
>
> **科学空间的作用：**
> - RNN 梯度问题的中文推导。
> - LRU 一篇：直接把特征值参数化，控制它的模长。
> - 「让炼丹更科学一些（一）」：把 OGD 的证明原样搬到 SGD 训练上。这个系列共 11 篇，会一路陪你到第 22 周。
> - 数学支线的随机游走：OGD 推导 4 里的 ±1 梯度序列，本身就是一个随机游走。
>
> **新增：** LOBSTER 订单流 tokenizer。

### 主线

- **材料：** [第 8 讲课件](https://openpsi-project.github.io/DeepLearning2025/static_files/ppt/lec8-4-7-watermark.pdf)第 1–41 页、[视频](https://www.bilibili.com/video/BV1DQ5jzXES7/)前半段、[WaveNet](https://arxiv.org/abs/1609.03499)、[Pascanu 2013](https://arxiv.org/abs/1211.5063)、[Karpathy 讲 RNN](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- **推导：**
  1. 【自出】因果卷积栈的感受野 = 1 + (k−1)·Σdᵢ。k=2、膨胀率 1,2,4,8 得 16；k=3、膨胀率 1,2,4 得 15；WaveNet（1 到 512 重复 3 次）得 3070。
  2. 【自出】标量 RNN：∂h_T/∂h₀ = w^T。T = 50 时，w = 0.9 得 0.00515，w = 1.1 得 117.4。
  3. 【自出】W = diag(0.5, 1.2)，T = 20 时两个方向分别缩放为 9.5×10⁻⁷ 和 38.3。一般的 W 可以对角化成 QΛQ⁻¹ 来分析（课件第 28–31 页）。
  4. 【复现·科学空间】‖∂hₜ/∂hₜ₋₁‖ ≤ γ·σ_max(W)，γ 是激活函数导数的上界（Pascanu 第 2 节；[7888](https://kexue.fm/archives/7888)）。
- **作业：** 【原题】[作业 6](https://openpsi-project.github.io/DeepLearning2025/static_files/homework/Homework_6.pdf) 第 3 题（PixelCNN 的盲区），对照 [Gated PixelCNN](https://arxiv.org/abs/1606.05328)。
- **动手：**
  - 空洞卷积的感受野检验：对一个输出位置反向传播，非零梯度应正好 16 个。
  - 支线（新增）：[LOBSTER 样本](https://lobsterdata.com/info/DataSamples.php) + [Nagy 等人](https://arxiv.org/abs/2309.00638)的 tokenizer 设计（事件类型、方向、相对中间价档位、数量分桶）。

### COS 511：第 3 讲

- **材料：** OCO 书 3.1–3.2 节；2024 年 scribe [第 3 讲](https://drive.google.com/file/d/1CQiuN-u4sbI57Vm_dmbptZNvsI4NrLDo/view)、[第 4 讲](https://drive.google.com/file/d/1irUdmgGgadQaqGMrD_GKuqLtSPoSzWxt/view)
- **推导：**
  1. 【复现】OGD 的 regret ≤ (3/2)·GD√T（OCO 书 3.1 节）；Ω(DG√T) 下界（OCO 书 3.2 节）。
  2. 【复现·科学空间】(1/T)Σ[L(θₜ) − L(θ*)] ≤ D²/(2Tη_T) + (G²/(2T))·Σηₜ（[9902](https://kexue.fm/archives/9902)），文中注明结果来自 Zinkevich 2003。
  3. 【自出】代入 ηₜ = D/(G√t)，并用 Σ1/√t ≤ 2√T：两项分别是 DG/(2√T) 和至多 DG/√T，合计 (3/2)·DG/√T。乘以 T 就是第 1 题的 (3/2)·GD√T。
  4. 【自出】K = [−1, 1]，gₜ = ±1，模拟 T = 10⁴ 步，确认 regret/√T ≤ 3。事后最优解是 x = −sign(Σgₜ)。

<h3 class="lab">代码实战与调参</h3>

- **实现：** 跟 [Zero to Hero](https://karpathy.ai/zero-to-hero.html) 的 makemore 第 5 讲，写一个分层因果卷积（WaveNet 式）的字符模型（[makemore](https://github.com/karpathy/makemore)）。用主线"动手"里的梯度检验，确认感受野是 16。
- **调参一（对照推导 2–3）：** 在 copy / adding 这类"长延迟"任务上比较普通 RNN 和 LSTM。
  - 普通 RNN 的 W_hh 用正交初始化，再乘谱半径 ρ ∈ {0.9, 1.0, 1.1}。
  - 梯度裁剪阈值取 {0.1, 1, 10, 不裁}。
  - LSTM 的遗忘门偏置取 {0, 1, 3}。
  - 记录每组能学会的最大延迟。按推导 2，ρ = 0.9 时 50 步后梯度只剩 0.005，ρ = 1.1 时放大到 117；裁剪只对后者有用。
- **调参二：** WaveNet 的膨胀率用 {1, 2, 4, 8} 和 {1, 1, 1, 1} 两种方案，参数量相同，比较验证损失。
- **COS 511 实验：** 第 3 讲推导 4 的 OGD，步长改成 ηₜ = c·D/(G√t)，c ∈ {0.1, 0.3, 0.71, 1, 3, 10}。
  - 界变成 (1/c + 2c)·√T，在 c = 1/√2 时最小，为 2.83√T。
  - 随机 ±1 梯度下，各个 c 的 regret/√T 均值都约 0.80，与 c 无关：因为 E[gₜxₜ] = 0，regret ≈ E|Σgₜ| ≈ √(2T/π)，而 √(2/π) = 0.798。这和第 0 周 Hedge 的 iid 情形是同一个道理。
- **ARENA（新增）：** [0.2 CNNs & ResNets](https://learn.arena.education/chapter0_fundamentals/02_cnns/)（因果卷积的前置）、[0.5.1 VAEs](https://learn.arena.education/chapter0_fundamentals/51_vaes/)（配科学空间 [5383](https://kexue.fm/archives/5383) 的重参数技巧）。
- **交付：** "能学会的最大延迟"随 ρ、裁剪阈值、遗忘门偏置变化的表。

### 科学空间导读

:::kx
顺序：先读 7888，配主线推导 4；再读 9902，配 COS 511 推导 2、3；LRU 那篇放到最后。
★ 7888 | RNN 梯度怎样随时间步连乘 | 他对"梯度消失"的定义：不是梯度变成 0，而是远处的梯度相对近处变得可以忽略 | 主线推导 2–4
★ 9902 | 在凸、有界域、梯度有界的假设下，SGD 的平均损失收敛 | 展开 ‖θₜ₊₁ − θ*‖²，再做望远镜求和 | COS 511 推导 2、3
★ 9554 | LRU 用复数对角矩阵来参数化转移矩阵 | 怎样把特征值的模长直接约束在 1 以内 | 主线推导 3：特征值正是这个问题的控制变量
☆ 9783 | 非线性递推也能并行，是第 5 周 parallel scan 的预备
☆ 5643 | 把 RNN 看成 ODE 的离散化，衔接第 2 周的动力学视角
☆ 11469 | 去掉"有界域"假设
☆ 4582 | 用梯度评估输入的重要性，第 21 周的归因方法会接上
数 3749 | 系列导言
数 3750 | COS 511 推导 4 里 Σgₜ 的分布就是这里的随机游走
数 3762 | 第 17 周的 Kalman 滤波会用到
生 5383 | 重参数技巧和 KL 项
生 6088 |
生 6024 |
:::

### 过关

说清梯度消失和 √T 分别由什么决定；能指出 9902 和 OCO 书 3.1 节证的是同一个定理。

=== 2 | LSTM、word2vec 与离线凸优化 | 12/21–12/27（圣诞周） | 约 22 小时（主线 7、COS 511 5、科学空间 ★ 3、beam search 代码 1、代码实战 6）
> **引子：** 主线是第 8 讲后半：LSTM、word2vec、beam search。COS 511 第 4 讲讲离线凸优化，吴翼作业 1 也在这周做，用的是同一套工具。
>
> **科学空间这周最密，五篇 ★ 正好覆盖第 8 讲后半：**
> - Embedding 就是查表。
> - Word2Vec 的原理。
> - Word2Vec 等价于对共现矩阵做 SVD。
> - 噪声对比估计，即负采样为什么成立。
> - 优化算法的 ODE 视角。
>
> 圣诞周时间多的话，☆ 和支线可以多读。
>
> **新增：** 在订单流 token 上训练 LSTM。

### 主线

- **材料：** 第 8 讲第 42–103 页、[视频](https://www.bilibili.com/video/BV1DQ5jzXES7/)后半段、[colah 讲 LSTM](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)、[Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/)、[word2vec](https://arxiv.org/abs/1310.4546)
- **推导：**
  1. 【自出】∂cₜ/∂cₜ₋₁ = diag(fₜ)。f = 0.99 时，50 步后为 0.605；对比第 1 周 w = 0.9 时的 0.005。
  2. 【自出】负采样损失的梯度：(1 − σ(u_o·v_c))·u_o − Σₖ σ(uₖ·v_c)·uₖ。
  3. 【自出】V = 50,000 时，层次 softmax 只需要 16 个 sigmoid。
  4. 【自出】P(A) = 0.6，P(B) = 0.4；P(·|A) = (0.5, 0.5)，P(·|B) = (0.9, 0.1)。greedy 解码得 0.30，最优序列 BA 得 0.36，宽度 2 的 beam search 能找到它。
  5. 【自出】长度归一化：不归一化时短序列胜（−1.386 对 −2.043），归一化后长序列胜（−1.386 对 −0.511）。
  6. 【自出】（新增）SGNS 的最优点。对某一对词 (w, c)，记 x = u·v，A = #(w,c)，B = k·#w·#c/|D|。
     - 目标 A·log σ(x) + B·log σ(−x) 对 x 求导，令导数为零，得 eˣ = A/B，也就是 x = PMI(w,c) − ln k。
     - 数值：A = 20，#w = 100，#c = 50，|D| = 1000，k = 5，得 B = 25，x = ln 0.8 = −0.223。
     - 配读 [4233](https://kexue.fm/archives/4233)。
- **作业：** 【原题】作业 6 第 1、2 题。
- **动手：** [编程项目 4](https://openpsi-project.github.io/DeepLearning2025/static_files/courseproject/CodingProject4_2024.zip) 的 LSTM 部分（数据下不了就用订单流 token）；手写 beam search。

### COS 511：第 4 讲

- **材料：** OCO 书第 2 章、[Summers 笔记](https://drive.google.com/file/d/1-eMNdOI7jzTZ0C2PUpb37o9qiwxqol7S/view)
- **推导：**
  1. 【复现】hₜ₊₁ ≤ (1 − α/β)·hₜ（OCO 书 2.2 节）。
  2. 【自出】½(x₁² + 100x₂²)，要把误差降到 10⁻⁶ 约需 100·ln(10⁶) ≈ 1382 步。
  3. 【复现·科学空间】把动量 SGD 写成二阶 ODE 的离散化（[5655](https://kexue.fm/archives/5655)）。读完对照：步长 1/β 对应 ODE 的哪个时间尺度？
- **作业：** 【原题】吴翼[作业 1](https://openpsi-project.github.io/DeepLearning2025/static_files/homework/Homework_1__2025.pdf)：下降引理、梯度下降收敛、动量反例、牛顿法二次收敛。

<h3 class="lab">代码实战与调参</h3>

- **实现：** [CS224N 作业 2](https://web.stanford.edu/class/cs224n/assignments_w26/a2.pdf) 的 word2vec 部分：手推并实现 SGNS 的梯度，对应主线推导 2。
- **调参（验证主线推导 6）：** 在一个小语料上训练 SGNS，负样本数 k ∈ {1, 5, 15}，维度取足够大（≥ 300），训练到收敛。
  - 对高频词对画 u·v 对 PMI 的散点图。预期斜率接近 1，截距是 −ln k；k 从 1 换到 5，整体下移 ln 5 = 1.61。
  - 把维度降到 {25, 50}，偏离会变大：低秩约束下，不能让每一对词都取到各自的最优点。
- **COS 511 实验（第 4 讲推导 2 的二次函数）：** ½(x₁² + 100x₂²)，从 (1, 1) 出发，把 f 降到初值的 10⁻⁶。我用代码跑出的步数：
  - GD（η = 1/β）：458 步。比推导 2 的上界 1382 少，因为 η = 1/β 一步就把 x₂ 方向清零，x₁ 方向的 f 每步按 (1 − 1/κ)² 收缩。
  - heavy-ball 取理论最优 η = 4/(√L + √μ)² = 0.0331、β = ((√κ − 1)/(√κ + 1))² = 0.669：58 步。
  - Nesterov（η = 1/L，动量 (√κ − 1)/(√κ + 1) = 0.818）：63 步。
  - 再把 η、β 在最优值附近各偏 ±30%，看步数对哪个更敏感。
- **ARENA（新增）：** [0.3 Optimization](https://learn.arena.education/chapter0_fundamentals/03_optimization/)：手写 SGD、动量、Adam，用 W&B 做超参扫描。
- **选做（圣诞周时间多时）：**
  - [编程项目 4](https://openpsi-project.github.io/DeepLearning2025/static_files/courseproject/CodingProject4_2024.zip) 的 LSTM 部分；CS224N 作业 2 的后半，依存句法分析。
  - MIT [6.S184](https://diffusion.csail.mit.edu/2026/) 的三个 lab。flow matching 训练的是连续时间的流，不需要第 0 周那样算 log-det，正好和第 0 周对照。
- **交付：** u·v 对 PMI 的散点图（三个 k 叠在一起）；三种优化器的步数表。

### 科学空间导读

:::kx
顺序：4122 → 4299 → 4233 → 5617，这四篇是一条链，从 Embedding 一路到负采样的理论；5655 放在 COS 511 推导之后读。
★ 4122 | Embedding 层就是 one-hot 向量乘一个矩阵 | "查表"和"矩阵乘"为什么等价 | 第 6 周算 GPT-2 参数时的嵌入矩阵
★ 4299 | CBOW、Skip-gram、层次 softmax、负采样 | 层次 softmax 如何把 V 次运算降到 log V 次 | 推导 2、3
★ 4233 | Word2Vec 近似于对共现矩阵做分解 | 分解的是哪个矩阵 | 推导 6 给出的精确答案：PMI 减去 ln k
★ 5617 | 把密度估计变成"真样本对噪声"的二分类 | 二分类的最优判别器里为什么藏着真实密度 | 推导 2、6，负采样就是 NCE 的简化版
★ 5655 | SGD 和动量都是某个 ODE 的数值解 | 动量对应二阶 ODE 里的阻尼项 | COS 511 推导 3
# 词向量
☆ 4208 | 没有激活函数的自编码器等价于 SVD
☆ 4216 | SVD 相当于一种软聚类
☆ 7695 | 推出 n > 8.33 log N
☆ 4667 | 从点互信息出发设计词向量，和推导 6 一起读
# LSTM 与解码
☆ 6621 | 让 LSTM 的门学出句法层次
☆ 5861 | 附 beam search 实现，可以对照你的代码
☆ 7500 | 配推导 5 的长度问题
☆ 8128 | 为什么解码会陷入重复
☆ 7259 | 训练和解码不一致的问题
# softmax 与熵（对应课件第 84–87 页）
☆ 6620 |
☆ 3567 | 最大熵模型和 softmax、逻辑回归是同一个东西
☆ 10145 | Sparsemax、Entmax 等替代品
# 优化
☆ 7469 | 光滑性假设放宽之后，配 COS 511 第 4 讲
☆ 9660 | 连续时间的梯度下降；第 14 周的镜像下降还会用到
☆ 4277 |
# 支线
N 4695 | 维特比解码是精确版的 beam search
N 4669,4671,4675,4681 | 「更别致的词向量模型」其余几篇
N 6877,7818 | 双向解码、TeaForN
N 4304,4316,4402,4515 | Word2Vec 系列的应用和代码篇
N 8711 |
数 3757,3766 | 路径积分系列，第 5 篇含股价模型
生 4439 | GAN 入门首选
生 6181 |
:::

### 过关

beam search 能跑；能从 SGNS 的目标函数推出 PMI − ln k；能解释条件数为 100 的二次函数为什么要大约 1400 步。

=== 3 | 注意力、位置编码与强凸 OCO | 12/28–1/3 | 约 22 小时（主线 7、COS 511 6、科学空间 ★ 4、代码实战 5）
> **引子：** 主线是第 9 讲前半：√d 缩放、位置编码、完整推出 RoPE。COS 511 第 5 讲讲强凸带来的对数 regret，两边的共同点是"曲率决定速度"。
>
> **科学空间这周是主力：**
> - RoPE 是苏剑林提出的，「Transformer升级之路」第 1、2 篇是第一手推导。
> - 缩放因子有两篇互补：熵不变性推出缩放应随 log n 变，梯度最大化推出 1/√d。
>
> **新增：** RoPE 的完整推导；log n 缩放。

### 主线

- **材料：** [第 9 讲课件](https://openpsi-project.github.io/DeepLearning2025/static_files/ppt/lec9-4-14-watermark.pdf)第 1–56 页、[CME 295 第 1 讲](https://www.youtube.com/watch?v=114i2Kz-LZA)、[Karpathy 从零写 GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)、[Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/)、[Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)、[Transformer Explainer](https://poloclub.github.io/transformer-explainer/)
- **推导：**
  1. 【自出】q、k 各分量独立，均值 0、方差 1 时，Var(q·k) = d。d = 64 时，softmax([8, 0]) 的较大值是 0.99966，缩放后是 0.731。
  2. 【自出】不加位置编码、不加掩码时，SelfAttn(PX) = P·SelfAttn(X)。配读 [10347](https://kexue.fm/archives/10347)。
  3. 【复现·科学空间】⟨R_m q, R_n k⟩ = ⟨q, R_(n−m) k⟩（[8265](https://kexue.fm/archives/8265)、[RoPE 论文](https://arxiv.org/abs/2104.09864) 3.2 节）。
     - 【自出】数值：θ = π/6，q = k = (1, 0)，(m, n) = (2, 5) 和 (4, 7) 时内积都为 0。
  4. 【复现·科学空间】PE(t+k) = M_k·PE(t)，M_k 由 2×2 旋转块组成（[8231](https://kexue.fm/archives/8231)）。
  5. 【自出】（新增）为什么缩放要随 log n 变。只有 1 个相关 key、logit 为 s，其余 n−1 个为 0。
     - 相关 key 的权重是 eˢ/(eˢ + n − 1)。要让它保持 0.5，需要 s = ln(n−1)。
     - n = 512 时 s = 6.236，n = 4096 时 s = 8.318，比值 1.334，约等于 log 4096/log 512 = 4/3。
     - 配读 [8823](https://kexue.fm/archives/8823)。
- **动手：** [ARENA 1.1](https://learn.arena.education/chapter1_transformer_interp/01_transformers/) 前半。

### COS 511：第 5 讲

- **材料：** OCO 书 3.3–3.4 节；2024 年 scribe [第 5 讲](https://drive.google.com/file/d/15jZL8wDp3QoV-wZ5olrjSjOQRwG3V3kn/view)
- **推导：**
  1. 【复现】强凸时 regret ≤ (G²/(2α))·(1 + log T)（OCO 书 3.3 节）。
  2. 【自出】fₜ(x) = (x − aₜ)²，x ∈ [−1, 1]，aₜ = ±1：α = 2、G = 4，T = 10⁴ 时上界约 40.8。比较 1/(αt) 和 1/√t 两种步长的实际 regret。
  3. 【复现】SGD 的收敛率（OCO 书 3.4 节）。
- **作业：** 【原题】2019 年[作业 1](https://drive.google.com/open?id=1ofqeXmLS-Q0cB78Z5A2eKTYnKxnkHjE-)。

<h3 class="lab">代码实战与调参</h3>

- **实现：** [CMU 11-711 作业 1：Build Your Own LLaMa](https://cmu-l3.github.io/anlp-spring2026/assignments/assignment1)，实现 RoPE、注意力和 Llama 块，再用它做分类和生成。RoPE 写完先做单元检验：随机取 q、k，验证 ⟨R_m q, R_n k⟩ 只依赖 n − m（推导 3）。
- **调参一（验证推导 1）：** 初始化时 n = 128 个 key，q、k ~ N(0, I)。我用代码跑出的结果：
  - 不缩放：d = 16、64、256 时，最大注意力权重平均为 0.53、0.77、0.89，熵为 1.63、0.67、0.29。
  - 除以 √d：最大权重都约 0.07，熵约 4.37，与 d 无关（上限是 ln 128 = 4.85）。
- **调参二：** 在 [Karpathy 的 GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) 上训练，d_head ∈ {16, 64, 256} × {缩放, 不缩放} × 学习率 {3e-4, 1e-3, 3e-3}，标出不缩放时哪些组合不收敛。
- **大作业（新增）：** [CS224N 作业 3](https://web.stanford.edu/class/cs224n/assignments_w26/a3.pdf)：自注意力的数学题，加一个 Transformer 的代码实现和训练。
- **选做：**
  - [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer)。
  - [Princeton COS 484 作业 3](https://princeton-nlp.github.io/cos484/assignments/a3_s26.pdf) 第 2 题：时间序列上的掩码自注意力，和订单流支线直接相关。
- **交付：** 注意力熵对 d 的曲线（缩放、不缩放两条）；扫参的发散区域图。

### 科学空间导读

:::kx
顺序：4765 → 8231 → 8265 → 8823 → 9812。先把 Transformer 和位置编码读完，再读两篇缩放。
★ 4765 | Q/K/V、多头、位置编码，附代码 | 为什么说注意力本身"不认识位置" | 推导 2
★ 8231 | 用泰勒展开说明正弦位置编码为什么能表达相对位置 | 位置平移对应一个旋转矩阵 | 推导 4
★ 8265 | 用复数推出 RoPE | "用绝对位置的写法，得到相对位置的效果"这一步 | 推导 3
★ 8823 | 缩放应带一个 log n 因子，让注意力分布的熵不随长度变化 | 熵和序列长度之间的关系 | 推导 5
★ 9812 | 从"让梯度尽量大"推出 1/√d | 推导用的假设和推导 1 有什么不同 | 推导 1
# 位置编码
☆ 8130 | 各种位置编码一览
☆ 9403 |
☆ 8397 | RoPE 推广到图像
☆ 10347 | 因果掩码已经打破对称性，那为什么还要位置编码
# softmax 与熵
☆ 9034 |
☆ 9588 | 用 JL 引理解释 log n 因子
☆ 8829 |
☆ 9019 | 比较 softmax 的各种替代归一化
# 注意力本身
☆ 7430 | 不用 Q、K 交互的注意力也有效
☆ 9593 | softmax 注意力天然抗噪
☆ 7076 | 高维随机向量几乎正交，这是推导 1 的几何版
# 支线
数 3154 | 高维几何直觉
数 9147 |
数 9931 |
生 6316,6331,6612 | 判别器学出能量函数，生成器用朗之万动力学去采样
:::

### 过关

能写出注意力里每个张量的形状；能说清 1/√d 和 log n 两种缩放各自针对什么问题；能说清强凸为什么能把 regret 从 √T 降到 log T。
