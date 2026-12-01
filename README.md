<div align="center">
  <img src="media/logo.png" width="150" alt="Open-VLA-TTT logo">
  <h1>Open-VLA-TTT</h1>
  <p><strong>面向视觉语言动作模型的测试时记忆机制研究</strong></p>
  <p>中文 · <a href="README.en.md">English</a></p>
  <p><a href="#ttt-机制原理">TTT 机制原理</a> · <a href="#方法概览">方法概览</a> · <a href="#记忆变体">记忆变体</a> · <a href="#文档导航">文档导航</a> · <a href="docs/portable-training.md">快速开始</a></p>
</div>

## 简介

机器人在连续决策中如何利用历史观测？Open-VLA-TTT 以 Evo-1 与 Evo1-GR00T-style VLA 为基座，探索可微快权重记忆的接入位置、读写协议与更新方式，将历史信息引入视觉语言表征和动作生成过程。

项目通过独立的 LeRobot policy plugin 组织基座与记忆变体，并提供序列采样、TBPTT、episode 状态管理及训练评测入口。各变体的具体语义与适用边界见对应指南；方法图展示设计，不代表任务效果结论。

## TTT 机制原理

本项目主要研究 **TTT as memory**：把一个小模型的快权重作为 episode 内的记忆状态，通过自监督学习更新它，再让后续决策读取历史信息。这里的“训练”在部署时仍会发生，但只更新指定的快权重状态。TTT 是更广泛的概念，也可以使用旋转预测、重建等任务进行测试时适应；下文讨论的是 TTT Layers、Titans 所使用的关联记忆思路。

### 1. 记忆在哪里，k、v、q 各是什么

记忆模型记为 $f_{\phi}$，其中 $\phi$ 是随当前 episode 改变的快权重；$\theta$ 表示通过离线训练学习、部署时固定的慢参数。一次历史写入与后续读取可以写成：

$$
k_t=W_Kx_t^{\mathrm{write}},\qquad
v_t=W_Vx_t^{\mathrm{write}},\qquad
q_s=W_Qx_s^{\mathrm{read}}.
$$

| 符号 | 作用 | 直观理解 |
| --- | --- | --- |
| $k_t$（key） | 写入时的输入 | 这条信息通过什么线索被找到 |
| $v_t$（value） | 写入时的目标 | 希望以后取回的内容 |
| $q_s$（query） | 读取时的输入 | 当前决策需要寻找什么信息 |
| $\phi_t$ | 更新后的快权重状态 | 已经吸收历史关联的记忆模型参数 |

写入和读取的特征来源由连接结构决定，可能来自不同模块或不同时刻。上式省略了归一化、偏置、多头拆分与位置编码；例如单头实现还对 q/k 加入时间 RoPE，实际匹配也会受位置影响。

**“写入 k/v”指更新参数以拟合 k→v 的关联**，并非把向量逐条追加到列表。Transformer KV cache 显式保留历史 k/v；这里则把历史压缩进固定大小的快权重，可能发生遗忘、干扰和信息损失。

### 2. 从写入损失推导权重更新

内循环的自监督目标是：给定 key，让记忆模型的输出接近 value。

$$
\mathcal L_{\mathrm{write}}(\phi;k_t,v_t)
=\frac12\left\|f_{\phi}(k_t)-v_t\right\|_2^2,
\qquad
\phi_t=\phi_{t-1}-\eta\nabla_{\phi}
\mathcal L_{\mathrm{write}}(\phi_{t-1};k_t,v_t).
$$

这里不需要动作标签：k/v 都可以从当前可见特征生成。在这次内循环更新中，求导的对象是快权重 $\phi$，而不是投影矩阵 $W_K,W_V$；这些投影可以在外循环中学习。

为了看清数学过程，暂时使用**无偏置线性模型** $f_M(k)=Mk$，约定 $k\in\mathbb R^{d_k}$、$v\in\mathbb R^{d_v}$ 都是列向量，$M\in\mathbb R^{d_v\times d_k}$。将误差按维度展开：

$$
\mathcal L_{\mathrm{write}}
=\frac12\sum_a\left(\sum_b M_{ab}k_b-v_a\right)^2.
$$

链式法则给出每个参数的导数，再将它们组合成矩阵梯度：

$$
\frac{\partial\mathcal L_{\mathrm{write}}}{\partial M_{ab}}
=(Mk-v)_a k_b,
\qquad
\nabla_M\mathcal L_{\mathrm{write}}=(Mk-v)k^\top.
$$

因此一次梯度下降得到：

$$
\boxed{M'=M-\eta(Mk-v)k^\top=M+\eta(v-Mk)k^\top.}
$$

其中 $(v-Mk)$ 是“当前还缺多少内容”，外积 $(v-Mk)k^\top$ 则把这次修正与输入线索 k 联系起来。$M'$ 是更新后的矩阵，不是对 M 求导的符号。

例如，把 M、k、v 都简化为数字，取 $M=0,k=1,v=3,\eta=0.5$，则 $M'=1.5$。同样输入 1，输出从 0 变成 1.5，写入损失从 4.5 降到 1.125。继续对同一条数据更新，输出会依次变成 2.25、2.625，逐渐接近 3。这只是说明更新方向；实际通常只进行有限次更新，并不要求精确满足每条 $f(k)=v$。

### 3. 为什么写入 f(k)≈v，会影响后面的 f(q)

**写入不会让任意 q 都返回 v。** 对上述线性模型，将查询 q 代入更新后的矩阵：

$$
\begin{aligned}
f_{M'}(q)
&=M'q\\
&=Mq+\eta\underbrace{(v-Mk)}_{\text{写入的修正}}
\underbrace{(k^\top q)}_{\text{查询与写入线索的匹配}}.
\end{aligned}
$$

这说明：写入改变了模型对后续查询的响应；改变多少，取决于 q 在 k 方向上的分量。对于单位范数向量，内积就是余弦相似度；一般情况下，它还受向量模长影响。这个匹配项是权重更新后做矩阵乘法自然产生的，不需要额外保存 k 再显式搜索。

取一个与上段标量例子独立的例子：从 $M=\begin{bmatrix}0&0\end{bmatrix}$ 开始，写入 $k=(1,0)^\top,v=3$，使用 $\eta=1$，得到 $M'=\begin{bmatrix}3&0\end{bmatrix}$。

| 后续查询 q | 输出 $M'q$ | 含义 |
| --- | --- | --- |
| $(1,0)^\top$ | 3 | 与写入线索完全匹配 |
| $(0.8,0.6)^\top$ | 2.4 | 部分匹配，产生部分响应 |
| $(0,1)^\top$ | 0 | 与写入线索正交，这次写入不影响该查询 |

可以把这个例子想象为：**写入使模型沿 k 的方向产生了与 v 对应的响应，读取用 q 激活这个响应。** 若 q=k 且 $\|k\|=1$，则 $M'k=(1-\eta)Mk+\eta v$；在 $\eta=1$ 的这个特殊情形下，一步即可拟合该关联。

上述内积结论对这里的线性模型是精确的。项目实际使用两层 GeLU MLP，更新可能改变多个输入区域的响应，不能将任意 MLP 的检索都等同于一次 k/q 内积，也不能保证相似查询一定精确返回同一个 v。

### 4. 谁来学习“合适的查询”和“值得记住的内容”

例如，历史观测看到“钥匙放在抽屉里”，当前任务需要取钥匙。理想情况下，历史 key 提供关于钥匙的检索线索，value 保留位置等信息，当前 query 则能找到这条关联。真实向量通常是分布式表示，不要求某个维度就对应“钥匙”或“抽屉”。

单独拟合 $f(k)\approx v$ 并不能保证得到有用记忆。例如，让所有 value 都变成零也可能降低写入损失；若一个固定映射已经能处理全部 k/v，也可能不需要利用历史。因此，**最终动作目标需要训练整套读写机制，让历史写入确实有助于后续动作预测**。

用普通 GD 和先写后读的简化时序表示两层优化：

$$
\begin{aligned}
\phi_0&=\phi_0(\theta),\\
\phi_t(\theta)&=\phi_{t-1}(\theta)-\eta_{\theta}
\nabla_{\phi}\mathcal L_{\mathrm{write}}
\bigl(\phi_{t-1}(\theta);k_t(\theta),v_t(\theta)\bigr),\\
r_t&=f_{\phi_t(\theta)}(q_t(\theta)),\\
\mathcal L_{\mathrm{outer}}(\theta)
&=\sum_t\ell_{\mathrm{action}}
\bigl(g_{\theta}(x_t^{\mathrm{read}},r_t),y_t\bigr).
\end{aligned}
$$

其中 $g_{\theta}$ 概括读取结果与动作模型的融合，$y_t$ 表示动作训练所需的监督；项目基座采用 Flow Matching，$\ell_{\mathrm{action}}$ 对应其动作生成目标。此处省略噪声、flow time、掩码与损失归一化；各变体的读写顺序以对应指南为准。

| 阶段 | 优化目标 | 更新对象 |
| --- | --- | --- |
| 内循环，训练和部署时均执行 | k/v 自监督重建损失 | 当前样本的快权重状态 $\phi_t$ |
| 外循环，离线训练时执行 | 动作生成损失 | 被配置为可训练的慢参数：Q/K/V 投影、初始快权重、更新器、融合模块，以及按配置解冻的基座参数 |

外循环反向传播经过“读取 → 历史快权重更新 → 写入特征与投影”的计算路径，学习怎样生成有用的 k/v/q。内循环虽然只对快权重求梯度，训练时仍需保留这个梯度计算本身的计算图，以便动作损失进一步优化读写机制。这里不是简单地把两个损失相加后交给同一个优化器。

部署时固定慢参数，按当前 episode 的输入继续更新快权重，不需要真实动作标签。训练采用 TBPTT 时，片段边界的 detach 保留记忆数值，但截断跨边界的梯度：后续动作损失无法直接训练已被截断的更早写入操作。这也是序列采样与 TBPTT 长度会影响记忆学习的原因。

### 5. 多条记忆为什么会干扰，为什么需要遗忘

对当前关联 $(k_t,v_t)$ 做一次线性更新，也可能改变旧 key $k_j$ 的输出：

$$
M'k_j=Mk_j+\eta(v_t-Mk_t)(k_t^\top k_j).
$$

当两条线索不正交时，新写入会影响旧读取；若相同 key 需要对应不同 value，还需要时间、上下文等信息来区分，或通过更新覆盖旧内容。固定大小的快权重不能无损保存任意数量的独立关联。

项目除普通 GD 外，还提供动量与衰减更新。用 $S_t$ 表示动量状态，$\mu_t$ 表示动量系数，$\alpha_t$ 表示衰减系数：

$$
S_t=\mu_tS_{t-1}-\eta_t\nabla_{\phi}\mathcal L_{\mathrm{write}},
\qquad
\phi_t=(1-\alpha_t)\phi_{t-1}+S_t.
$$

动量累计近期的更新方向，衰减减弱已有权重的贡献。这些机制用于调节写入和保留的平衡，并不保证自动识别所有重要信息。具体开关、系数与其他更新器见 [TTT 配置](configs/ttt/README.md)及各变体指南。

### 6. 推导与本项目实现的对应关系

| 原理 | 实现入口 | 需要区分的细节 |
| --- | --- | --- |
| k/v 写入、q 读取 | [`AssociativeMemory`](src/lerobot_policy_vla_ttt/ttt/memory.py) · [`HeadedMemory`](src/lerobot_policy_vla_ttt/ttt/headed_memory.py) | `write()` 返回新状态；`read()` 不更新状态。不同连接决定特征来源、读写顺序与融合方式 |
| 可学习的初始快权重 | [`FastMLP`](src/lerobot_policy_vla_ttt/ttt/fast_models.py) · [`HeadedMLP`](src/lerobot_policy_vla_ttt/ttt/headed_memory.py) | 实际为两层 GeLU MLP；初始参数通过外循环学习，episode 内使用独立状态副本 |
| 普通梯度下降 | [`GradientDescent`](src/lerobot_policy_vla_ttt/ttt/updates/gradient_descent.py) | 学习率经 softplus 保持为正，其参数也可由外循环学习 |
| 动量与衰减 | [`MomentumDecay`](src/lerobot_policy_vla_ttt/ttt/updates/momentum_decay.py) | 可使用数据依赖系数；禁止写入的样本同时保持快权重和动量不变 |
| reset 与 detach | [`FastWeightState`](src/lerobot_policy_vla_ttt/ttt/state.py)及各记忆类的 `reset_rows()` | reset 恢复学习到的初始快权重并重置相关状态；detach 只截断梯度，不清除已有记忆 |
| episode 训练与 TBPTT | [`backward_episode`](src/lerobot_policy_vla_ttt/training/episode_parallel/engine.py) | 在片段内累计动作损失并反传，片段边界分离快权重状态的计算图 |

上面的 $\frac12\|f(k)-v\|^2$ 为便于手算的单条关联目标。代码实际使用多 token 的平方误差均值：单头按有效 token/特征维度归一化，多头还平均 head 维度，最后对 batch 求和。这会改变梯度尺度，因此不能直接照搬手算例子的学习率数值；实际代码使用行向量乘权重的约定，与推导中的列向量写法相差转置。一次写入也可能同时拟合多个 token，而不是分别把每一条关联拟合到零误差。

评估记忆是否有效，需要观察后续动作表现及历史依赖任务的对照结果，例如在相同读取时刻比较保留历史状态与重置状态。**写入损失下降只说明 k/v 关联拟合得更好，本身不能证明机器人利用了历史。**

原理参考：[TTT Layers](https://arxiv.org/html/2407.04620v1)（第 2.1–2.3 节）、[Titans](https://arxiv.org/html/2501.00663v1)（第 3 节）；更广义的测试时适应可参见 [Test-Time Training，ICML 2020](https://proceedings.mlr.press/v119/sun20b.html)。上述线性手算用于解释机制，不代表本项目完整复现这些论文的模型与实验配方。

## 方法概览

### Evo1-GR00T-style 基座

视觉语言上下文与机器人状态共同条件化动作专家，通过 Flow Matching 生成动作块。该无记忆基座为记忆接入与对照提供统一起点。

[![Evo1-GR00T-style 基座架构](media/evo1-groot.svg)](media/evo1-groot.svg)

<p align="center"><a href="docs/evo1-groot-baseline.md">基座设计、初始化与训练</a></p>

### MAC · MAG · MAL：VLM 中的记忆连接

三类连接分别从上下文增强、并行门控和层间变换的角度，将快权重记忆接入视觉语言模型。它们复用共享记忆组件，但保留各自的读写位置与连接结构。

[![MAC、MAG 与 MAL 核心机制对照](media/mac-mal-mag.svg)](media/mac-mal-mag.svg)

<p align="center"><a href="docs/titans.md">连接结构与更新规则</a> · <a href="configs/ttt/README.md">配置与消融开关</a></p>

### AQMem · T²Mem-style：观测记忆与动作生成

观测分支负责记忆写入，动作生成通过不同查询与接口读取记忆。该分支显式区分观测更新与动作去噪过程；动作 token、本体状态与 flow time 不进入其记忆写入路径。

[![AQMem 与 T²Mem-style 观测记忆架构](media/aqmem-t2mem.svg)](media/aqmem-t2mem.svg)

<p align="center"><a href="docs/observation-memory.md">观测时钟、读写协议与接口定义</a></p>

## 记忆变体

| 变体 | 主要接入位置 | 连接方式 | 详细说明 |
| --- | --- | --- | --- |
| RoboTTT | 动作专家，attention 与 FFN 之间 | update-then-read，维护序列状态与逐去噪累计 | [指南](docs/robottt.md) |
| MAC | VLM attention 上下文 | 检索旧记忆作为 K/V 前缀，写入 attention 输出，再读取并门控融合 | [指南](docs/titans.md) |
| MAG | VLM attention 并行分支 | attention 与 memory 处理同一输入，通过门控融合 | [指南](docs/titans.md) |
| MAL | VLM attention 之前 | memory 读出作为 attention 输入 | [指南](docs/titans.md) |
| AQMem | 动作 attention 之后、FFN 之前 | 动作 attention 输出查询观测记忆 | [指南](docs/observation-memory.md) |
| T²Mem-style | 观测接口与后续动作 attention | VL 摘要查询记忆，检索结果进入接口并供下一层 attention 使用 | [指南](docs/observation-memory.md) |

这些名称表示本项目中的适配实现；具体结构与原方法的差异在各指南中说明。

## 文档导航

**首次使用：** [跨机器训练快速开始](docs/portable-training.md) → [机器配置模板](configs/machine.example.toml) → [基线训练与评测](docs/baselines.md)。

| 阅读主题 | 文档入口 | 内容 |
| --- | --- | --- |
| TTT 基础原理 | [TTT 机制原理](#ttt-机制原理) | k/v 写入、梯度推导、q 检索、内外循环与直观例子 |
| 完整使用说明 | [使用指南](docs/usage-guide.md) | 原 README 全文：安装、基线训练与恢复、checkpoint 转换、rollout、测试及 processor 兼容细节 |
| 环境与部署 | [跨机器部署](docs/portable-training.md) · [机器配置](configs/machine.example.toml) | 模型、数据、缓存及输出路径 |
| 基座与快照 | [Evo1-GR00T](docs/evo1-groot-baseline.md) · [Evo-1 快照](docs/evo1-snapshot.md) | 独立策略、初始化与本地源码组织 |
| 记忆机制 | [RoboTTT](docs/robottt.md) · [MAC/MAG/MAL](docs/titans.md) · [AQMem/T²Mem](docs/observation-memory.md) | 连接方式、状态生命周期与读写协议 |
| 配置与消融 | [TTT 配置](configs/ttt/README.md) | 记忆输入、更新规则与训练选项 |
| 序列与 episode 训练 | [训练指南](docs/episode-parallel-training.md) | 完整 episode、交替优化、单卡与多卡入口 |
| 评测与部署 | [Baseline 操作指南](docs/baselines.md) · [RoboMME 记忆评测](docs/robomme-memory-evaluation.md) | 隔离环境、server-client 评测与评测协议 |
| 验证记录 | [实验文档](docs/experiments) · [GPU 资源与恢复记录](docs/experiments/2026-10-12-bptt-resource-validation.md) | 已有验证过程及适用边界 |
| 来源与兼容性 | [UPSTREAM](UPSTREAM.md) · [LICENSE](LICENSE) | 固定版本、导入修改与许可证 |

安装版本约束、旧单环境评测入口、下载约定和 processor 恢复注意事项均保留在[完整使用指南](docs/usage-guide.md)中。命令默认在仓库根目录执行。

## 致谢与许可证

本项目依赖 LeRobot，并基于 Evo-1 及相关记忆方法开展适配研究；不隶属于 Hugging Face、Evo-1 作者或其关联机构。迁入的 Evo-1 专属源码保留原始许可证和版权头，仓库不包含模型权重或数据集。

项目采用 [Apache-2.0](LICENSE)。精确上游版本、来源与适配说明见 [UPSTREAM.md](UPSTREAM.md)，相关方法引用见各机制指南。
