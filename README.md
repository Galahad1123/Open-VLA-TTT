<div align="center">
  <img src="media/logo.png" width="150" alt="Open-VLA-TTT logo">
  <h1>Open-VLA-TTT</h1>
  <p><strong>面向视觉语言动作模型的测试时记忆机制研究</strong></p>
  <p>中文 · <a href="README.en.md">English</a></p>
  <p><a href="#方法概览">方法概览</a> · <a href="#记忆变体">记忆变体</a> · <a href="#文档导航">文档导航</a> · <a href="docs/portable-training.md">快速开始</a></p>
</div>

## 简介

机器人在连续决策中如何利用历史观测？Open-VLA-TTT 以 Evo-1 与 Evo1-GR00T-style VLA 为基座，探索可微快权重记忆的接入位置、读写协议与更新方式，将历史信息引入视觉语言表征和动作生成过程。

项目通过独立的 LeRobot policy plugin 组织基座与记忆变体，并提供序列采样、TBPTT、episode 状态管理及训练评测入口。各变体的具体语义与适用边界见对应指南；方法图展示设计，不代表任务效果结论。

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
