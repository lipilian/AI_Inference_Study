# Plan 0：先弄懂 VLA 是什么

## 1. 这份计划的目的

这是 `plan.md` 中“VLA 推理加速学习计划”的预备阶段。先用 **1 周、8–12 小时**建立 VLA 的基本认知，再开始做 profiling 和推理优化。

完成后，你应该能够：

- 用自己的话解释 VLA、VLM、LLM Planner 和传统机器人策略的区别。
- 看懂一条机器人数据中的视觉、语言、本体状态和动作。
- 说清一个 VLA 从 observation 到 robot action 的完整推理链路。
- 区分自回归 action token、Diffusion Policy 和 Flow Matching 三类动作生成方式。
- 看懂 RT-1/RT-2、OpenVLA、Octo 和 π₀ 各自解决的核心问题。
- 知道后续为什么要测 action chunk、控制频率、action age 和闭环成功率。

本阶段不要求训练大模型、不要求真机，也暂时不做 TensorRT、Triton 或 CUDA 优化。

## 当前学习进度

> 最后更新：2026-08-21  
> 当前状态：🟡 下一步在 LeRobot 中查看一个数据集样本，并对应 Observation、Action、Trajectory、Policy、BC 与 Rollout

### 当前路线

- [x] 阅读 Embodied-AI-Guide 的 Robot Learning 概览。
- [x] 阅读 CS285《Supervised Learning of Behaviors》。
  - [x] Part 1：从监督学习到模仿学习；State、Action、Policy、demonstration trajectory。
  - [x] Part 2：Behavior Cloning；离散/连续动作与动作分布。
  - [x] Part 3：distribution shift 与 compounding error。
  - [x] Part 4：复合误差的量化；理解误差为何随任务 horizon 增长。
  - [x] Part 5：DAgger 如何通过聚合数据缓解分布偏移。
- [ ] 参考阅读：南京大学 LAMDA《模仿学习简洁教程》的 2.2、3.1、3.2（只在需要补充推导或术语时阅读）。
- [x] [RSS 2024 — Supervised Policy Learning for Real Robots](https://supervised-robot-learning.github.io/) 的 Introduction。
- [x] 观看 RSS 2024 的 Hands-on Supervised Policy Learning Part I：理解数据集的 open-loop replay、BC-MLP、Nearest Neighbor / VINN，以及噪声和多模态造成的失败。
- [ ] 在 LeRobot 中查看一个数据集样本，并对应 Observation、Action、Trajectory、Policy、BC 和 Rollout；用一个任务把 `observation → policy → action → rollout` 串起来。此步不要求安装 RoboTwin 或训练模型。
- [ ] 观看 RSS 2024 的 Hands-on Supervised Policy Learning Part II：比较 BeT / VQ-BeT 的 token 化动作生成与 Diffusion Policy 的去噪动作生成。
- [ ] 观看 RSS 2024 的 Practitioners 部分：记录真实部署中与数据采集、失败恢复和评测有关的经验。
- [ ] 继续本计划 Day 3：从 RT-1 到 RT-2。

### 本阶段读完后的自测

- [ ] 能解释 `π(a | s)` 表示什么。
- [ ] 能写出一条 `trajectory = (s1, a1, s2, a2, ..., sT, aT)`。
- [ ] 能解释 Behavior Cloning 的输入、标签和损失函数。
- [ ] 能说明 Trajectory 与 Rollout 的区别。
- [ ] 能举例说明 Behavior Cloning 的复合误差。

### 学习记录

| 日期 | 内容 | 状态 | 一句话收获 / 问题 |
|---|---|---|---|
| 2026-08-13 | Embodied-AI-Guide：Robot Learning 概览 | ✅ 完成 | 已建立 Robot Learning 的总体认识 |
| 2026-08-13 | CS285 Part 1：从监督学习到模仿学习 | ✅ 完成 | 已理解 State、Observation、Policy、demonstration trajectory 与 Markov property |
| 2026-08-17 | CS285 Part 2：Behavior Cloning | ✅ 完成 | 已理解示范数据、动作分布，以及连续/离散动作的训练目标 |
| 2026-08-17 | CS285 Part 3：Does Behavior Cloning Work? | ✅ 完成 | 已理解 distribution shift 与 compounding error |
| 2026-08-17 | CS285 Part 4：Quantifying Compounding Error | ✅ 完成 | 已理解最坏情况下误差会随任务 horizon 呈 O(H²ε) 累积 |
| 2026-08-17 | CS285 Part 5：DAgger | ✅ 完成 | 已理解聚合模型访问状态与专家纠正标签，以缓解分布偏移 |
| 2026-08-19 | RSS 2024：Supervised Policy Learning for Real Robots — Introduction | ✅ 完成 | BC 已能驱动复杂真实机器人操作，但仍受分布偏移、多模态动作与鲁棒性限制；须以严格的闭环评测验证改进。 |
| 2026-08-21 | RSS 2024：Hands-on Supervised Policy Learning Part I | ✅ 完成 | 已学习 open-loop replay、BC-MLP、Nearest Neighbor / VINN，以及噪声与多模态动作的局限。 |
| 2026-08-21 | 工具路线选择 | ✅ 完成 | 当前以 LeRobot 作为数据、策略与推理学习主线；后期使用 RoboTwin 做双臂、闭环与鲁棒性评测。 |
| 2026-08-13 | LAMDA《模仿学习简洁教程》 | ⏸️ 参考资料 | 用于补充 2.2、3.1、3.2 的理论与推导 |

## 2. 先建立一个最小心智模型

VLA 是 **Vision-Language-Action**。它学习一个机器人策略：根据当前或最近一段时间的观察、自然语言任务以及可选的机器人本体状态，预测下一步动作或一段动作。

可以先把它写成：

```text
动作或动作块 = Policy(视觉观察, 语言指令, 可选的本体状态)

a[t : t+H] ~ πθ(image/history, instruction, proprioception)
```

典型链路：

```text
相机图像 ─┐
语言指令 ─┼─> 输入编码 ─> 多模态骨干 ─> Action Head ─> 动作反归一化 ─> 低层控制器 ─> 机器人
本体状态 ─┘                                      │
        <────────────── 新 observation、闭环反馈 ──┘
```

需要从一开始就记住：

- VLA 输出的通常是末端执行器位姿增量、关节命令、夹爪命令或动作序列，并不一定直接输出电机电流。
- 同一个数字在不同数据集里可能代表不同单位、坐标系和控制方式，不能脱离 action schema 理解。
- VLA 比“VLM 先生成文字计划、另一个策略负责执行”更端到端，但不代表它天然擅长长程规划。
- “通用策略”不等于可以无配置地控制任意机器人；跨本体时仍要处理观察空间、动作空间和数据分布差异。

## 3. 必须掌握的词汇

学习时为每个词写一句自己的解释，并给一个例子：

| 词汇 | 先掌握到什么程度 |
|---|---|
| Embodiment / 本体 | 不同机器人有不同传感器、自由度和动作空间 |
| Observation | 图像、历史帧、深度、本体状态等策略输入 |
| Proprioception | 关节角、末端位姿、夹爪状态等机器人自身状态 |
| Action space | 关节/末端控制，绝对/增量控制，以及各维的单位和坐标系 |
| Trajectory / Episode | 从任务开始到结束的一段 observation-action 序列 |
| Policy | 从 observation 和任务条件到 action 的映射 |
| Behavior Cloning | 用示范数据监督学习专家动作 |
| Rollout / Closed loop | 模型动作影响环境，环境再产生下一次模型输入 |
| Action tokenization | 将连续动作离散化或压缩成模型可预测的 token |
| Action chunking | 一次预测未来连续 `H` 步动作，而非只预测一步 |
| Control frequency | 机器人接收动作的频率；它决定推理 deadline |
| Generalization | 对新物体、背景、指令、任务或机器人本体的适应能力 |

## 4. 七天学习安排

### Day 1：VLA 在具身智能中的位置（1–1.5 小时）

阅读：

1. [Embodied-AI-Guide 首页](https://github.com/TianxingChen/Embodied-AI-Guide)的“从这里开始”和“算法篇”简介。
2. [算法篇](https://github.com/TianxingChen/Embodied-AI-Guide/blob/main/topics/algorithm.md)中的 Robot Learning、LLM for Robotics、VLA 三节。

任务：

- 画出“感知 → 任务理解 → 策略 → 动作 → 环境反馈”的闭环。
- 用不超过 100 字回答“VLA 是什么”。
- 分别用一句话说明传统控制器、模仿学习策略、VLM Planner 和 VLA 的职责。

验收：不看资料也能解释为什么“会识图和回答问题的 VLM”还不是机器人控制策略。

### Day 2：看懂机器人数据与动作（1–1.5 小时）

先把一个训练样本抽象成：

```text
observation:
  images: [外部相机, 可选腕部相机, ...]
  proprioception: [机器人自身状态]
task:
  language_instruction: "把红色积木放进碗里"
target:
  actions: [未来 H 步动作，每步 D_a 维]
```

对任何 VLA 数据或配置，固定追问：

1. action 是关节空间还是末端执行器空间？
2. 是绝对量还是相对增量？
3. 平移、旋转、夹爪各用什么表示、单位和坐标系？
4. 数据和控制频率是多少？
5. 一次预测一步还是一个 action chunk？
6. 动作如何归一化，推理后如何反归一化？
7. 失败、空闲和人工接管片段如何处理？

任务：任选 Guide 中的一个公开模型或数据集，只看 README/schema，不下载大规模数据；写出它的 observation、instruction、action 和 episode 结构。遇到文档没说明的字段，标为“未知”，不要猜。

验收：能够解释为什么只比较两个模型的 action tensor shape 是不够的。

### Day 3：从 RT-1 到 RT-2（1.5–2 小时）

阅读顺序：

1. [RT-1 论文摘要与项目视频](https://arxiv.org/abs/2212.06817)：关注大规模、多任务机器人数据如何训练一个策略。
2. [RT-2 项目页](https://robotics-transformer2.github.io/)：重点看 Approach Overview，不必第一遍通读论文。

回答：

- RT-1 的输入和输出是什么？
- RT-2 为什么把机器人动作表示成 token？
- 将 VLM 预训练能力迁移到机器人动作，可能带来什么泛化能力？
- 为什么语义理解更强不一定代表低层控制更稳定？

验收：用一张图说明“图像 + 指令 → action tokens → 连续机器人动作”。

### Day 4：认识三种动作生成路线（2 小时）

只抓住各路线的直觉和推理特征：

| 路线 | 代表工作 | 基本直觉 | 首先关注的推理问题 |
|---|---|---|---|
| 离散自回归 | RT-2、OpenVLA、π₀-FAST | 将动作离散化/压缩成 token，按序生成 | token 数量、串行解码、量化误差 |
| Diffusion | Octo | 从噪声开始，多步去噪得到连续动作分布 | 去噪步数、action chunk、条件特征复用 |
| Flow Matching | π₀ | 迭代求解连续动作生成过程 | 积分步数、动作头成本、chunk 长度 |

阅读：

- [OpenVLA 项目页](https://openvla.github.io/)：看 The OpenVLA Model，识别视觉编码器、projector、LLM 和 action tokens。
- [Octo 项目页](https://octo-models.github.io/)：看 The Model 和 The Data，理解 diffusion action decoding 与跨本体数据。
- [openpi](https://github.com/Physical-Intelligence/openpi)：只读模型类型和 README 架构说明，认识 π₀、π₀-FAST、π₀.₅。

任务：完成下面的对比表；不确定的信息回到论文或官方代码确认。

| 模型 | 视觉输入 | 语言输入 | 本体状态 | 动作表示 | 动作生成方式 | 是否 action chunk | 数据来源 |
|---|---|---|---|---|---|---|---|
| RT-2 |  |  |  |  |  |  |  |
| OpenVLA |  |  |  |  |  |  |  |
| Octo |  |  |  |  |  |  |  |
| π₀ / π₀-FAST |  |  |  |  |  |  |  |

验收：能解释动作头的选择为什么会直接改变 VLA 推理延迟。

### Day 5：追一次开源推理调用（1–2 小时）

以 [OpenVLA 代码库](https://github.com/openvla/openvla)为主，只做代码阅读；显存和环境合适时再运行 Quick Start。

从 README 的推理示例开始，顺着调用回答：

1. 图像和语言如何被 processor 转成张量/token？
2. 视觉特征在哪里进入语言模型？
3. 模型一次生成多少 action token？
4. token 如何映射回连续动作？
5. `unnorm_key` 或等价配置为什么必须和机器人/数据集匹配？
6. 预测动作如何交给环境或低层控制器执行？

画出真实代码对应的调用链：

```text
load observation
  -> preprocess / tokenize
  -> model forward or generate
  -> action decode
  -> unnormalize
  -> environment.step(action)
```

验收：能够指出后续做性能分析时 `vision_encoder`、`vlm_backbone`、`action_head/action_decode` 的大致代码边界。

### Day 6：理解 VLA 为什么必须做闭环评测（1–1.5 小时）

思考一个 10 Hz 控制任务：每 100 ms 需要一组新动作。如果模型推理需要 180 ms，会发生什么？如果一次输出 8 步动作，又会改善什么、牺牲什么？

任务：

- 区分 model latency、end-to-end latency、control period 和 action age。
- 画出同步执行与“执行当前 chunk 时预测下一 chunk”的时间线。
- 列出至少三种 failure mode，例如目标识别错误、抓取姿态错误、动作过时、误差累积、分布外状态无法恢复。
- 说明为什么离线 action MSE 不能代替闭环 rollout 成功率。

验收：能解释 action chunking 的收益与 stale action 风险为何同时存在。

### Day 7：复盘与进入 `plan.md`（1 小时）

不看资料完成下面的自测：

1. VLA 的 V、L、A 分别在系统中承担什么作用？
2. 一条机器人示范数据至少应包含哪些信息？
3. VLA 与“LLM/VLM + Planner + 低层策略”有什么区别？
4. 离散自回归、Diffusion、Flow Matching 的生成过程有何不同？
5. 什么是 action chunk？为什么它既影响速度也影响控制质量？
6. 为什么跨机器人迁移不能只换一段语言 prompt？
7. 评价一个 VLA 时，为什么要同时看任务成功率、延迟和 action age？
8. 在一条推理链路中，哪些模块最可能成为瓶颈？

然后写一页总结，标题为“我现在理解的 VLA”，必须包含：

- 一段不超过 200 字的定义。
- 一张端到端数据流图。
- 一张四模型对比表。
- 三个仍不理解的问题。
- 三个希望在 `plan.md` 中验证的性能假设。

## 5. Plan 0 完成标准

满足以下条件再进入 `plan.md` 第 1 周：

- [ ] 能在 3 分钟内口头讲清 VLA 的输入、输出、训练和闭环执行。
- [ ] 能检查一个 action schema 的语义、单位、坐标系、频率和归一化方式。
- [ ] 能画出一个真实开源 VLA 的推理调用链。
- [ ] 能完成 RT-2、OpenVLA、Octo、π₀/π₀-FAST 对比表。
- [ ] 能解释三类动作生成方式的基本速度瓶颈。
- [ ] 能区分 model latency、端到端延迟、action age 和任务成功率。
- [ ] 已写完“我现在理解的 VLA”一页总结。

如果只完成概念阅读、没有看数据 schema 和代码调用链，则 Plan 0 还没有完成。

## 6. 阅读原则

1. 第一遍只读摘要、架构图、输入输出、数据和实验结论，不追全部公式。
2. 看每个模型时始终追问：**输入是什么、动作是什么、动作怎样生成、数据从哪里来、如何闭环评测**。
3. 优先看项目页、论文和官方代码；中文 Guide 用于建立地图，不用它代替原始资料。
4. 不按模型名字背时间线，按“数据—表征—动作头—系统形态—评测”比较模型。
5. 暂时不追最新 VLA 列表；先真正理解四个代表模型，再进入推理优化。
