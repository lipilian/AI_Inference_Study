# VLA 推理加速学习计划

## 1. 学习目标

用 8 周时间掌握面向 Vision-Language-Action（VLA）的推理优化方法，最终能够：

- 分解 VLA 的端到端延迟，定位 CPU、GPU、数据传输和控制链路瓶颈。
- 熟练使用 PyTorch Profiler、NVTX、Nsight Systems 和 Nsight Compute。
- 应用混合精度、量化、`torch.compile`、CUDA Graph、缓存和异步流水线。
- 理解离散动作、自回归动作、连续动作、Diffusion/Flow Matching 动作头的不同瓶颈。
- 将稳定子图部署到 TensorRT，并在必要时用 Triton/CUDA 优化真正的热点算子。
- 使用闭环成功率、action age 和 p95 延迟评价优化，而不是只看吞吐量。

## 2. 时间与环境假设

- 周期：8 周。
- 投入：每周 8–12 小时。
- 基础：已掌握 CUDA kernel、stream、memory hierarchy 和基础性能分析。
- 默认实验平台：NVIDIA GPU + Linux + Python/PyTorch。
- 默认模型：前期使用 SmolVLA；显存充足时增加 OpenVLA-OFT；研究 Flow Matching 时增加 π₀/openpi。
- 默认评测环境：LIBERO 或 LeRobot 支持的仿真环境，不要求一开始就有真机。

## 3. 全程遵守的测量规范

每个实验都保留相同输入、随机种子、模型版本和硬件环境，并记录：

- 冷启动时间与 warmup 后时间分开。
- 至少 warmup 20 次，正式测量 200 次。
- model latency：使用 CUDA Event 测量。
- end-to-end latency：使用 wall clock 测量。
- 延迟报告 p50、p95、p99，不只报告平均值。
- 峰值显存、GPU 利用率和功耗（条件允许时）。
- 任务成功率或仿真 rollout 指标。
- action age：动作执行时所依赖 observation 的年龄。
- 每次只改变一个主要变量，并保留修改前后的 profile。

建议统一使用下面的结果表：

| 实验 | 精度 | model p50/p95 | E2E p50/p95 | 峰值显存 | action age | 成功率 | 备注 |
|---|---|---:|---:|---:|---:|---:|---|
| Baseline | BF16 |  |  |  |  |  |  |

## 4. 八周计划

### 第 1 周：跑通 VLA，建立可信基线

学习内容：

- 理解 VLA 的主要模块：图像预处理、Vision Encoder、语言/视觉骨干、Action Head、动作后处理。
- 区分模型延迟、端到端延迟和闭环控制延迟。
- 学习正确使用 CUDA Event，理解异步执行与隐式同步。

实践任务：

1. 跑通 SmolVLA 的单次推理和仿真 rollout。
2. 写一个独立 benchmark，支持 warmup、重复测试和 JSON/CSV 输出。
3. 给以下阶段添加 NVTX range：
   - `capture_or_load`
   - `preprocess`
   - `h2d`
   - `vision_encoder`
   - `vlm_backbone`
   - `action_head`
   - `postprocess`
4. 分别测量 model-only 和 end-to-end 延迟。

验收标准：

- 能解释每个阶段占总延迟的比例。
- 重复三次测试时，p50 波动控制在约 5% 以内。
- 产出第一份 Nsight Systems 时间线和 baseline 结果表。

### 第 2 周：PyTorch 推理与数据流水线优化

学习内容：

- `eval()`、`inference_mode()`、autocast 的作用。
- pinned memory、异步 H2D、buffer 复用和 CUDA stream。
- 动态 shape、Python 控制流和 GPU 同步如何影响 batch=1 推理。

实践任务：

1. 依次测试 FP32、FP16、BF16。
2. 固定图像分辨率、token 长度和 action chunk shape。
3. 预分配输入、输出和中间 buffer。
4. 使用 pinned memory 和 `non_blocking=True`。
5. 查找并移除热路径中的 `.item()`、`.cpu()`、频繁日志和无必要同步。
6. 尝试将预处理、H2D 和 GPU 计算进行重叠。

验收标准：

- 找到至少一个 CPU 或数据搬运瓶颈，并用 profile 证明优化有效。
- 正确说明 FP16 与 BF16 在当前 GPU 上的速度和数值差异。
- 所有优化都通过动作输出误差或 rollout 回归测试。

### 第 3 周：`torch.compile`、算子融合与 CUDA Graph

学习内容：

- TorchDynamo、Inductor、graph break 的基本工作方式。
- `reduce-overhead` 与 `max-autotune` 的适用场景。
- CUDA Graph 对静态地址、静态 shape 和无 CPU 交互的要求。

实践任务：

1. 分别编译 Vision Encoder、VLM Backbone 和 Action Head。
2. 比较 eager、`reduce-overhead`、`max-autotune`。
3. 查看 graph break 日志，记录无法编译的算子和控制流。
4. 对最稳定的静态子图尝试 CUDA Graph capture/replay。
5. 检查优化前后 GPU 时间线中的 kernel launch gap。

验收标准：

- 至少有一个子模块获得可重复的加速，或明确证明它为何没有收益。
- 能从时间线区分 launch-bound、compute-bound 和 memory-bound 的初步特征。
- 输出一份 graph break 与动态 shape 问题清单。

### 第 4 周：量化与数值可靠性

学习内容：

- weight-only 与 weight-activation 量化。
- FP8、INT8、INT4 的性能、显存和精度权衡。
- VLA 中 Action Head、LayerNorm、Softmax 和动作反归一化的敏感性。

实践任务：

1. 建立 BF16 参考输出。
2. 优先量化 VLM/Vision 中的大 Linear 层。
3. 测试 FP8/INT8；显存受限时测试 weight-only INT4。
4. 第一轮保留 LayerNorm、Softmax、Action Head 输出和后处理为 BF16/FP32。
5. 比较 action MSE、最大误差、延迟、显存和 rollout 成功率。

验收标准：

- 得到至少两种混合精度配置的完整对比。
- 不以 action MSE 代替闭环成功率。
- 能指出当前模型中最不适合激进量化的模块。

### 第 5 周：VLA 特有的动作生成加速

学习内容：

- 离散自回归 action token 的串行瓶颈。
- FAST 类动作压缩的基本思想。
- OpenVLA-OFT 的并行连续动作与 action chunking。
- π₀ 类 Flow Matching Action Head 的迭代推理成本。

实践任务：

1. 测试 action chunk 长度 1、4、8、16、32。
2. 记录 chunk 长度对延迟、控制覆盖时间、action age 和成功率的影响。
3. 对离散动作模型分析每个 action token 的增量开销。
4. 对 Flow/Diffusion Action Head 分析采样步数与质量的关系。
5. 尝试缓存固定语言前缀或不随采样步变化的条件特征。

验收标准：

- 画出 chunk size 或采样步数与延迟、成功率之间的曲线。
- 能根据控制频率计算可接受的最大推理 deadline。
- 找到一个算法级加速点，并与纯系统优化进行收益比较。

### 第 6 周：异步推理与闭环实时系统

学习内容：

- Policy Server 与 Robot Client 解耦。
- 推理、动作执行和 observation 采集的并行流水线。
- queue depth、动作过时、网络抖动与 fallback 策略。

实践任务：

1. 使用 LeRobot async inference 或实现最小异步原型。
2. 让机器人/仿真环境执行当前 chunk 时并行计算下一 chunk。
3. 为 observation 和 action 添加时间戳。
4. 测试不同 `actions_per_chunk` 和队列阈值。
5. 模拟推理延迟抖动和丢帧，观察控制表现。

验收标准：

- 能实时显示 queue depth、action age 和 deadline miss rate。
- 异步版本相对同步版本减少停顿，且没有明显降低成功率。
- 定义推理超时、队列耗尽和动作过时的处理策略。

### 第 7 周：TensorRT 与模块化部署

学习内容：

- ONNX/Torch-TensorRT/TensorRT 的基本部署路径。
- optimization profile、动态 shape、engine 构建与序列化。
- TensorRT plugin 和不支持算子的处理方式。

实践任务：

1. 优先导出稳定子图，而不是一次导出整个 VLA。
2. 首先转换 Vision Encoder 或 Action Head。
3. 使用 `trtexec` 测量 engine-only 性能和逐层耗时。
4. 将 TensorRT 子模块放回完整推理链路。
5. 比较 PyTorch eager、compiled PyTorch 和 TensorRT。

验收标准：

- 至少完成一个子模块的 TensorRT 部署。
- 验证 TensorRT 输出与参考实现的一致性。
- 明确 engine-only 加速是否转化为端到端加速。

### 第 8 周：Triton/CUDA 热点优化与最终项目

学习内容：

- 使用 Nsight Compute 分析 occupancy、Tensor Core、访存和 roofline。
- 判断一个算子是否值得手写 kernel。
- 常见融合：Norm + Residual、Quant/Dequant、动作更新与后处理。

实践任务：

1. 从 profile 中选择占比较高且现有实现低效的一个热点。
2. 使用 Triton 或 CUDA 编写优化实现。
3. 做正确性测试、microbenchmark 和端到端测试。
4. 汇总 8 周内所有优化，完成最终报告。

验收标准：

- 新 kernel 在目标 shape 上具有稳定收益。
- 能用 Nsight Compute 解释收益来自哪里。
- 如果端到端收益很小，能用 Amdahl 定律解释原因。

## 5. 最终项目：VLA Inference Lab

最终仓库建议包含：

```text
vla-inference-lab/
├── README.md
├── requirements.txt
├── benchmarks/
│   ├── benchmark_model.py
│   └── benchmark_e2e.py
├── profiling/
│   ├── nvtx_ranges.py
│   └── commands.md
├── experiments/
│   ├── precision.yaml
│   ├── compile.yaml
│   ├── chunk_size.yaml
│   └── async.yaml
├── runtime/
│   ├── sync_policy.py
│   └── async_policy.py
├── kernels/
├── results/
└── report.md
```

最终报告必须回答：

1. 原始系统最大的三个瓶颈是什么？
2. 哪个优化提供了最大的端到端收益？
3. 模型延迟降低是否真的减少了 action age？
4. 加速是否影响任务成功率和控制稳定性？
5. 当前系统是 launch-bound、compute-bound、memory-bound，还是被 CPU/网络限制？
6. 如果再投入两周，最值得继续优化什么？

## 6. 推荐阅读与代码

- OpenVLA：https://github.com/openvla/openvla
- OpenVLA-OFT：https://openvla-oft.github.io/
- FAST：https://arxiv.org/abs/2501.09747
- π₀：https://www.physicalintelligence.company/download/pi0.pdf
- LeRobot 异步推理：https://huggingface.co/docs/lerobot/async
- PyTorch `torch.compile`：https://docs.pytorch.org/docs/stable/generated/torch.compile.html
- Nsight Systems：https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- TensorRT Benchmarking：https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html

## 7. 每周复盘模板

```markdown
## Week N Review

### 本周完成
-

### 基线与最佳结果
- Baseline p50/p95：
- Best p50/p95：
- 显存变化：
- 成功率变化：
- action age 变化：

### Profile 证据
-

### 遇到的问题
-

### 当前结论
-

### 下周要验证的假设
-
```

## 8. 学习顺序原则

始终按下面的优先级推进：

1. 建立可信测量与闭环指标。
2. 优化动作表示、action chunk 和采样步数。
3. 消除 CPU 同步、数据搬运与 kernel launch 空洞。
4. 使用编译、缓存、混合精度和量化。
5. 构建异步控制流水线。
6. 部署 TensorRT。
7. 最后才为已确认的热点编写 Triton/CUDA kernel。

