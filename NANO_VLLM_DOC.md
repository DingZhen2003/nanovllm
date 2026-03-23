# nano-vLLM 说明文档

本文基于当前仓库源码，对 nano-vLLM 的整体架构、模块职责与文件清单做系统说明。

## 项目概览
nano-vLLM 是一个精简版的 vLLM 推理实现，目标是以较少代码复现核心的高吞吐推理能力。核心能力包含：
- 预填充与解码阶段的分离调度
- KV Cache 分块管理与前缀复用
- 张量并行 (Tensor Parallel)
- FlashAttention + CUDA Graph 加速
- 简洁的 Python 实现

## 目录结构与职责

- `README.md`
  - 项目介绍、安装方式、模型下载、快速上手与基准测试信息。

- `LICENSE`
  - MIT 许可证。

- `pyproject.toml`
  - Python 包元数据、依赖与构建配置。

- `assets/logo.png`
  - 项目标识图片。

- `example.py`
  - 最小可运行示例：加载模型、构造 chat prompt、调用 `LLM.generate` 并打印结果。

- `bench.py`
  - 基准测试脚本：构造随机输入/输出长度并测量吞吐。

- `nano_vllm.egg-info/`
  - 构建产物，包含包元信息与依赖记录（通常由打包工具生成）。

- `nanovllm/`
  - 核心源码目录。

### `nanovllm` 源码细分

- `nanovllm/__init__.py`
  - 对外导出 `LLM` 与 `SamplingParams`，形成简洁的公共 API。

- `nanovllm/llm.py`
  - 顶层 API 类 `LLM`，继承 `LLMEngine`，保持接口轻量。

- `nanovllm/config.py`
  - `Config` 数据类：解析模型路径、批量大小、最大长度、KV Cache 配置、并行规模等。
  - 读取 HuggingFace 配置并进行约束检查。

- `nanovllm/sampling_params.py`
  - `SamplingParams` 数据类：温度、最大生成长度、是否忽略 EOS。

#### 引擎层 (`nanovllm/engine/`)

- `engine/llm_engine.py`
  - 核心执行引擎：
    - 读取 `Config`
    - 启动多进程 (tensor parallel)
    - 构建 `Scheduler` 和 `ModelRunner`
    - 提供 `generate()` 入口，驱动调度与解码循环

- `engine/scheduler.py`
  - 调度器：
    - 维护 waiting/running 队列
    - 预填充优先 (prefill)
    - 解码阶段逐步分配 KV blocks
    - preemption/抢占策略

- `engine/sequence.py`
  - `Sequence` 对象保存单个请求的状态：
    - token 序列、长度、缓存信息
    - 状态枚举 (WAITING/RUNNING/FINISHED)
    - block 切分与追加

- `engine/block_manager.py`
  - KV Cache 分块管理与前缀缓存：
    - 以固定 block size 维护 KV blocks
    - 基于 xxhash 的前缀缓存复用
    - 分配/回收 block，并支持 append

- `engine/model_runner.py`
  - 真正的模型执行器：
    - 初始化分布式环境 (NCCL)
    - 加载模型权重与配置
    - 预热、分配 KV Cache
    - Prefill/Decode 阶段输入组织与调用
    - CUDA Graph 捕获
    - 进程间共享内存 IPC

#### 模型层 (`nanovllm/models/`)

- `models/qwen3.py`
  - Qwen3 模型结构实现：
    - Attention / MLP / Decoder Layer
    - 并行 Embedding 与 LM Head
    - 前向输出 logits

#### 组件层 (`nanovllm/layers/`)

- `layers/attention.py`
  - FlashAttention + KV Cache 存储逻辑
  - Triton kernel 写入 cache

- `layers/linear.py`
  - 各类线性层封装：
    - `ColumnParallelLinear` / `RowParallelLinear`
    - QKV 合并并行线性

- `layers/activation.py`
  - SiLU + 门控乘 (SiluAndMul)

- `layers/layernorm.py`
  - RMSNorm 实现 (支持 residual 融合)

- `layers/rotary_embedding.py`
  - RoPE 旋转位置编码

- `layers/embed_head.py`
  - 并行 embedding 与 LM Head

- `layers/sampler.py`
  - 基于温度的采样器 (Gumbel-max 采样)

#### 工具层 (`nanovllm/utils/`)

- `utils/context.py`
  - 全局上下文，存储 prefill/decode 阶段所需参数

- `utils/loader.py`
  - 权重加载器：支持 safetensors 与参数分片加载

## 运行流程（简化版）

1. `LLM()` 初始化
   - 读取 `Config`，设置 tokenizer
   - 创建 `ModelRunner` 与 `Scheduler`

2. `generate()`
   - 输入 prompt 加入调度器
   - 循环执行 `Scheduler.schedule()`
   - Prefill 阶段：一次性处理上下文
   - Decode 阶段：逐 token 生成

3. `ModelRunner.run()`
   - 准备输入张量、slot mapping、block tables
   - 调用模型 forward + `Sampler`

4. `Scheduler.postprocess()`
   - 更新序列状态与 KV cache block
   - 若完成则释放 blocks

## 你可以从哪里入手读代码

1. `example.py`：了解 API 使用方式。
2. `nanovllm/engine/llm_engine.py`：理解整体推理主循环。
3. `nanovllm/engine/scheduler.py`：理解调度和 KV block 复用逻辑。
4. `nanovllm/engine/model_runner.py`：理解模型执行与性能优化。
5. `nanovllm/models/qwen3.py`：理解模型结构与并行线性层。

---

如需更深入的扩展（如支持更多模型或采样策略），通常从 `models/` 与 `layers/` 入手。
