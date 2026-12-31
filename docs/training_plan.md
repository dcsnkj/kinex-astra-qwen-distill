# 训练方案（training_plan）

> 目标：把 GPT-6 Astra 在 **LIBERO** 上的「看图像 → 决策 → 发工具调用」能力，Full Fine-tune 进 **Qwen3.5-4B**。
> 纪律：**先 smoke test 再正式训练**；**训练 loss 不等于成功**，最终以闭环成功率判定（见 evaluation_plan）。
> 本文件是可执行方案，不是结果声明。

---

## 0. 一页纸总结

| 项 | 决定 |
|---|---|
| Base | `Qwen3.5-4B`（SFS，8.8 GB，已存在，**禁止重复下载**） |
| 微调方式 | **Full Fine-tuning**（非 LoRA） |
| 数据 | astra-kinex LIBERO 成功 eps（40 条成功轨迹 → **1052 条决策样本**） |
| Epochs | 3（对齐参考工作；同时保存每 epoch） |
| LR | 1e-5，cosine，warmup_ratio 0.03 |
| Precision | bf16 |
| 有效 batch | 16（NPU 8 卡 × micro 1 × accum 2） |
| max_length | **16384**（因为 53% 样本 > 8192） |
| 并行 | NPU 8 卡 DDP/HCCL（沿用已验证方案） |
| 训练平台 | ModelArts pb-1（8× Ascend 910B3） |
| 产出 | `checkpoints/epoch_{1,2,3}` + `best_model`（按 validation 选） |

---

## 1. Base Model 核查（训练前必须做）

**禁止**把 Qwen3-VL-4B 的旧 checkpoint 当本项目 Base（任务书 8.1）。必须从官方 Qwen3.5-4B 初始化。

核查清单（逐项落盘到 `checkpoints/base_manifest.json`）：

```json
{
  "model_id": "Qwen/Qwen3.5-4B",
  "local_path": "<SFS>/Astra-CogDistill-VLA/models/Qwen3.5-4B",
  "upstream_rev": "851bf6e",
  "arch": "Qwen3_5ForConditionalGeneration",
  "model_type": "qwen3_5",
  "params": "4.66B",
  "precision_on_disk": "bf16",
  "num_hidden_layers": 32,
  "hidden_size": 2560,
  "vocab_size": 248320,
  "max_position_embeddings": 262144,
  "has_vision_encoder": true,
  "has_vision_processor": true,
  "has_multimodal_projector": true
}
```

**已知风险**：云上 `transformers 4.57.6` **不认识 `qwen3_5`**——**本轮已实测确认**：

```text
AutoConfig FAIL: ValueError: The checkpoint you are trying to load has model type `qwen3_5`
                 but Transformers does not recognize this architecture.
AutoProcessor OK: Qwen3VLProcessor
    image_processor: Qwen2VLImageProcessorFast
    tokenizer:      Qwen2TokenizerFast
```

**判定**：
- 模型文件本身**完整**（738 keys，其中 **297 个视觉塔 key** 含 `visual.merger` 投影层；9.32 GB；`config.json` 含 `vision_config` depth=24）。
- **Processor 可用**（回落到 Qwen3VLProcessor + Qwen2VLImageProcessorFast）——多模态输入路径通。
- **AutoConfig 不可用** → 训练代码当前**无法加载该模型**。

→ 训练前必须先做：
1. 升级 `transformers` 到支持 `qwen3_5` 的版本（**必须先在 pb-3 之外的独立 venv 验证**，因为 pb-3 上有他人训练使用的共享 venv）。
2. 若升级后 `Qwen3_5ForConditionalGeneration` 仍不可用 → 视为**硬阻塞**上报，不得用自制替代偷偷开工。
3. 若必须自行注册模型类，需完整复刻 32 层（linear_attention×3 + full_attention 每 4 层）结构，**风险高，需先评估**。

---

## 2. 数据构建（严格按决策边界）

### 2.1 样本定义

```text
一个 assistant message = 一个样本
输入:  system_prompt + instruction + 历史(toolResult 含图像)
目标:  assistant 文本 + 该 message 发出的全部 tool call (name + arguments)
mask:  system / user / toolResult / image 全 -100
```

### 2.2 必须实现的检查（validate_dataset）

| 检查 | 通过标准 |
|---|---|
| Assistant mask 正确 | 非目标 token 全为 -100，**且** 目标 token 数 > 0 |
| Tool call 被监督 | tool name 与 arguments 的 token 都在 mask 内 |
| 图像真加载 | 每个样本的图像 tensor 非空，数量与 session 中可见帧一致 |
| 图像不泄漏未来 | 只允许 ≤ 当前决策时刻的帧 |
| instruction 用下发版本 | `measured`（非 `native`），见 data_audit §4 |
| 失败轨迹不入正向 | `success=false` 的 ep 不进 train |
| 内部恢复保留 | 成功 ep 内的 error→recover 片段保留 |

### 2.3 训练集 / 验证集 / 内部测试

按 **task 分组**（不按步随机切）：

| split | 任务数 | 说明 |
|---|---:|---|
| train | 28 | astra-kinex 成功 eps |
| validation | 6 | 选 checkpoint |
| internal_test | 6 | 未见任务，只做内部参考 |

产出 `split_manifest.csv` + `source_manifest.json`，逐 episode 记录 task/seed/split/source_id。

### 2.4 上下文裁剪策略（关键，不要左截断）

统计：P50 8.6K / P95 17.1K / max 21.5K tokens。**53% 超 8192**。

采用**预算化历史裁剪**：

```text
优先保留（顺序固定）：
  1. system prompt
  2. 当前 instruction
  3. 最近 1 轮的 toolResult（最新观测）
  4. 最近 K 轮 toolResult + 其对应图像（K 由剩余预算决定）
丢弃：最久远的历史 toolResult 文本与图像
```

**绝不**丢弃：最新观测图像、当前 instruction、目标 tool call。

### 2.5 产物

```text
processed_data/
├── train.jsonl
├── validation.jsonl
├── internal_test.jsonl
├── split_manifest.csv
├── image_index.json
├── source_manifest.json
├── data_statistics.json
└── data_quality_report.md
```

---

## 3. 超参配置

```yaml
model:
  name: Qwen3.5-4B
  finetuning: full          # 非 LoRA

training:
  epochs: 3
  optimizer: AdamW
  learning_rate: 1.0e-5
  scheduler: cosine
  warmup_ratio: 0.03
  weight_decay: 0.01
  precision: bf16
  gradient_checkpointing: true
  effective_batch_size: 16
  per_device_micro_batch: 1
  gradient_accumulation: 2
  world_size: 8

sequence:
  max_length: 16384
  dynamic_batching: true

loss:
  type: assistant_token_cross_entropy
  supervise_assistant: true
  supervise_tool_call: true
  mask_system: true
  mask_user: true
  mask_tool_result: true

checkpoint:
  save_each_epoch: true
  save_best_validation: true
  save_optimizer_state: true
```

**说明**：参考工作用 3 epochs，故主实验 3 epochs。原论文未公开完整超参，**不得把这些值声称为作者真实参数**。

---

## 4. 分布式方案

| 项 | 选择 | 理由 |
|---|---|---|
| 通信后端 | **HCCL**（NPU） | 已在 V2 训练验证 |
| 并行 | DDP（8 卡） | 4B 模型 full FT 在 910B3 上 DDP 可行 |
| 梯度累积 | 2 | 凑有效 batch 16 |
| ZeRO | 不启用（除非 OOM） | 优先简单方案；OOM 再上 ZeRO-2 |

**已踩过的坑（务必遵守）**：
- 跨实例 HCCL 需要静态 `RANK_TABLE_FILE`，host TCP rendezvous 被禁。**单实例 8 卡不需要**。
- 8 卡专用：`NNODES=1, NPROC_PER_NODE=8`。**禁止 16 卡入口**（已加 exit 78 保护）。
- 启动用 `setsid nohup ... < /dev/null > log 2>&1 &`。

---

## 5. Smoke Test（必须先过）

| # | 测试 | 通过标准 |
|---:|---|---|
| 1 | 加载 Qwen3.5-4B | 权重全部加载，无 missing/unexpected（除已知 tie 项） |
| 2 | 加载 1 条真实多模态样本 | 图像 tensor 非空，token 数在预算内 |
| 3 | 前向 | loss 有限（非 nan/inf） |
| 4 | 反向 | 梯度非零，覆盖 vision projector + LLM |
| 5 | **Loss Mask 验证** | 打印目标 token 数；确认 system/user/toolResult 全 -100 |
| 6 | Checkpoint 保存 | 文件完整（含 optimizer state / rng） |
| 7 | Checkpoint 恢复 | 重新加载后 loss 连续 |
| 8 | 8 卡通信 | 全部 rank 正常 join，无 hang |

**任一项失败 → 不上正式训练。**

---

## 6. 正式训练与监控

### 6.1 必须记录（每 step / 每 epoch）

| 指标 | 用途 |
|---|---|
| train loss | 基本收敛 |
| **validation loss** | 选模型（不是 train loss） |
| **tool call accuracy** | 工具名是否正确 |
| **参数合法率** | arguments 能否被 schema 解析 |
| 多模态输入利用率 | 确认模型真在用图像 |
| 输出格式合规率 | 能否解析成 tool call |
| grad_norm | 稳定性 |
| 学习率 | 调度正确 |

### 6.2 过拟合防护

数据仅 ~1K 决策，过拟合风险高：

1. **每 epoch 都存**，不只留最后一个。
2. 按 **validation loss + tool call accuracy** 选 `best_model`。
3. 若 validation 明显恶化 → **不强行用第 3 epoch**，如实报告并取 best。
4. 观察 train/val 间隙；间隙过大时优先报告而不是加大 epoch。

### 6.3 产物结构

```text
checkpoints/
├── base_manifest.json
├── epoch_1/
├── epoch_2/
├── epoch_3/
└── best_model/
logs/training/ , logs/validation/
```

---

## 7. 时间与算力预估

| 项 | 估计 |
|---|---|
| 样本数 | ~1000（train ~700） |
| 有效 batch | 16 |
| 每 epoch 优化步 | ~45 |
| 3 epoch 总步 | ~135 |
| 单步耗时（16K 上下文 + 8 图，8×910B3 估） | 30–90 s |
| 单 epoch | 25–70 min |
| 全训练 | **1.5–4 h** |

→ 数据量小，**算力不是瓶颈，数据质量与评测才是**。这也意味着**不要为了「多训练」而调大 epoch**，那只会过拟合。

---

## 8. 资源占用现状（本轮实测，2026-11-19）

**训练平台当前不可用**，必须等资源释放：

| 节点 | NPU 占用 | 说明 |
|---|---|---|
| `ma-notebook-pb-1` | **8/8 被占** | 他人任务 `zhr/h3-multisource-continue-20261118`（`torch.distributed.run`，16 个 train 进程） |
| `ma-notebook-pb-3` | **8/8 被占** | 他人队列 `zhr/code2av` gate_queue + `fastwam_ttt` phasegate 队列；每卡约 11 GB / 65 GB |

**纪律：不得抢占其他项目 GPU/NPU**（任务书 §16.1）。

→ 实际含义：**在资源释放前，只能做数据构建、代码编写、以及不需要 8 卡的验证**。等 pb-1/pb-3 任一空闲后再跑 smoke test 与正式训练。

---

## 9. 阻塞项与上报规则

以下情况**先报告，不擅自推进**：

1. Qwen3.5-4B 的 processor 在云上不可用。
2. 升级 transformers 会破坏 pb-3 上正在运行的 V2 训练。
3. Smoke test 任一项失败且 30 分钟内无法定位。
4. 需要新增付费 API 调用（例如补采新 seed 轨迹）。
5. 需要覆盖任何既有 checkpoint / 结果。

其余可逆操作（读文件、写新目录、构建数据、跑 smoke）**直接推进**。
