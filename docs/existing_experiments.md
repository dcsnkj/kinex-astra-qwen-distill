# 既有实验盘点（existing_experiments）

> 目的：明确哪些既有资产可以复用、哪些**不得**当作本项目主实验结果。
> 关键结论：**本项目（Kinex→Qwen3.5-4B）此前没有任何训练或评测产物**；下面全部是上一个项目（Astra-CogDistill-VLA / Qwen3-VL-4B）的遗留。

## 1. 上一个项目：Astra-CogDistill-VLA（Qwen3-VL-4B 认知蒸馏）

| 实验 | 路径 | 状态 |
|---|---|---|
| v2 生产 10K | `work_20261117/astra_agent_sft_v2_qwen3vl4b_10k` | 已完成 step 10000 |
| v2 认知 16 卡 | `work_20261117/astra_agent_sft_v2_cog_16gpu` | 已完成 step 10000 |
| v2 认知 8 卡 | `work_20261117/astra_agent_sft_v2_cog_8gpu` | 仅 `checkpoint-8`（smoke 级） |
| 认知 smoke | `work_20261117/astra_agent_sft_v2_cog_smoke` | smoke 通过 |
| 评测产物 | `work_20261117/eval_results/*.json`（cog_10k_n120/n2/n3, v2_10k_n2/n3/n60） | 有结果 |
| Adapter | `work_20261117/eval_adapters/{cog_10k,v2_10k}` | 有 |

OBS 归档：`obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k`、`obs://<BUCKET>/astra_agent_sft_v2_cog_16gpu`（checkpoint-2500/5000/7500/10000）。

**项目边界（务必遵守）：**
- 这些 checkpoint 是 **Qwen3-VL-4B**，**不是** Qwen3.5-4B。按任务书 8.1：**不得**作为本项目主实验 Base，只能作独立对照。
- 旧 `src/train.py`、`src/dataset.py` 不得修改；新项目独立建目录。
- 旧 Part B 评测、旧 manifest、旧 checkpoint **不得覆盖**。

## 2. 数据集侧遗留

| 资产 | 规模 | 与本项目关系 |
|---|---|---|
| `Astra-CogDistill-VLA/data/agent_sft_v2_A` | 1049 集 / 35232 turns | **无关**（Astra Codex 轨迹，非 Kinex LIBERO） |
| `data/agent_sft_v2_A_cog/cognition.jsonl` | 35232 条 | 同上 |
| `data/raw/views/` | 108987 key / 36.65 GiB | 同上 |

→ 这些是「Astra 在 RoboDojo/自建环境」的轨迹，**不能**直接并入 Kinex LIBERO 主实验；按任务书 4.2/4.3，跨环境融合属于独立实验。

## 3. Kinex/LIBERO 侧本轮既有工作（仅调试，无正式结果）

A800 工作区 `kinex_libero` 有 34 个脚本与 12 轮 replay 迭代，产出 `REPLAY_FINDINGS.md`：

- 教师轨迹重放（replay）最好成绩 **12/40**，教师原始 **34/40**。
- 其余全部是环境/编码器调试（dz 偏移、flipud、settle、servo 到达保证等）。

**该 12/40 是本机 replay 保真度指标，不是模型能力指标，绝不能写进最终结果表。**

## 4. 结论与可复用清单

| 可复用 | 不可复用 / 禁用 |
|---|---|
| LIBERO 仿真环境与 venv（A800） | 旧 Qwen3-VL checkpoint 作为主实验 Base |
| Kinex 元数据与 40 eps 会话 | 旧 `train.py` / `dataset.py` 直接改 |
| 862 张观测图像 | replay 12/40 当作模型成绩 |
| SFS 存储与 pb-1/pb-3 算力 | 旧 Part B 结果与 manifest |
| OBS 归档通道 | 覆盖任何既有 checkpoint |
