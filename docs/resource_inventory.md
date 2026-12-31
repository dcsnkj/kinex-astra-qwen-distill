# 资源清单（resource_inventory）

> 生成时间：2026-11-19（本机 Windows 中转站）
> 判定依据：文件大小、路径、来源版本、文件元数据、Manifest、实际抽样读取。**未使用 SHA-256 做资源可复用性判断。**
> 口径：只统计已落盘、可实际读取的资源；未下载的资源明确标 NO，不假设存在。

## 1. 存储位置总览

| 位置 | 容量 / 剩余 | 角色 | 本次是否可写 |
|---|---|---|---|
| 本机 Windows `E:\DSH\workspaces\_kinex` | ~95 MB | 元数据 + 40 eps 会话 + 862 图像 + 分析脚本 | 是 |
| 华为云 `/mnt/sfs-turbo-wangfei`（pb-1/pb-3 共用） | 30T / **11T free** | 训练数据、checkpoint、日志、模型 | 是（个人目录） |
| 华为云 `/home/ma-user/work` | 各实例独立小盘 ~4.9 GiB | 临时；**注意已被其它项目占用** | 谨慎 |
| 火山 A800 `/mnt/afs` | 5.0T / **9.4G free（100%）** | 他人主存储 | **禁止写大文件** |
| 火山 A800 `/path/to/gpu_workspace` | 4.5T / **610G free** | Kinex/LIBERO 复现工作区 | 是 |
| OBS `obs://<BUCKET>/...` | 云端对象存储 | 最终 checkpoint 归档 | 是（obsutil 已配置） |

## 2. 数据集资源

| 资源 | 实际规模 | 复用 | 说明 |
|---|---|---|---|
| Kinex release 元数据（14 文件） | 10.19 MB | **YES** | `episodes.jsonl` 396 条、`results.csv` 396 行、`instruction-audit.json` 132 任务、`asset-manifest.json` 8.03 MB |
| LIBERO 40 eps（`details`/`records`/`sessions`） | 17.03 MB（120 文件） | **YES** | 仅 `astra-kinex`；`sessions` 含 1052 条 assistant 决策 |
| LIBERO 观测图像 | 65.79 MB / **862 PNG** | **YES** | 全部被引用、0 缺失、**0 跨 episode 复用** |
| `astra-device` / `astra-control` 的 sessions | **0** | **NO** | 本地与云端均无；仅有元数据行。扩展实验 B/C 需先补数据 |
| RoboTwin / RoboDojo 图像与 sessions | **0** | **NO** | 主实验不需要；跨环境实验 D 阶段再说 |
| 原生录像（`native/`） | 5.07 MB（1 jsonl + 1 jpg + 1 mp4） | 参考 | 仅 1 个 episode 的样例，**不是训练输入** |

## 3. 模型资源（禁止重复下载）

| 模型 | 路径 | 规模 | 用途 |
|---|---|---|---|
| **Qwen3.5-4B** | `<SFS>/Astra-CogDistill-VLA/models/Qwen3.5-4B` | 8.8 GB | **本项目唯一主实验 Base**（非 Qwen-VL 系列） |
| Qwen3-VL-4B-Instruct | 同树 `/models/Qwen3-VL-4B-Instruct` | 8.3 GB | 上一代项目基线；**只能作独立对照，不得作为本主实验 Base** |

## 4. 计算与仿真资源

| 资源 | 规格 | 状态 |
|---|---|---|
| `volcengine-a800`（4090 评测机） | 8× RTX 4090D 24 GB，Ubuntu 22.04 | GPU 0/3/5/6 有他人占用，1/2/7 空闲 |
| LIBERO 环境（A800） | robosuite 1.5.2 + mujoco 3.3.0，`/mnt/afs/xiaoliang/cheaper_rsi/.venv-pro` | 可用（已验证 closed-loop reset） |
| `ma-notebook-pb-1` | 8× Ascend 910B3，RUNNING | 训练主用 |
| `ma-notebook-pb-3` | 8× Ascend 910B3，RUNNING | 备用 / 并行 |

## 5. 明确缺失 / 需补采的资源

1. `astra-device`、`astra-control` 两种配置的 **LIBERO 会话记录** —— 扩展实验 B/C 的前置条件。
2. 新 seed / 新初始布局的 LIBERO 评测场景 —— 当前官方数据 **全部 seed=0、initial_state_index=0**，不具备天然泛化测试集。
3. Qwen3.5-4B 的多模态 Processor 可用性验证 —— 云上 `transformers` 版本是否识别 `qwen3_5` 尚未在本轮确认。
