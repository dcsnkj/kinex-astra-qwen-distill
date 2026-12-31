# 评测方案（evaluation_plan）

> 唯一验收标准：**真实闭环任务成功率**。
> 不是 loss，不是 token accuracy，不是「看起来像」。
> 纪律：Base 与 SFT 必须用**相同任务、相同 seed、相同初始状态、相同预算**；Student 不得调用 Teacher。

---

## 0. 一页纸总结

| 对照 | 内容 | 说明 |
|---|---|---|
| **A** | Qwen3.5-4B Base | 能力基线 |
| **B** | Qwen3.5-4B + Astra SFT | 主实验 |
| **C** | GPT-6 Astra Teacher | 引用 Kinex 官方 34/40（**不得冒充本地重跑**） |
| 扩展 D | B + 视觉辅助监督 | 主实验完成后再做 |
| 扩展 E | D + RL | 最后再说 |

**第一优先级：A vs B 的配对对比。** 其他实验不得污染主实验记录。

---

## 1. 阶段一：环境可运行性（Smoke）

**本轮已实测：LIBERO 环境就绪**（A800）：

```text
libero OK  robosuite 1.5.2  mujoco 3.3.0
python: /mnt/afs/xiaoliang/cheaper_rsi/.venv-pro/bin/python
```

（`robosuite_models` 与 `mink` 缺失仅为告警，LIBERO Franka 任务不受影响。）

在 A800（`volcengine-a800`，空闲 GPU 1/2/7）执行：

| # | 检查 | 通过标准 |
|---:|---|---|
| 1 | LIBERO 单任务启动 | env.reset() 成功，agentview + wrist 图像非空 |
| 2 | 保存初始图像 | 落盘 PNG，人工确认是真实场景 |
| 3 | Qwen Base 推理一次 | 输出可解析为工具调用 |
| 4 | Qwen SFT 推理一次 | 同上 |
| 5 | **工具调用真被执行** | 机器人位姿真实变化（不是脚本代替） |
| 6 | 成功信号真实 | 用环境原生 success 判定，不用自造阈值 |

**红线**：绝不允许「脚本直接替 Qwen 执行动作，然后记为模型成功」。

### 已知环境事实（必须遵守）

- 必须 `settle`：LIBERO 初始状态物体悬空（`akita_black_bowl_1` z=0.970 → 5 步零动作后 0.898）。**不 settle 则抓取必失**。
- 图像需 `[::-1]` 翻转才与教师视角一致。
- 教师位姿是 **WORLD flange**，`TCP = flange + R@[0,0,0.097]`；**不要**再加 `dz=-0.097`。
- OSC_POSE 输入需归一化 `[-1,1]`（0.05 m/帧）。
- 缓存全部指向 `/tmp`（`NUMBA_CACHE_DIR` 等），否则 `/mnt/afs` 满导致静默失败。

---

## 2. 阶段二：Pilot（≥40 episodes）

Base 与 SFT **完全配对**：

```text
相同 task 集合、相同 seed、相同 initial_state_index、相同 max_steps
```

逐 episode 记录：

```csv
episode_id,task,seed,model,success,score,action_count,tool_call_count,invalid_tool_count,execution_failure_count,runtime
```

产出：

```text
pilot_results.csv
pilot_summary.json
pilot_failure_analysis.md
```

**Pilot 的作用是查错**：若发现输入/接口/图像/判定有问题，**先修再扩大**。

---

## 3. 阶段三：正式评测（四套件）

| 套件 | 任务数 | 备注 |
|---|---:|---|
| LIBERO-Long | 10 | task02/01–10 |
| LIBERO-Spatial | 10 | task02/11–20 |
| LIBERO-Object | 10 | task02/21–30 |
| LIBERO-Goal | 10 | task02/31–40 |

每模型 **≥3 个独立评测 seed**，Base/SFT 用配对 seed。

### 3.1 关于「新场景」的诚实处理

现实约束：**Kinex 官方数据全部 seed=0、initial_state_index=0**。LIBERO 的 `set_init_state` 只提供有限预置初始状态，**不是任意随机布局**。

因此：

1. **先验证**不同 `init_state_index` 是否真的改变场景（截图对比物体位置/朝向/机器人初始位姿）。**只改数字不算**。
2. 若确实产生真实差异 → 作为「未见初始化」评测，正常报告。
3. 若无法产生足够差异 → **降级为「未见任务」测试**，并在报告中**明确标注**，**不得**包装成「未见布局泛化」。
4. 绝不把「同 seed 换了个数字」当成泛化证据。

### 3.2 防泄漏

- 训练任务与测试任务按 task 分组隔离（见 training_plan §2.3）。
- 一个 episode 的所有决策步必须同属一个 split。
- 保存 `split_manifest.csv` 作为证据。

---

## 4. 必须报告的指标

| Metric | 含义 |
|---|---|
| **Success Rate** | 最终完成率（**首要**） |
| Success Count / Total Episodes | 绝对数 |
| Per-suite SR | 四套件分别 |
| Per-task SR | 每个任务 |
| Tool Call Accuracy | 工具名正确率 |
| Invalid Tool Rate | 无效调用率 |
| Execution Failure Rate | 执行失败率 |
| Recovery Rate | 失败后恢复成功率 |
| Average Actions | 平均动作数 |
| Inference Latency | 推理延迟 |

附加：
- 成功率**置信区间**（Wilson 区间）
- Base/SFT **配对差异**
- **McNemar 检验**（配对二分类）
- 每个模型的**失败案例**清单

**禁止只报平均值。**

---

## 5. 安全执行（工具调用）

Teacher 使用 `exec` 跑 Python，**绝不能让 Qwen 生成的文本直接进 shell**。

受限执行层（必须实现）：

| 措施 | 要求 |
|---|---|
| 工具白名单 | 只允许 LIBERO 相关动作工具 |
| 参数 Schema 校验 | 类型/范围/维度全检 |
| 动作范围检查 | 超工作空间直接拒 |
| 超时保护 | 每步上限（如 30 s） |
| 控制频率 | 固定 20 Hz 语义层 |
| 停止/重置接口 | 异常可中断 |

无法安全执行 → 记为 **Invalid Tool Call**，**不要静默改成别的动作**（会污染指标）。

---

## 6. 4090 资源与显存

| 项 | 值 |
|---|---|
| 机器 | `volcengine-a800` 8× RTX 4090D 24 GB |
| **可用 GPU** | **1、2、7**（0/3/4/5/6 有他人负载，禁止抢占） |
| 必须记录 | 显存峰值、推理延迟、图像预处理耗时、工具解析耗时、env step 耗时、是否 OOM |
| 精度 | 优先 BF16；OOM 才考虑量化，**量化必须单列，不得与 BF16 混比** |

---

## 7. 结果解释规则（防止过度宣称）

| 观察 | 允许的结论 | 禁止的结论 |
|---|---|---|
| B > A，且新初始化也 > A | 策略行为已迁移，具备一定泛化 | 「完全复现论文」 |
| B > A，但仅内部测试 | 有提升，泛化未证 | 「实现机器人泛化」 |
| B ≈ A | SFT 未带来闭环收益 | 「loss 降了所以成功」 |
| B < A | 如实报告并分析（过拟合/格式/接口） | 隐藏结果 |

**Astra 的 34/40 只能作为参照引用（Kinex 官方数据和改写指令口径），不得作为本地重跑成绩。**

---

## 8. 目录与交付

```text
kinex_libero_eval/
├── base_results/
├── sft_results/
├── astra_reference/
├── videos/
├── episode_logs/
├── paired_results.csv
├── summary.json
├── failure_analysis.md
└── final_evaluation_report.md
```

最终上传 OBS：checkpoint、config、tokenizer/processor、训练配置、训练日志、split manifest、数据处理代码、评测报告。
**原始数据若 OBS 已有则不重复上传。**
