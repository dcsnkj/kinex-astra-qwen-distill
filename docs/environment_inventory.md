# 环境清单（environment_inventory）

> 只记录**本轮实际探测**到的状态；未验证的项标注「未验证」，不做等价替换。
> 探测时间：2026-11-19。

## 1. 本机（Windows 中转站）

| 项 | 实际值 |
|---|---|
| 主机 / 用户 | `LAPTOP-17SVCJLV` / `ckxxx` |
| GPU | 1× RTX 5060 Laptop, 8151 MiB, driver 592.19 |
| Python | `<LOCAL_USER_DIR>\anaconda3\python.exe` 3.13.9 |
| 定位 | **仅做元数据审计、数据构建、文件中转**；不承担训练与仿真 |

注意：本机 GPU 显存 8 GB 且为笔电卡，**不是**本项目说的「本地 RTX 4090」。项目中「本地 4090」指 `volcengine-a800`。

## 2. 火山 A800（本地 4090 评测机）

| 项 | 实际值 |
|---|---|
| SSH | `ssh -p 20000 -i <key> root@103.237.29.215`（别名 `volcengine-a800`） |
| 系统 | Ubuntu 22.04.5 LTS |
| GPU | 8× RTX 4090D 24 GB |
| 工作区 | `/path/to/gpu_workspace/kinex_libero` |
| Python | `/mnt/afs/xiaoliang/cheaper_rsi/.venv-pro/bin/python` |
| 磁盘 | `/mnt/afs` **100% 满（剩 9.4 G）**、`/mnt/afs_engine` 610 G free |

GPU 实测占用（探测时刻）：

```
0: 9208 MiB   1: 4 MiB    2: 4 MiB    3: 7593 MiB
4: 10089 MiB  5: 18501 MiB 6: 11639 MiB (44% util)  7: 5 MiB
```

→ 空闲卡：**1、2、7**；0/3/4/5/6 有他人负载，**不得抢占**。

必须的环境变量（历史实测，避免 numba/mpl 写满 `/mnt/afs`）：

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/tmp/kn_libero_cfg
export NUMBA_CACHE_DIR=/tmp/kn_numba XDG_CACHE_HOME=/tmp/kn_xdg MPLCONFIGDIR=/tmp/kn_mpl
cd /tmp   # 不要在 SFS 深目录里跑，避免 socket 路径过长
```

## 3. 华为云 ModelArts（训练）

| 项 | pb-1 | pb-3 |
|---|---|---|
| 实例 ID | `9b6ac857-71bb-4c94-82a3-74c5bf13ed68` | `9b6ac857-b6c3-4bc9-be2b-0f2ee3d33c3a` |
| SSH 端口（2026-11-19 实测） | `31486` | `30232` |
| 状态 | RUNNING | RUNNING |
| NPU | 8× Ascend 910B3 | 8× Ascend 910B3 |
| 架构 / 用户 | aarch64 / `ma-user` | 同左 |

共享存储：

| 挂载点 | 容量 | 说明 |
|---|---|---|
| `/mnt/sfs-turbo-wangfei` | 30T，**11T free** | pb-1/pb-3 共用；项目根 `/path/to/workspace` |
| `/mnt/wangfei-sfs-2` | — | **本轮 `df` 卡死（挂载异常）**，已确认不可用于本轮操作，需先修挂载 |
| `/home/ma-user/work` | ~4.9 GiB/实例 | 已被其它项目（h3-*/code2av 等）占用，**不是空的临时盘** |

OBS：`obsutil` 配置存在于 `/home/ma-user/.obsutilconfig`，但 `obsutil` 可执行文件本轮**未在 PATH 中找到**；已有 OBS 归档前缀为 `obs://<BUCKET>/...`。上传前需先确认 obsutil 位置或改用其它路径。

## 4. 已知环境风险（历史踩坑，必须遵守）

1. `/mnt/afs` 满 → `MCP server did not start` → 整轮评测静默失败约 5.5 h。**写前必 `df -h`**。
2. `/mnt/wangfei-sfs-2` 现存挂载异常，`df` 会挂死，任何脚本不得无超时访问。
3. 华为云与 4090 之间 **443 不通**，跨云传文件必须走本机三段式中转。
4. 4090 上不能在 `bash -c` 里写 `pgrep -f "run_xxx.py --tag X"`，会匹配到 ssh 自身并杀掉会话。
5. 训练启动用 `setsid nohup ... < /dev/null > log 2>&1 &`；普通 `nohup` 经 ssh 会被杀。
