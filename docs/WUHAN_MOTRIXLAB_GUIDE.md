# 武汉 GPU 集群 MotrixLab 0.5 远端训练完整指南与踩坑记录

本指南面向新电脑或新加入的同事，完整记录如何基于 **MotrixLab 0.5 官方插件注入模式** 与 **`motrix-pipeline`（`http://motrix-jobd.mp`）** 在武汉 GPU 集群（RTX 3090 / RTX 4090）上搭建、提交、监控和停止强化学习训练任务，并系统复盘从零跑通全流程中遇到的全部问题与解决方案。

---

## 一、整体架构与核心原则

在武汉集群上跑 MotrixLab 训练涉及三个核心系统：

| 系统 | 地址 / 仓库 | 职责 |
|---|---|---|
| **你的任务仓库**（插件注入式） | 例如 `https://github.com/<user>/MotrixLab-Remote-Train` | 存放自定义环境代码、机器人资产、Hydra 训练配置与 `uv.lock`；不拷贝 MotrixLab 源码 |
| **调度流水线 `motrix-pipeline`** | `git@gitlab.mp:motphys/vla/motrix-pipeline.git` | 在本机向武汉 `http://motrix-jobd.mp` 提交实验 YAML，由集群拉起 VolcanoJob Pod |
| **监控与存储** | `http://motrix-jobd.mp`、`http://motrix-live.mp`、`http://jfs.mp` | `jobd` 管任务生命周期与日志；`motrix-live` 看实时训练曲线；JuiceFS（`/data/jfs`）存 checkpoint 与日志 |

开始前请牢记以下四条原则：

1. **采用官方插件注入，不 clone 整个 `MotrixLab`**：参考官方范例 [Motphys/dexevt-mxlab](https://github.com/Motphys/dexevt-mxlab)，通过 `pyproject.toml` 依赖 `MotrixLab` 并使用 `motrix_env_core.envs` entry point 注入环境。
2. **统一通过 `jobd` 提交，不使用历史 kubeconfig**：只需 `.env` 中的 `JOBD_TOKEN_CLI`，不需要找管理员签发直连 kubeconfig，也不需要修改 `motrix-pipeline` 或提 MR。
3. **单仓多任务用分支管理**：一个公开/私有的 `MotrixLab-Remote-Train` 仓库可以承载多个任务，每个任务或实验变体占一个独立分支（例如 `feat/go2-walk-flat`）。
4. **严格遵守 JuiceFS（JFS）规范**：
   - **严禁**在 `/data/jfs` 上直接放 git 仓库、代码或 pip/conda/uv 虚拟环境（元数据密集负载会拖慢整个集群缓存）；
   - `/data/jfs` 仅用于存放资产、训练轨迹、checkpoint 与训练日志；
   - 搬运数据走 S3（`http://jfs.mp`），训练容器内读取走挂载路径 `/data/jfs/...`。

---

## 二、新电脑一次性环境搭建

### 1. 检查基础工具
确保本机已安装 `git`、`git-lfs`、`uv`（推荐 `uv >= 0.9`）：
```bash
git --version
git lfs version
uv --version
```
若未安装 `uv`，可执行：
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 拉取并初始化 `motrix-pipeline`
```bash
git clone git@gitlab.mp:motphys/vla/motrix-pipeline.git
cd motrix-pipeline
uv sync --group dev
```

### 3. 配置 `motrix-pipeline/.env`
在 `motrix-pipeline` 根目录新建 `.env` 并收紧权限（`chmod 600 .env`，切勿提交至 git）：
```dotenv
# 必填：武汉集群 jobd 的 CLI 提交 token（向管理员获取）
JOBD_TOKEN_CLI=<向管理员获取>

# 必填（开启 http://motrix-live.mp 实时训练曲线上报）
MOTRIX_METRICS_TOKEN=<向管理员获取>

# 可选：若实验配置开启 results: s3 发布到 MinIO 时填写
AWS_ACCESS_KEY_ID=<向管理员获取>
AWS_SECRET_ACCESS_KEY=<向管理员获取>
AWS_ENDPOINT_URL=http://vla.minio.mp:9000
AWS_REGION=ap-east-1

# 可选：仅当拉取私有 GitHub / GitLab 仓库时填写
GITHUB_TOKEN=
GITLAB_TOKEN=
```

### 4. 连通性快速自检
```bash
curl -s http://motrix-jobd.mp/healthz
# 正常会返回类似：{"status":"ok","checks":{"db":"ok","tick":"ok"},...}
```

---

## 三、按插件注入模式构建任务仓库（以 Go2 平地行走为例）

以实测跑通的仓库 `zhanpeng-zhu/MotrixLab-Remote-Train`（分支 `feat/go2-walk-flat`）为例，整仓仅 **26 个文件（约 28 MB，其中 16 个 Go2 `.obj` 资产走 LFS）**。

### 1. 仓库目录结构
```text
MotrixLab-Remote-Train/
├── .gitattributes
├── .gitignore
├── README.md
├── pyproject.toml
├── uv.lock
├── scripts/
│   └── train.py
├── configs/
│   └── task/
│       └── go2-walk-flat-remote/
│           └── rslrl.ppo.yaml
└── src/
    └── go2_flatwalk_remote/
        ├── __init__.py
        ├── env.py
        └── assets/
            └── go2/
                ├── go2_mjx.xml
                └── assets/*.obj
```

### 2. 关键文件内容

#### `.gitattributes`
```gitattributes
*.obj filter=lfs diff=lfs merge=lfs -text
```

#### `.gitignore`
```gitignore
.venv/
runs/
__pycache__/
*.egg-info/
.pytest_cache/
```

#### `pyproject.toml`
```toml
[build-system]
requires = ["setuptools>=77,<83"]
build-backend = "setuptools.build_meta"

[project]
name = "go2-flatwalk-remote"
version = "0.1.0"
description = "Minimal MotrixLab plugin-injection project for Go2 flat-walk training"
requires-python = ">=3.10,<3.14"
dependencies = [
    "motrixlab",
    "motrix-rl[cuda]",
    "motrix-rl-rslrl",
    "motrix-envs",
    "tensorboard>=2.18",
]

# MotrixLab 官方环境自动发现插件入口
[project.entry-points."motrix_env_core.envs"]
go2-flatwalk-remote = "go2_flatwalk_remote:register"

[tool.setuptools.packages.find]
where = ["src"]

# 将任务所需的机器人 XML 与 mesh 随插件包打包，避免外部 Git 依赖的 LFS 指针失效
[tool.setuptools.package-data]
go2_flatwalk_remote = ["assets/go2/*.xml", "assets/go2/assets/*.obj"]

# 固定依赖 Motphys/MotrixLab v0.5.0（锁定 torch 2.7.0+cu128，与武汉集群镜像内置 venv 一致）
[tool.uv.sources]
motrixlab = { git = "https://github.com/Motphys/MotrixLab", rev = "88b70e775e5c0bd4d030a4ef1c445b77f5d9a672", subdirectory = "motrixlab" }
motrix-rl = { git = "https://github.com/Motphys/MotrixLab", rev = "88b70e775e5c0bd4d030a4ef1c445b77f5d9a672", subdirectory = "motrix_rl" }
motrix-rl-rslrl = { git = "https://github.com/Motphys/MotrixLab", rev = "88b70e775e5c0bd4d030a4ef1c445b77f5d9a672", subdirectory = "motrix_rl_rslrl" }
motrix-envs = { git = "https://github.com/Motphys/MotrixLab", rev = "88b70e775e5c0bd4d030a4ef1c445b77f5d9a672", subdirectory = "motrix_envs" }
```

#### `src/go2_flatwalk_remote/__init__.py`
```python
"""MotrixLab environment plugin entry point."""

from __future__ import annotations


def register() -> None:
    """Register custom environments into ``motrix_env_core.registry``."""
    from go2_flatwalk_remote import env  # noqa: F401
```

#### `src/go2_flatwalk_remote/env.py`
```python
"""Go2 flat-walk environment registered via ``motrix_env_core.envs``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import MjcfFileCfg
from motrix_envs.locomotion.quadruped.cfg import QuadrupedSceneCfg
from motrix_envs.locomotion.quadruped.go2 import Go2WalkDirectEnvCfg
from motrix_envs.locomotion.quadruped.walk_np import QuadrupedWalkTask
from motrix_robots.unitree import UnitreeGo2Robot

_GO2_MJCF = str(Path(__file__).resolve().parent / "assets" / "go2" / "go2_mjx.xml")
_BASE_SCENE = Go2WalkDirectEnvCfg().scene


@registry.envcfg("go2-walk-flat-remote")
@configclass
class Go2WalkFlatRemoteEnvCfg(Go2WalkDirectEnvCfg):
    """Plugin-injected Unitree Go2 flat-walk environment with self-contained assets.

    zh_CN: 通过 MotrixLab 插件机制注入的 Unitree Go2 平地行走环境。
    """

    scene: QuadrupedSceneCfg = replace(
        _BASE_SCENE,
        objs=replace(
            _BASE_SCENE.objs,
            robot=UnitreeGo2Robot(model=MjcfFileCfg(file=_GO2_MJCF)),
        ),
    )


registry.env("go2-walk-flat-remote")(QuadrupedWalkTask)
```

#### `scripts/train.py`（必须可执行：`chmod +x scripts/train.py`）
```python
#!/usr/bin/env python3
"""Compatibility launcher forwarding ``scripts/train.py`` to ``mxlab train``."""

from __future__ import annotations

import sys

from motrixlab.cli import main

if __name__ == "__main__":
    sys.argv = ["mxlab", "train", *sys.argv[1:]]
    raise SystemExit(main())
```

#### `configs/task/go2-walk-flat-remote/rslrl.ppo.yaml`
```yaml
# @package _global_
defaults:
  - /algo_base@algo: rslrl.ppo
  - _self_
task:
  env: go2-walk-flat-remote
  rllib: rslrl
  algo: ppo
  train_backend: null
num_envs: 1024
play_num_envs: 16
seed: 1
checkpoint:
  interval: 100
algo:
  max_iterations: 2000
  obs_groups:
    actor:
      - policy
    critic:
      - value
  actor:
    hidden_dims:
      - 512
      - 256
      - 128
    init_noise_std: 0.5
  critic:
    hidden_dims:
      - 512
      - 256
      - 128
  algorithm:
    desired_kl: 0.01
    entropy_coef: 0.001
```

### 3. 本地验证并推送（上集群前必做）
```bash
chmod +x scripts/train.py
uv sync --python 3.10
uv run --no-sync scripts/train.py \
  task=go2-walk-flat-remote/rslrl.ppo \
  algo.max_iterations=1 \
  num_envs=16 \
  render=false \
  play=false
```
确认输出 `Training completed` 且退出码为 `0` 后，清理 `.venv` 和 `runs`（或确认已在 `.gitignore`），提交所有文件（含 `uv.lock`）并推送到远程分支：
```bash
git lfs install --local
git add -A
git commit -m "feat(go2): minimal MotrixLab plugin-injection repo"
git push -u origin feat/go2-walk-flat
```

---

## 四、在武汉集群提交训练、监控与管理

### 1. 编写实验 YAML
在 `motrix-pipeline/configs/experiments/motrixlab/` 下创建实验配置文件（例如 `go2_walk_flat_wuhan_3090.yaml`）：

- 武汉 RTX 3090 节点：`environment: volcano-wuhan-3090-7k62`
- 武汉 RTX 4090 节点：`environment: volcano-wuhan-4090-7a23`

```yaml
name: go2_walk_flat_wuhan_3090
description: "MotrixLab Go2 flat-walk plugin-injected RSL-RL PPO training on Wuhan RTX 3090"
environment: volcano-wuhan-3090-7k62
tenant: locomotion

git:
  remote: https://github.com/<你的账号>/<你的仓库>.git
  token: "${GITHUB_TOKEN:-}"
  lfs: true
  repo_dir: /opt/motrixlab-src

results: local

stages:
  train:
    adapter: motrixlab
    params:
      branches: [feat/go2-walk-flat]
      task: go2-walk-flat-remote/rslrl.ppo
      train_backend: torch
      num_envs: 1024
      seed: 1
      render: false
      play: false
      logging_backend: tensorboard
      logging_interval: 100
      checkpoint_interval: 100
      max_iterations: 2000
      resume: null
      extra_overrides: []
      extra_env:
        # 1) 跳过 uv sync 检出上游 Motphys/MotrixLab 时的无关 LFS smudge
        GIT_LFS_SKIP_SMUDGE: "1"
        # 2) 将镜像内 /opt/motrixlab-src 的官方仓 origin 重写为你的插件仓库
        GIT_CONFIG_COUNT: "1"
        GIT_CONFIG_KEY_0: "url.https://github.com/<你的账号>/<你的仓库>.git.insteadOf"
        GIT_CONFIG_VALUE_0: "https://github.com/Motphys/MotrixLab.git"
      # 插件仓库自身未声明 optional extras，必须设为 []
      uv_sync_extras: []
      workdir: /tmp/motrixlab-run
    gpu_count: 1
    num_nodes: 1
```

> 关键说明：`extra_env` 中的 `insteadOf` 精准匹配带 `.git` 后缀的 `https://github.com/Motphys/MotrixLab.git`（即镜像内置 `origin`），而 `pyproject.toml` 中的 `[tool.uv.sources]` 写的是不带 `.git` 后缀的 `https://github.com/Motphys/MotrixLab`，因此两者互不干扰。

### 2. 提交训练
```bash
cd motrix-pipeline
.venv/bin/python -m motrix_pipeline.flows.motrixlab run \
  --config configs/experiments/motrixlab/go2_walk_flat_wuhan_3090.yaml
```

### 3. 查看监控与日志
提交后终端会打印三个核心地址：
- **JobD 面板**（任务状态、Pod 日志）：`http://motrix-jobd.mp/dashboard/runs/<run_id>`
- **Motrix-Live 看板**（实时 reward / episode length / FPS 曲线）：`http://motrix-live.mp/run/<branch>__<sha7>__<flow_run_id>`
- **JuiceFS 持久化产出路径**：`/data/jfs/motrixlab/runs/<branch>__<sha7>__<flow_run_id>`（含 `_job.log`、TensorBoard `events.out.tfevents.*`、checkpoint、metadata）

实测参考性能（武汉 RTX 3090，1 卡，`num_envs=1024`，`go2-walk-flat-remote/rslrl.ppo`）：
- Pod 调度 + 拉取代码 + LFS + `uv sync` 总准备时间：约 **2 分钟**
- 训练吞吐：约 **50,000–52,500 steps/s**（每轮约 0.47–0.50s，2000 iterations 总耗时约 **16 分钟**）

### 4. 取消 / 停止正在运行的训练
- **前台正在跟随日志**：直接按 `Ctrl+C`，`jobd` 会自动向 Volcano 下发中止并删除 Pod 释放 GPU；
- **后台或已断开终端**：在 JobD 网页点击 Cancel，或在终端执行：
  ```bash
  source motrix-pipeline/.env
  curl -X POST -H "Authorization: Bearer ${JOBD_TOKEN_CLI}" \
    "http://motrix-jobd.mp/v1/runs/<run_id>/cancel"
  ```
  稍等数秒再查询确认状态变为 `cancelled`：
  ```bash
  curl -s -H "Authorization: Bearer ${JOBD_TOKEN_CLI}" \
    "http://motrix-jobd.mp/v1/runs/<run_id>"
  ```

---

## 五、全流程踩坑记录与解决办法

本次从零打通武汉集群共遇到 **7 个典型坑**，均已逐一实测验证解决：

### 坑 1：把整个 `MotrixLab` 源码推送到新建仓库，触发 GitHub `GH008` 且仓库臃肿
- **报错现象**：
  ```text
  remote: error: GH008: Your push referenced at least 28 unknown Git LFS objects
  remote: pre-receive hook declined
  ```
  且整个仓库体积达 556 MB（585 个 LFS 对象）。
- **根因**：新建的独立仓库不是 GitHub Fork，直接推完整历史提交时 GitHub 会校验历史上所有 LFS 对象（含早年已删除的视频文件）；同时 MotrixLab 0.5 官方本身不推荐 clone 整个框架源码开发。
- **解决办法**：改为 **MotrixLab 官方插件注入仓库**（参考 `Motphys/dexevt-mxlab`），只保留 `pyproject.toml`、`uv.lock`、`configs/`、自定义环境与本任务必需资产，仓库体积直接从 556 MB 降到约 28 MB（26 个文件）。

### 坑 2：依赖 GitHub 上 `motrix-robots` 的模型资产，启动时报 `Mesh cooking failed`
- **报错现象**：
  ```text
  WARN motrixsim_hl::msd2model: skipping invalid mesh asset "base_0" ... has no vertices
  RuntimeError: Mesh cooking failed: mesh source "base_0" was not registered in MeshCookingBuilder
  ```
- **根因**：`uv` 拉取 Git 依赖时不会自动执行 `git lfs pull`，导致从 GitHub 安装的 `motrix-robots` 包中所有 `.obj` 模型都是 LFS 文本指针（0 顶点）。
- **解决办法**：将本任务所需的机器人 XML 和 `.obj` 文件放进自己插件包的 `src/<pkg>/assets/`，在 `pyproject.toml` 中通过 `[tool.setuptools.package-data]` 随包安装，并在自定义 `EnvCfg` 中用 `UnitreeGo2Robot(model=MjcfFileCfg(file=...))` 指向包内 XML。

### 坑 3：RSL-RL 启动报错 `ModuleNotFoundError: No module named 'tensorboard'`
- **报错现象**：
  ```text
  File ".../rsl_rl/utils/logger.py", line 81, in init_logging_writer
    from torch.utils.tensorboard import SummaryWriter
  ModuleNotFoundError: No module named 'tensorboard'
  ```
- **根因**：`motrix-rl-rslrl` 包本身没有将 `tensorboard` 列为强依赖，而 RSL-RL 训练器初始化日志写入器时会导入它。
- **解决办法**：在插件仓库的 `pyproject.toml` `dependencies` 中显式加上 `"tensorboard>=2.18"`，重新执行 `uv sync` 更新 `uv.lock`。

### 坑 4：用旧版直连 kubeconfig（`MOTRIX_DIRECT_VOLCANO=1`）报 `401 Unauthorized`
- **报错现象**：
  ```text
  HTTP response body: {"kind":"Status","apiVersion":"v1","status":"Failure","message":"Unauthorized","reason":"Unauthorized","code":401}
  ```
- **根因**：武汉集群已统一收敛到 `http://motrix-jobd.mp` 调度，早期分享的静态 `locomotion-sa` kubeconfig（`10.30.5.194:6443`）token 已被回收/轮换（与本机网络或 VPN 无关）。
- **解决办法**：不要走 `MOTRIX_DIRECT_VOLCANO=1` 或旧版 kubeconfig，统一在 `motrix-pipeline/.env` 配置 `JOBD_TOKEN_CLI` 走 `http://motrix-jobd.mp` 提交。

### 坑 5：在实验 YAML 里填自己的仓库地址，Pod 校验不通过
- **报错现象**：
  ```text
  image was built from https://github.com/Motphys/MotrixLab.git, but the experiment asks for https://github.com/<user>/<repo>.git
  ```
- **根因**：集群镜像内 `/opt/motrixlab-src` 的 `origin` 写死为官方仓库，Pod 启动后 `check_remote` 会比较 `git remote get-url origin` 与实验 YAML 中的 `git.remote`。
- **解决办法**：在实验 YAML 的 `extra_env` 中使用标准 Git URL 重写（`GIT_CONFIG_COUNT: "1"` + `url.<你的仓库.git>.insteadOf = https://github.com/Motphys/MotrixLab.git`）。Git 的 `remote get-url` 和 `fetch` 都会自动应用该规则，无需修改 `motrix-pipeline` 或重启 `jobd`。

### 坑 6：MotrixLab 0.5.0 提交到 `jobd` 报 `Failed to spawn: scripts/train.py`
- **报错现象**：
  ```text
  error: Failed to spawn: `scripts/train.py`
    Caused by: No such file or directory (os error 2)
  ```
- **根因**：MotrixLab 0.5.0 已移除 `scripts/train.py`、统一改用 `mxlab train`；而集群当前部署的 `jobd` 服务端 `MotrixLabAdapter` 默认仍执行 `uv run --no-sync scripts/train.py`（在本机修改 `motrix-pipeline` 源码对远端 `jobd` 不生效）。
- **解决办法**：在自己的插件仓库中添加一个 5 行、带可执行权限（`chmod +x`）的 `scripts/train.py`，将全部命令行参数原样转发给 `motrixlab.cli:main`（`["mxlab", "train", *sys.argv[1:]]`）。

### 坑 7：Pod 内 `uv sync` 触发上游无关 LFS smudge 报错，或重装 CUDA/Torch 耗时 17 分钟
- **报错现象**：
  ```text
  fatal: artifacts/g1-wbt-dance.deploy/payloads/motion.npz: smudge filter lfs failed
  ```
  或 `uv sync` 卸载镜像内置 `torch==2.7.0+cu128` 并重新下载 `torch==2.12.0+cu130` 等 41 个包，耗时 17 分钟以上。
- **根因**：
  1. 集群镜像全局开启了 `git-lfs`，`uv` 在检出 `Motphys/MotrixLab` Git 依赖时会自动 smudge 上游仓库里的其他无关大文件；
  2. 如果依赖了最新的 `main` 分支，其 `uv.lock` 升级到了 CUDA 13 + PyTorch 2.12，与镜像预置的 `/opt/motrixlab-venv`（`torch==2.7.0+cu128`）不匹配。
- **解决办法**：
  1. 在实验 YAML 的 `extra_env` 中加入 `GIT_LFS_SKIP_SMUDGE: "1"`（驱动脚本会单独对你的插件仓库执行 `git lfs pull`，你自己的 Go2 资产不受影响）；
  2. 在 `pyproject.toml` 中将 `[tool.uv.sources]` 固定到 `Motphys/MotrixLab` `v0.5.0`（commit `88b70e775e5c0bd4d030a4ef1c445b77f5d9a672`），复用镜像里的 `torch==2.7.0+cu128`，使 Pod 准备时间缩短至约 2 分钟。
