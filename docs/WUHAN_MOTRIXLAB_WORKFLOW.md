# MotrixLab 任务部署到武汉集群训练的标准流程（Agent / 新对话执行手册）

> **用途**：将本文档提供给全新的对话或 AI Agent，阅读后即可严格按标准流程把任意 **MotrixLab 0.5** 任务封装为最小插件仓库并提交到武汉 GPU 集群（RTX 3090 / RTX 4090）启动训练，无需重复排查已踩过的坑。

---

## 0. 硬性约束与避坑铁律（执行前必读）

1. **禁止 fork/clone 整个 `MotrixLab` 源码塞进远端训练仓库**：
   - 必须采用 **MotrixLab 官方插件注入模式**（参考 `https://github.com/Motphys/dexevt-mxlab`），只保留 `pyproject.toml`、`uv.lock`、`configs/`、自定义环境代码、本任务必需的机器人资产和 `scripts/train.py`。
2. **禁止修改 `motrix-pipeline` 源码或要求提 MR / 升级 `jobd`**：
   - 正常业务提交走 `http://motrix-jobd.mp`（使用 `.env` 中的 `JOBD_TOKEN_CLI`），服务端执行的是集群已部署的 `jobd` 镜像，本机改 `motrix-pipeline` 代码不会生效。
3. **禁止使用旧版直连 kubeconfig（`MOTRIX_DIRECT_VOLCANO=1` / `10.30.5.194:6443`）**：
   - 武汉集群已收敛至 `jobd`，历史静态 `locomotion-sa` token 已返回 `401 Unauthorized`。
4. **以下 5 个关键配置缺一不可**（缺任何一项都会在集群 Pod 内报错）：
   - 插件包内**自包含**本任务所需的机器人 XML 与 mesh 资产，并在 `pyproject.toml` 配 `[tool.setuptools.package-data]`（避免 `uv` 拉 Git 依赖时 `.obj` 变成 0 顶点 LFS 指针）；
   - `pyproject.toml` 必须包含 `"tensorboard>=2.18"`（RSL-RL 强依赖）并将 `[tool.uv.sources]` 固定到 `Motphys/MotrixLab` `v0.5.0`（`rev = "88b70e775e5c0bd4d030a4ef1c445b77f5d9a672"`，不带 `.git` 后缀，匹配镜像预装 `torch==2.7.0+cu128`）；
   - 插件仓库根目录必须提供可执行文件 `scripts/train.py`（`chmod +x`），将参数转发给 `mxlab train`（兼容当前 `jobd` 默认入口）；
   - 必须在本地跑通 `uv sync --python 3.10` + 1 轮冒烟测试并**提交 `uv.lock`**（Pod 内执行 `uv sync --frozen`）；
   - 实验 YAML 的 `extra_env` 必须同时配置 `GIT_LFS_SKIP_SMUDGE: "1"` 与 `GIT_CONFIG_COUNT: "1"`（`insteadOf` 重写 `https://github.com/Motphys/MotrixLab.git` 为目标插件仓库 `.git` URL），且 `uv_sync_extras: []`。
5. **严禁在 JuiceFS（`/data/jfs`）放 git 仓库、代码或虚拟环境**：只用来存 checkpoint、日志和资产。

---

## 1. 前置信息检查清单

执行前先核对以下条件，缺少则先向用户确认：

- [ ] **目标远端训练仓库 URL 与分支名**（例如 `https://github.com/<user>/MotrixLab-Remote-Train.git`，分支如 `feat/<task-name>`；公开仓无需 `GITHUB_TOKEN`，私有仓需在 `.env` 配 `GITHUB_TOKEN`）
- [ ] **目标集群节点**：
  - 武汉 RTX 3090：`volcano-wuhan-3090-7k62`
  - 武汉 RTX 4090：`volcano-wuhan-4090-7a23`
- [ ] **本地 `motrix-pipeline` 路径与 `.env`**：
  - 确认 `motrix-pipeline/.venv` 已就绪（若无则 `uv sync --group dev`）；
  - 确认 `motrix-pipeline/.env` 包含 `JOBD_TOKEN_CLI` 和 `MOTRIX_METRICS_TOKEN`；
  - 执行 `curl -s http://motrix-jobd.mp/healthz` 确认返回 `"status":"ok"`。

---

## 2. 标准执行流程（5 步闭环）

### Step 1：组装插件注入式最小任务仓库

在一个干净工作目录中构建如下最小结构（不同任务按分支隔离）：

```text
<repo>/
├── .gitattributes                            # *.obj / *.STL / *.npz 走 Git LFS
├── .gitignore                                # 忽略 .venv/ runs/ __pycache__/ *.egg-info/
├── pyproject.toml                            # 依赖 MotrixLab v0.5.0 + 注册 motrix_env_core.envs
├── uv.lock                                   # Step 2 生成后必须提交
├── scripts/train.py                          # chmod +x，转发至 mxlab train
├── configs/task/<env-id>/<algo>.yaml         # Hydra 任务配置（如 rslrl.ppo.yaml / motrix.fastsac.yaml）
└── src/<pkg_name>/
    ├── __init__.py                           # def register() -> None: import env
    ├── env.py                                # @registry.envcfg("<env-id>") + registry.env("<env-id>")
    └── assets/<robot>/...                    # 自包含本任务必需的 XML / URDF / mesh
```

**必须核对的 4 个核心模板**：

1. **`pyproject.toml`**：
   ```toml
   [build-system]
   requires = ["setuptools>=77,<83"]
   build-backend = "setuptools.build_meta"

   [project]
   name = "<pkg-dist-name>"
   version = "0.1.0"
   requires-python = ">=3.10,<3.14"
   dependencies = [
       "motrixlab",
       "motrix-rl[cuda]",
       "motrix-rl-rslrl",       # 若用 FastSAC/SKRL 可按需替换或增补
       "motrix-envs",           # 若复用内置基类或环境时保留
       "tensorboard>=2.18",
   ]

   [project.entry-points."motrix_env_core.envs"]
   <pkg-dist-name> = "<pkg_name>:register"

   [tool.setuptools.packages.find]
   where = ["src"]

   [tool.setuptools.package-data]
   <pkg_name> = ["assets/<robot>/*.xml", "assets/<robot>/assets/*.obj"]

   [tool.uv.sources]
   # 注意：此处 URL 不带 .git 后缀，避免被 extra_env 中的 insteadOf 误重写
   motrixlab = { git = "https://github.com/Motphys/MotrixLab", rev = "88b70e775e5c0bd4d030a4ef1c445b77f5d9a672", subdirectory = "motrixlab" }
   motrix-rl = { git = "https://github.com/Motphys/MotrixLab", rev = "88b70e775e5c0bd4d030a4ef1c445b77f5d9a672", subdirectory = "motrix_rl" }
   motrix-rl-rslrl = { git = "https://github.com/Motphys/MotrixLab", rev = "88b70e775e5c0bd4d030a4ef1c445b77f5d9a672", subdirectory = "motrix_rl_rslrl" }
   motrix-envs = { git = "https://github.com/Motphys/MotrixLab", rev = "88b70e775e5c0bd4d030a4ef1c445b77f5d9a672", subdirectory = "motrix_envs" }
   ```

2. **`src/<pkg_name>/env.py`**：
   - 将机器人配置中的 `MjcfFileCfg(file=...)` 指向 `Path(__file__).resolve().parent / "assets/..."`（不要依赖外部 `motrix-robots` 的 Git LFS 文件）；
   - 注意 `@configclass` 嵌套配置需从实例读取默认字段（例如 `_BASE_SCENE = BaseEnvCfg().scene`，不要直接访问类属性）。

3. **`scripts/train.py`**（必须 `chmod +x scripts/train.py`）：
   ```python
   #!/usr/bin/env python3
   from __future__ import annotations
   import sys
   from motrixlab.cli import main

   if __name__ == "__main__":
       sys.argv = ["mxlab", "train", *sys.argv[1:]]
       raise SystemExit(main())
   ```

4. **`configs/task/<env-id>/<algo>.yaml`**：
   - `task.env` 必须与 `env.py` 中注册的 `<env-id>` 一致。

---

### Step 2：本地 1 轮冒烟验证并推送到远程分支

在插件仓库根目录执行（必须先跑通本地再上集群）：
```bash
chmod +x scripts/train.py
uv sync --python 3.10
uv run --no-sync scripts/train.py \
  task=<env-id>/<algo> \
  algo.max_iterations=1 \
  num_envs=16 \
  render=false \
  play=false
```
> 若为 FastSAC，`max_iterations` 对应 `algo.trainer.num_learning_iterations=1`；若为 SKRL，对应 `algo.trainer.timesteps=1`。

确认输出 `Training completed` 且退出码为 `0` 后，清理 `.venv/` 与 `runs/`，确认 `uv.lock` 已生成，然后提交并推送：
```bash
rm -rf .venv runs
git lfs install --local
git add -A
git commit -m "feat(<task>): add minimal MotrixLab plugin repo"
git push origin <branch-name>
```

---

### Step 3：生成武汉集群实验 YAML

在 `motrix-pipeline/configs/experiments/motrixlab/<exp_name>.yaml` 写入实验配置：

```yaml
name: <exp_name>
description: "MotrixLab <task> plugin-injected training on Wuhan cluster"
environment: volcano-wuhan-3090-7k62   # 或 volcano-wuhan-4090-7a23
tenant: locomotion

git:
  remote: https://github.com/<user>/<repo>.git
  token: "${GITHUB_TOKEN:-}"
  lfs: true
  repo_dir: /opt/motrixlab-src

results: local

stages:
  train:
    adapter: motrixlab
    params:
      branches: [<branch-name>]
      task: <env-id>/<algo>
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
        GIT_LFS_SKIP_SMUDGE: "1"
        GIT_CONFIG_COUNT: "1"
        GIT_CONFIG_KEY_0: "url.https://github.com/<user>/<repo>.git.insteadOf"
        GIT_CONFIG_VALUE_0: "https://github.com/Motphys/MotrixLab.git"
      uv_sync_extras: []
      workdir: /tmp/motrixlab-run
    gpu_count: 1
    num_nodes: 1
```

---

### Step 4：通过 `jobd` 提交并验收训练启动

在 `motrix-pipeline` 目录执行（**不要加** `MOTRIX_DIRECT_VOLCANO=1` 或 `MOTRIX_RUN_LOCAL=1`）：
```bash
cd <path/to/motrix-pipeline>
.venv/bin/python -m motrix_pipeline.flows.motrixlab run \
  --config configs/experiments/motrixlab/<exp_name>.yaml
```

**成功启动的验收标准（逐项确认）**：
1. 终端打印 `jobd: run <run_id> pending on http://motrix-jobd.mp` 及 `http://motrix-live.mp/run/...` 链接；
2. Pod 日志中依次出现：
   - `From https://github.com/<user>/<repo>`（`insteadOf` 重写生效）；
   - `pulling LFS objects` 成功；
   - `uv sync` 在约 1–2 分钟内完成且未重下 CUDA 13 / PyTorch 2.12；
   - 训练日志开始打印 `Learning iteration 0/...`、`Steps per second`、`Mean reward`。
3. 向用户回报 **Run ID**、**JobD 面板链接**、**Motrix-Live 看板链接** 和 **JuiceFS 产出目录**（`/data/jfs/motrixlab/runs/<branch>__<sha7>__<flow_run_id>`）。

---

### Step 5：按需查询状态或停止任务

- **查询运行状态**：
  ```bash
  curl -s -H "Authorization: Bearer $JOBD_TOKEN_CLI" \
    "http://motrix-jobd.mp/v1/runs/<run_id>"
  ```
- **拉取最新日志**：
  ```bash
  curl -s -H "Authorization: Bearer $JOBD_TOKEN_CLI" \
    "http://motrix-jobd.mp/v1/runs/<run_id>/logs?cursor=0&limit_bytes=65536"
  ```
- **停止远端训练并释放 GPU**：
  ```bash
  curl -X POST -H "Authorization: Bearer $JOBD_TOKEN_CLI" \
    "http://motrix-jobd.mp/v1/runs/<run_id>/cancel"
  ```
  等待约 5 秒再次 `GET /v1/runs/<run_id>`，确认 `phase` 变为 `cancelled` 且 VolcanoJob 已删除。

---

## 3. 常见报错速查（遇到即定位，无需盲猜）

| 报错关键词 | 直接原因 | 立即修复动作 |
|---|---|---|
| `Mesh cooking failed` / `has no vertices` | 模型引用了 Git 依赖里未拉取的 LFS 指针 | 把 XML 和 `.obj` 放进自己插件包并配 `package-data` |
| `No module named 'tensorboard'` | `pyproject.toml` 漏了 `tensorboard` | 加 `"tensorboard>=2.18"` 并重跑 `uv sync` 更新 `uv.lock` |
| `image was built from Motphys/MotrixLab.git` | YAML 缺 `insteadOf` 重写或少了 `.git` 后缀 | 检查 `extra_env` 的 `GIT_CONFIG_COUNT/KEY_0/VALUE_0` |
| `Failed to spawn: scripts/train.py` | 仓库根目录缺可执行 `scripts/train.py` | 添加转发脚本并 `chmod +x scripts/train.py` 后提交推送 |
| `smudge filter lfs failed` | `extra_env` 漏了 `GIT_LFS_SKIP_SMUDGE: "1"` | 在实验 YAML 的 `extra_env` 补上 `GIT_LFS_SKIP_SMUDGE: "1"` |
| `401 Unauthorized`（`10.30.5.194:6443`） | 误用了 `MOTRIX_DIRECT_VOLCANO=1` 和失效 kubeconfig | 去掉该环境变量，直接走 `JOBD_TOKEN_CLI` 提交到 `jobd` |
