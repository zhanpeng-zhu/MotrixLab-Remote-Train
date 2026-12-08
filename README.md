# MotrixLab-Remote-Train

多任务 MotrixLab 0.5 插件注入式远端训练仓库（武汉 GPU 集群 RTX 3090 / RTX 4090）。

## 文档

- [武汉 GPU 集群 MotrixLab 0.5 远端训练完整指南与踩坑记录](docs/WUHAN_MOTRIXLAB_GUIDE.md) — 面向新电脑 / 新同事的完整上手文档与 7 大踩坑复盘。
- [MotrixLab 任务部署到武汉集群训练的标准流程（Agent 执行手册）](docs/WUHAN_MOTRIXLAB_WORKFLOW.md) — 面向新对话 / AI Agent 的精简可执行 SOP。

## 任务分支

| 分支 | 任务 | 说明 |
|---|---|---|
| [`feat/go2-walk-flat`](https://github.com/zhanpeng-zhu/MotrixLab-Remote-Train/tree/feat/go2-walk-flat) | `go2-walk-flat-remote/rslrl.ppo` | Unitree Go2 平地行走 RSL-RL PPO（插件注入最小仓库，已实测通过武汉 3090 训练） |
