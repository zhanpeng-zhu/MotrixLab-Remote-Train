# MotrixLab-Remote-Train (`feat/go2-walk-flat`)

Minimal MotrixLab plugin-injection repository for Go2 flat-walk RSL-RL PPO training.
Depends on `Motphys/MotrixLab` (`v0.5.0`) via `[tool.uv.sources]` and registers through the `motrix_env_core.envs` entry point without vendoring MotrixLab source code.

## Train

```bash
uv sync
uv run --no-sync mxlab train task=go2-walk-flat/rslrl.ppo
```
