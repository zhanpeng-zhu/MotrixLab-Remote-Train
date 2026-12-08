"""Go2 flat-walk environment registered via MotrixLab's ``motrix_env_core.envs`` plugin entry point."""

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
    """Plugin-injected Unitree Go2 flat-walk environment with self-contained Go2 assets.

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
