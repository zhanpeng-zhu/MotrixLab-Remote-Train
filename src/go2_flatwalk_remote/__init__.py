"""MotrixLab environment plugin entry point for Go2 flat-walk remote training."""

from __future__ import annotations


def register() -> None:
    """Register Go2 flat-walk environments into ``motrix_env_core.registry``."""
    from go2_flatwalk_remote import env  # noqa: F401
