#!/usr/bin/env python3
"""Compatibility launcher forwarding ``scripts/train.py`` to ``mxlab train``."""

from __future__ import annotations

import sys

from motrixlab.cli import main

if __name__ == "__main__":
    sys.argv = ["mxlab", "train", *sys.argv[1:]]
    raise SystemExit(main())
