#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proxy entry point for backwards compatibility with `python -m src.main`.
Direct execution should use root `main.py` (`python main.py`).
"""

import sys
import os

# Ensure project root is in sys.path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from main import main, parse_args

if __name__ == "__main__":
    main()
