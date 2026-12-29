#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick-start tool — runs the full people counting pipeline.

Usage:
    python tools/run.py                             # Default config (GUI mode)
    python tools/run.py --config etc/config.json
    python tools/run.py --source video.mp4           # Replay from file
    python tools/run.py --no-gui                     # Headless production mode
    python tools/run.py --device cuda:0              # Force GPU
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
os.chdir(project_root)

from main import main

if __name__ == "__main__":
    main()
