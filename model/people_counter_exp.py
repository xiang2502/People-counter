#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) People Counter E-Gates Project

"""
Custom YOLOX-Tiny experiment for overhead head detection.

Single-class (person/head) configuration based on YOLOX-Tiny.
Used as the primary detector in the people counting pipeline.

Usage:
    # From tools/run.py or direct YOLOX training:
    python -m yolox.tools.train -f model/people_counter_exp.py -c weights/yolox_tiny.pth
"""

import os

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()

        # ----- Architecture: YOLOX-Tiny -----
        self.depth = 0.33
        self.width = 0.375

        # ----- Single class: person / head -----
        self.num_classes = 1

        # ----- Input size (matched to camera output 640x480 aspect) -----
        self.input_size = (416, 416)
        self.test_size = (416, 416)

        # ----- Data augmentation -----
        self.mosaic_scale = (0.5, 1.5)
        self.random_size = (10, 20)
        self.enable_mixup = False

        # ----- Inference thresholds -----
        self.test_conf = 0.45
        self.nmsthre = 0.45

        # ----- Experiment name -----
        self.exp_name = os.path.splitext(
            os.path.basename(__file__)
        )[0]
