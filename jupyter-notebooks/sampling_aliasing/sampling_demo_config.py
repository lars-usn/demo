#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Settings common for the sampling demonstration notebooks

@author: lars-hoff
"""

from enum import IntEnum


class FilterMode(IntEnum):
    NONE = 0
    LOWPASS = 1
    BANDPASS = 2


COLORS = {
    "continuous": "C0",
    "alias": "C1",
    "reference": "C5",
    "nyquist": "#DCE8D5",
    "marker": "C0",
    "sample_rate": "#6B935E",
}

LINEFORMATS = {
    "continuous": {
        "linestyle": "-",
        "linewidth": 1.0,
        "color": COLORS["continuous"],
    },
    "marker": {
        "linestyle": ":",
        "linewidth": 1.0,
        "color": COLORS["marker"],
        "marker": "|",
    },
    "gridline": {
        "linestyle": ":",
        "linewidth": 1.0,
        "color": "gray",
    },
    "alias": {
        "linestyle": "-",
        "linewidth": 1.0,
        "color": COLORS["alias"],
    },
    "sample_rate": {
        "linestyle": ":",
        "linewidth": 1.0,
        "color": COLORS["sample_rate"],
    },
}
