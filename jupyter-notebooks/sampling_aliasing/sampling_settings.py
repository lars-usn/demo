#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Settings common for the sampling demonstration notebooks

@author: lars-hoff
"""

import numpy as np
from enum import IntEnum


class FilterMode(IntEnum):
    NONE = 0
    LOWPASS = 1
    BANDPASS = 2


COLORS = {
    "original": "C0",
    "continuous": "C0",
    "alias": "C1",
    "sampled": "C1",
    "reconstructed": "C2",
    "reference": "C5",
    "nyquist": "#DCE8D5",
    "marker": "C0",
    "sample_rate": "#6B935E",
}

LINEFORMATS = {
    "original": {
        "linestyle": ":",
        "linewidth": 1.0,
        "color": COLORS["original"],
    },
    "continuous": {
        "linestyle": "-",
        "linewidth": 1.0,
        "color": COLORS["continuous"],
    },
    "filtered": {
        "linestyle": "-",
        "linewidth": 1.0,
        "color": COLORS["original"],
    },
    "alias": {
        "linestyle": "-",
        "linewidth": 1.0,
        "color": COLORS["alias"],
    },
    "reference": {
        "linestyle": ":",
        "linewidth": 1.0,
        "marker": "o",
        "color": COLORS["reference"],
    },
    "background": {
        "linestyle": "-", 
        "linewidth": 0.8,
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
    "sample_rate": {
        "linestyle": ":",
        "linewidth": 1.0,
        "color": COLORS["sample_rate"],
    },
}


def mirror_spectrum(s, change_sign=False):
    """Create mirrored copy of upper part of spectrum.

    The first element (DC) is not duplicated.
    Puts the mirrored copy before the original part. Works on real valued
    data. The input is interpreted as DC and positive frequencies, the
    output is the double-sided real-valuedpower spectrum.
    Length of the resulting array is 2n+1, where n is the length of the
    original array.

    Parameters
    ----------
    s : array_like
        Array containing DC and positive-frequency samples.
    change_sign : bool, optional
        Negate the mirrored values, useful for frequency arrays.

    Returns
    -------
    numpy.ndarray
        Mirrored array of length 2 * len(s) - 1.
    """
    s_mirror = s[1:][::-1]
    if change_sign:
        s_mirror = -s_mirror

    return np.concatenate([s_mirror, s])
