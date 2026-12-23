#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 10:48:25 2026

@author: lars-hoff

Create figures for SIP4700 lecture on lowpass sampling
"""

import lowpass_sampling_spectra

fig_size = [6, 6]

s = lowpass_sampling_spectra.SampledSpectra()
s.fig.set_size_inches(fig_size)

s.include_ref = True
s.bandwidth = 0.40  # Relative bandwidth
s.f_ref = 0.30

s.update_graphs()

s.fig.savefig(
    "lowpass-sampling-no-alias.png",
    dpi=300,
    format="png",
    bbox_inches="tight",
)

s.bandwidth = 0.65  # Relative bandwidth
s.f_ref = 0.55

s.update_graphs()

s.fig.savefig(
    "lowpass-sampling-alias.png",
    dpi=300,
    format="png",
    bbox_inches="tight",
)


s.bandwidth = 0.40  # Relative bandwidth
s.f_noise = 1.25  # Noise peak
s.white_noise_level = 0.0

s.include_ref = True
s.include_anti_alias = False
s.include_noise = True

s.update_graphs()

s.fig.savefig(
    "lowpass-sampling-noise_peak.png",
    dpi=300,
    format="png",
    bbox_inches="tight",
)

s.bandwidth = 0.65  # Relative bandwidth

s.include_ref = True
s.include_anti_alias = True
s.include_noise = False

s.update_graphs()

s.fig.savefig(
    "lowpass-sampling-anti_alias.png",
    dpi=300,
    format="png",
    bbox_inches="tight",
)


s.bandwidth = 0.40  # Relative bandwidth

s.include_ref = False
s.include_anti_alias = False
s.include_noise = False
s.white_noise_level = 0.035

s.update_graphs()

s.fig.savefig(
    "lowpass-sampling-white_noise.png",
    dpi=300,
    format="png",
    bbox_inches="tight",
)


s.include_anti_alias = True
s.update_graphs()

s.fig.savefig(
    "lowpass-sampling-white_noise_anti_alias.png",
    dpi=300,
    format="png",
    bbox_inches="tight",
)
