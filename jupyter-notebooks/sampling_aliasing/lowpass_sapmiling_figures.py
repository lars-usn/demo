#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 10:48:25 2026

@author: lars-hoff

Create figures for SIP4700 lecture on lowpass sampling
"""

import lowpass_sampling_spectra

s = lowpass_sampling_spectra.SampledSpectra()
s.include_ref = True
s.bandwidth = 0.40  # Relative bandwidth
s.f_ref = 0.30


s.update_graphs()
