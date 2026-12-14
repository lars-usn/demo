"""Illustrate aliasing as repeated spectra in the frequency domain."""

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets

COLORS = {
    "original": "C0",
    "alias": "C1",
    "reference": "C5",
    "nyquist": "#DCE8D5",
}

LINEFORMATS = {
    "original": {
        "linestyle": ":",
        "linewidth": 1.0,
        "color": COLORS["original"],
    },
    "reference": {
        "linestyle": ":",
        "linewidth": 1.0,
        "marker": "o",
        "color": COLORS["reference"],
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
    "marker": {
        "linestyle": ":",
        "linewidth": 1.0,
        "color": "grey",
    },
}


class SampledSpectra:
    """
    Demonstration of aliasing as overlapping spectra in the frequency domain.
    """

    def __init__(self, initialise_widgets=True):

        # Fixed parameters
        self.n_samples = 1001
        self.f_max = 2.2  # Max. frequency to plot

        self.rng = np.random.default_rng(42)
        self.noise_samples = self.rng.standard_normal(self.n_samples)

        max_replica = int(np.ceil(2 * self.f_max))
        self.sample_rate_replicas = np.arange(-max_replica, max_replica + 1)
        self.n_replicas = len(self.sample_rate_replicas)

        self.frequency, self.df = np.linspace(
            -self.f_max,
            self.f_max,
            self.n_samples,
            retstep=True,
        )
        self.mask_nyquist = np.abs(self.frequency) < 0.5

        # Changed during runtime
        self.bandwidth = 0.40  # Relative bandwidth
        self.f_ref = 0.25  # Reference frequency, for marker
        self.f_noise = 1.2  # Noise peak
        self.noise_peak_width = 0.005  # Width of noise peak
        self.white_noise_level = 0.02
        self.noise_peak_amplitude = 0.7  # Height of noise peak

        self.include_ref = False
        self.include_anti_alias = False
        self.include_noise = False

        # Initialise display
        self.fig, self.axes, self.graphs = self.initialise_graphs()
        if initialise_widgets:
            self.widget_layout = self._create_widgets()
        self.update_graphs()

    def reference_markers(self, spectrum):
        """Mark a selected frequency and its aliases.

        Parameters
        ----------
        spectrum: array_like
            Input spectrum

        Returns
        -------
        f_mark: array_like
            Marked frequency with aliases
        spectrum_mark: array_like
            Spectrum value at marked frequencies
        """
        if not self.include_ref:
            return [], []

        f_ref = self.f_noise if self.include_noise else self.f_ref

        # Alsiases of the same frequency
        f_mark = f_ref + self.sample_rate_replicas

        idx_ref = np.abs(self.frequency - f_ref).argmin()
        f_ref = self.frequency[idx_ref]
        spectrum_mark = np.full_like(f_mark, spectrum[idx_ref])

        return f_mark, spectrum_mark

    # --------------------------------------------------------------
    # Define signals and noise
    # --------------------------------------------------------------
    @property
    def signal_spectrum(self):
        """Return continuous signal spectrum."""
        f = self.frequency
        s = np.zeros_like(f)
        mask = np.abs(f) < self.bandwidth
        x = np.abs(f[mask]) / self.bandwidth

        # Create illustrative spectrum shape
        arg = (2 * x - 1) * np.pi
        s[mask] = np.cos(arg) - x + 2
        s /= s.max()

        # Mirror upper half to lower
        idx_zero = np.abs(self.frequency).argmin()
        s[:idx_zero] = s[-idx_zero:][::-1]

        return s

    @property
    def white_noise(self):
        """Return a symmetric noise power spectrum."""
        noise = np.abs(self.noise_samples)
        idx_zero = np.abs(self.frequency).argmin()
        noise[:idx_zero] = noise[-idx_zero:][::-1]

        return self.white_noise_level * noise

    @property
    def noise_peak(self):
        """Return a noise peak, symmetric around zero."""
        idx_peak = np.abs(self.frequency - self.f_noise).argmin()
        f_peak = self.frequency[idx_peak]

        f_diff = self.frequency - f_peak
        idx = np.abs(f_diff) < self.noise_peak_width

        noise = np.zeros_like(self.frequency)
        noise[idx] += (
            self.noise_peak_amplitude
            / 2
            * (1 + np.cos(np.pi * f_diff[idx] / self.noise_peak_width))
        )

        # Replace lower half with mirrored copy of upper half
        n_middle = self.n_samples // 2
        noise[:n_middle] = noise[-n_middle:][::-1]

        return noise

    @property
    def anti_alias(self):
        """Return response of ideal anti-aliasing filter."""
        return (np.abs(self.frequency) < 0.5).astype(float)

    @property
    def spectrum_continuous(self):
        """Return  spectrum of original, continuous signal."""
        s = self.signal_spectrum
        if self.include_noise:
            s += self.noise_peak
        if self.white_noise_level > 0:
            s += self.white_noise

        return s

    def create_replicated_spectra(self):
        """Create replicated spectra shifted by integer sample rates.

        Returns
        -------
        s_continuous : numpy.ndarray
            Original continuous spectrum.
        s_filtered : numpy.ndarray
            Spectrum after optional anti-aliasing filtering.
        s_repeated : numpy.ndarray
            Matrix containing shifted spectral replicas.
        s_summed : numpy.ndarray
            Sum of the filtered spectrum and its replicas.
        """

        # Continuous signal, with anti-aliasing filter
        s_continuous = self.spectrum_continuous
        if self.include_anti_alias:
            s_filtered = s_continuous * self.anti_alias
        else:
            s_filtered = s_continuous

        # Repeated spectrum after sampling
        s_repeated = np.zeros((self.n_replicas, len(s_filtered)))
        n_spectrum = len(s_filtered)

        for k, f_shift in enumerate(self.sample_rate_replicas):
            if f_shift != 0:
                idx_shift = int(np.round(f_shift / self.df))

                if 0 < idx_shift < n_spectrum:
                    s_repeated[k, idx_shift:] = s_filtered[:-idx_shift]

                elif -n_spectrum < idx_shift < 0:
                    s_repeated[k, :idx_shift] = s_filtered[-idx_shift:]

        s_summed = s_filtered + s_repeated.sum(axis=0)

        return s_continuous, s_filtered, s_repeated, s_summed

    # ------------------------------------------------------------
    # Graph display
    # ------------------------------------------------------------
    def initialise_graphs(self):
        """Initialise graphs for spectra."""
        fig = plt.figure(
            figsize=(12, 6),
            constrained_layout=True,
            num="Sampling - Repeated Spectra",
        )

        n_subplots = 4
        axes = fig.subplots(n_subplots, 1, sharex=True)

        for ax in axes:
            for f_sn in self.sample_rate_replicas:
                ax.axvline(x=f_sn, **LINEFORMATS["marker"])
                ax.axvspan(-0.5, 0.5, color=COLORS["nyquist"])
                ax.set(
                    xlim=(-self.f_max, self.f_max),
                    ylim=(0, 2.0),
                )

        graphs = {}
        (graphs["original"],) = axes[0].plot([], [], **LINEFORMATS["original"])

        (graphs["reference"],) = axes[1].plot(
            [], [], **LINEFORMATS["reference"]
        )

        graphs["filtered"] = (
            axes[0].plot([], [], **LINEFORMATS["filtered"])[0],
            axes[1].plot([], [], **LINEFORMATS["filtered"])[0],
        )

        graphs["repeated"] = [
            axes[1].plot([], [], **LINEFORMATS["alias"])[0]
            for _ in range(self.n_replicas)
        ]

        (graphs["summed"],) = axes[2].plot([], [], **LINEFORMATS["alias"])
        (graphs["sampled"],) = axes[3].plot([], [], **LINEFORMATS["filtered"])

        # axis.axhline(y=0)

        axes[0].set_title(
            "Original spectrum - continuous signal",
            loc="left",
        )
        axes[1].set_title(
            "Replicas of filtered spectrum",
            loc="left",
        )
        axes[2].set_title(
            "Spectrum after sampling",
            loc="left",
        )
        axes[3].set_title(
            "Interpretation: Spectrum inside Nyquist limits",
            loc="left",
        )

        axes[-1].set(xlabel="Frequency [$f/f_s$]")

        return fig, axes, graphs

    def update_graphs(self):
        """Update values of all graphs."""

        s_continuous, s_filt, s_repeated, s_sum = (
            self.create_replicated_spectra()
        )
        self.graphs["original"].set_data(self.frequency, s_continuous)

        f_marks, spectrum_marks = self.reference_markers(s_filt)
        self.graphs["reference"].set_data(f_marks, spectrum_marks)

        for g in self.graphs["filtered"]:
            g.set_data(self.frequency, s_filt)

        for graph, spectrum in zip(self.graphs["repeated"], s_repeated):
            graph.set_data(self.frequency, spectrum)

        self.graphs["summed"].set_data(self.frequency, s_sum)

        self.graphs["sampled"].set_data(
            self.frequency[self.mask_nyquist],
            s_sum[self.mask_nyquist],
        )

        self.fig.canvas.draw_idle()

    # --------------------------------------------------------------
    # Widgets and callbacks
    # --------------------------------------------------------------

    # Callbacks
    def _bandwidth_change_callback(self, change):
        """Update bandwidth from widget."""
        self.bandwidth = change["new"]
        self.update_graphs()

    def _marker_change_callback(self, change):
        """Update reference frequency from widget."""
        self.f_ref = change["new"]
        self.update_graphs()

    def _include_marker_change_callback(self, change):
        """Update frequency marker visibility from widget."""
        self.include_ref = change["new"]
        self.update_graphs()

    def _f_noise_change_callback(self, change):
        """Update noise peak frequency from widget."""
        self.f_noise = change["new"]
        self.update_graphs()

    def _white_noise_change_callback(self, change):
        """Update white noise level from widget."""
        self.white_noise_level = change["new"]
        self.update_graphs()

    def _include_noise_change_callback(self, change):
        """Update noise peak visibility from widget."""
        self.include_noise = change["new"]
        self.update_graphs()

    def _include_anti_alias_change_callback(self, change):
        """Update anti-aliasing filter from widget."""
        self.include_anti_alias = change["new"]
        self.update_graphs()

    # Widget definitions
    def _create_widgets(self):
        """Create widgets for interactive operation."""
        # Title
        title = (
            "Sampling - Repeated Spectra. "
            "Ref. Figs. 2-4 and 2-5 in Lyons, "
            '"Understanding Digital Signal Processing", 3rd ed. (2011)'
        )

        title_widget = ipywidgets.HTML(
            f"<div style='font-weight:bold; font-size:120%;'>{title}</div>"
        )

        # empty_widget = ipywidgets.Label(" ")

        # # Layouts definitions
        # textbox_layout = {
        #     "layout": ipywidgets.Layout(width="98%"),
        #     "style": {"description_width": "180px"},
        # }

        slider_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="98%"),
            "style": {"description_width": "180px"},
        }

        checkbox_layout = {
            "layout": ipywidgets.Layout(width="98%"),
            "style": {"description_width": "30px"},
        }

        # Individual widgets
        bandwidth_widget = ipywidgets.FloatSlider(
            min=0.05,
            max=1.0,
            value=self.bandwidth,
            step=0.05,
            description="Bandwidth rel. sample rate",
            readout_format=".2f",
            **slider_layout,
        )
        bandwidth_widget.observe(
            self._bandwidth_change_callback,
            names="value",
        )

        marker_widget = ipywidgets.FloatSlider(
            min=-1.0,
            max=1.0,
            value=self.f_ref,
            step=0.05,
            description="Reference Frequency",
            readout_format=".2f",
            **slider_layout,
        )
        marker_widget.observe(
            self._marker_change_callback,
            names="value",
        )

        include_marker_widget = ipywidgets.Checkbox(
            value=self.include_ref,
            description="Mark",
            **checkbox_layout,
        )
        include_marker_widget.observe(
            self._include_marker_change_callback,
            names="value",
        )

        f_noise_widget = ipywidgets.FloatSlider(
            min=0,
            max=self.f_max,
            value=self.f_noise,
            step=0.05,
            description="Noise Peak Frequency",
            readout_format=".2f",
            **slider_layout,
        )
        f_noise_widget.observe(
            self._f_noise_change_callback,
            names="value",
        )

        white_noise_widget = ipywidgets.FloatSlider(
            min=0.0,
            max=0.2,
            value=self.white_noise_level,
            step=0.01,
            description="White noise level",
            readout_format=".3f",
            **slider_layout,
        )
        white_noise_widget.observe(
            self._white_noise_change_callback,
            names="value",
        )

        include_noise_widget = ipywidgets.Checkbox(
            value=self.include_noise,
            description="Include",
            **checkbox_layout,
        )
        include_noise_widget.observe(
            self._include_noise_change_callback,
            names="value",
        )

        include_anti_alias_widget = ipywidgets.Checkbox(
            value=self.include_anti_alias,
            description="Anti-aliasing filter",
            **checkbox_layout,
        )
        include_anti_alias_widget.observe(
            self._include_anti_alias_change_callback,
            names="value",
        )

        # Arrange in columns and lines
        left_col = ipywidgets.VBox(
            [
                bandwidth_widget,
                white_noise_widget,
                include_anti_alias_widget,
            ],
        )

        right_col = ipywidgets.VBox(
            [
                f_noise_widget,
                marker_widget,
            ]
        )

        checkbox_col = ipywidgets.VBox(
            [
                include_noise_widget,
                include_marker_widget,
            ]
        )

        left_col.layout = ipywidgets.Layout(width="35%")
        right_col.layout = ipywidgets.Layout(width="35%")
        checkbox_col.layout = ipywidgets.Layout(width="30%")

        widget_layout = ipywidgets.HBox(
            [
                left_col,
                right_col,
                checkbox_col,
            ],
            layout=ipywidgets.Layout(
                width="95%",
                display="flex",
                gap="20px",
                align_items="flex-start",
            ),
        )

        return ipywidgets.VBox([title_widget, widget_layout])
