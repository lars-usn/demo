"""Illustrate aliasing as repeated spectra in the frequency domain."""

from math import pi
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets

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
    Demonstation of aliasing as overlaping spectra in the frequency domain.
    """

    def __init__(self, initialise_widgets=True):

        # Fixed parameters
        self.n_samples = 1001
        self.f_max = 2.2  # Max. frequency to plot
        f_int = int(np.ceil(2 * self.f_max))

        self.frequency_span = np.arange(-f_int, f_int + 1)
        self.n_replicas = len(self.frequency_span)

        self.frequency, self.df = np.linspace(
            -self.f_max,
            self.f_max,
            self.n_samples,
            retstep=True,
        )
        self.mask_nyquist = np.abs(self.frequency) < 0.5

        # Changed during runtime
        self.bandwidth = 0.40  # Relative bandwidth
        self.f_ref = 0.25  # Reference fraquency, for marker
        self.f_noise = 1.2  # Noise peak
        self.noise_peak_width = 0.02  # Width of noise peak
        self.white_noise_level = 0.02
        self.noise_peak_amplitude = 0.7  # Height of noise peak

        self.include_ref = False
        self.include_anti_alias = False
        self.include_noise = False

        self.rng = np.random.default_rng(42)
        self.noise_samples = self.rng.standard_normal(self.n_samples // 2)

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

        if self.include_noise:
            f_ref = self.f_noise
        else:
            f_ref = self.f_ref

        f_mark = f_ref + self.frequency_span  # Vector of equal frequencies

        idx = np.abs(self.frequency - f_ref).argmin()
        spectrum_mark = spectrum[idx] * np.ones_like(f_mark)

        return f_mark, spectrum_mark

    def signal_spectrum(self, f):
        """Define continous signal spectrum."""
        if np.isscalar(f):
            f = np.array([f])

        s = np.zeros_like(f)
        n = np.where(abs(f) < self.bandwidth)
        s[n] = np.cos(0.5 * pi * f[n] / self.bandwidth)

        return s

    @property
    def white_noise(self):
        """Return a symmetric noise power spectrum."""
        r = np.abs(self.noise_samples)

        noise = np.zeros(self.n_samples)
        n = len(r)

        noise[:n] = r[::-1]
        noise[-n:] = r

        return self.white_noise_level * noise

    # @property
    # def white_noise(self):
    #     """Define white noise to add to spectrum.

    #     Symmetric around zero frequency
    #     """
    #     rng = np.random.default_rng()

    #     n_positive = int(np.floor(self.n_samples / 2))
    #     r = np.abs(rng.standard_normal(n_positive))

    #     noise = np.zeros(self.n_samples)
    #     noise[:n_positive] = r[::-1]
    #     noise[-n_positive:] = r

    #     return self.white_noise_level * noise

    @property
    def noise_peak(self):
        """Create noise peak, symmetric around zero."""
        f_diff = self.frequency - self.f_noise
        idx = np.abs(f_diff) < self.noise_peak_width

        noise = np.zeros_like(self.frequency)
        noise[idx] += (
            self.noise_peak_amplitude
            / 2
            * (1 + np.cos(pi * f_diff[idx] / self.noise_peak_width))
        )

        # Replace lower half with mirrored copy of upper half
        n_middle = self.n_samples // 2
        noise[:n_middle] = noise[-n_middle:][::-1]

        return noise

    def anti_alias(self, f):
        """Response of perfect anti-aliasing filter.

        Parameters
        ----------
        f : array_like
            Frequency vector, normalised to sample rate
        """
        if np.isscalar(f):
            f = np.array([f])

        return (np.abs(f) <= 0.49).astype(float)

    def spectrum_continuous(self):
        """Spectrum of original, continous signal."""
        s = self.signal_spectrum(self.frequency)
        if self.include_noise:
            s += self.noise_peak
        if self.white_noise_level > 0:
            s += self.white_noise

        return s

    def create_replicated_spectra(self):
        """Create replicated spectra shifted by integer sample rates.

        Returns
        -------
        s_repeated : numpy 2D array
            Matrix of spectra shifted by integer sample rates
        s_filtered  : numpy 1D array
            Original continuouos spectrum after anti-alias filter
        s_continuous : numpy 1D array
            Original continuouos spectrum
        """

        # Continuous signal, with anti-aliasing filter
        s_continuous = self.spectrum_continuous()
        if self.include_anti_alias:
            s_filtered = s_continuous * self.anti_alias(self.frequency)
        else:
            s_filtered = s_continuous

        # Repeated spectrum after sampling
        s_repeated = np.zeros((self.n_replicas, len(s_filtered)))
        for k, f_shift in enumerate(self.frequency_span):
            if f_shift != 0:
                s_repeated[k] = np.interp(
                    self.frequency - f_shift,
                    self.frequency,
                    s_filtered,
                    left=0,
                    right=0,
                )

        s_summed = np.sum(s_repeated, axis=0) + s_filtered

        return s_repeated, s_filtered, s_continuous, s_summed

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
            for f_sn in self.frequency_span:
                ax.axvline(x=f_sn, **LINEFORMATS["marker"])
                ax.axvspan(-0.5, 0.5, color=COLORS["nyquist"])
                ax.set(
                    xlim=(-self.f_max, self.f_max),
                    ylim=(0, 1.7),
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
            "Original spectrum - Continous signal",
            loc="left",
        )
        axes[1].set_title(
            "Replicas of original spectrum",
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

        axes[n_subplots - 1].set(xlabel="Frequency [$f/f_s$]")

        return fig, axes, graphs

    def update_graphs(self):
        """Update values of all graphs."""
        s_repeated, s_filt, s_continuous, s_sum = (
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

        title_widget = widgets.HTML(
            f"<div style='font-weight:bold; font-size:120%;'>{title}</div>"
        )

        empty_widget = widgets.Label(" ")

        # Layouts definitions
        textbox_layout = {
            "layout": widgets.Layout(width="98%"),
            "style": {"description_width": "180px"},
        }

        slider_layout = {
            "continuous_update": True,
            "layout": widgets.Layout(width="98%"),
            "style": {"description_width": "180px"},
        }

        checkbox_layout = {
            "layout": widgets.Layout(width="98%"),
            "style": {"description_width": "30px"},
        }

        # Individual widgets
        bandwidth_widget = widgets.FloatSlider(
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

        marker_widget = widgets.FloatSlider(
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

        include_marker_widget = widgets.Checkbox(
            value=self.include_ref,
            description="Mark",
            **checkbox_layout,
        )
        include_marker_widget.observe(
            self._include_marker_change_callback,
            names="value",
        )

        f_noise_widget = widgets.FloatSlider(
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

        white_noise_widget = widgets.FloatSlider(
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

        include_noise_widget = widgets.Checkbox(
            value=self.include_noise,
            description="Include",
            **checkbox_layout,
        )
        include_noise_widget.observe(
            self._include_noise_change_callback,
            names="value",
        )

        include_anti_alias_widget = widgets.Checkbox(
            value=self.include_anti_alias,
            description="Anti-aliasing filter",
            **checkbox_layout,
        )
        include_anti_alias_widget.observe(
            self._include_anti_alias_change_callback,
            names="value",
        )

        # Arrange in columns and lines
        left_col = widgets.VBox(
            [
                bandwidth_widget,
                white_noise_widget,
                include_anti_alias_widget,
            ],
        )

        right_col = widgets.VBox(
            [
                f_noise_widget,
                marker_widget,
            ]
        )

        checkbox_col = widgets.VBox(
            [
                include_noise_widget,
                include_marker_widget,
            ]
        )

        left_col.layout = widgets.Layout(width="500px")
        right_col.layout = widgets.Layout(width="500px")
        checkbox_col.layout = widgets.Layout(width="500px")

        widget_layout = widgets.HBox(
            [
                left_col,
                right_col,
                checkbox_col,
            ],
            layout=widgets.Layout(
                width="80%",
                display="flex",
                gap="20px",
                align_items="flex-start",
            ),
        )

        return widgets.VBox([title_widget, widget_layout])
