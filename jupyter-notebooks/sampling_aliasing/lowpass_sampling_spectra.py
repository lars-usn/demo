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

    def __init__(self, initialise_graphs=True, initialise_widgets=True):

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
        self.idx_nyquist = np.where(abs(self.frequency) < 0.5)

        # Changed during runtime
        self.bandwidth = 0.40  # Relative bandwidth
        self.f_ref = 0.25  # Reference fraquency, for marker
        self.f_noise = 1.2  # Noise peak
        self.df_noise = 0.10  # Width of noise peak
        self.white_noise_level = 0.02
        self.n_max = 0.7  # Height of noise peak

        self.include_ref = False
        self.include_anti_alias = False
        self.include_noise = False

        # Initialise display
        if initialise_graphs:
            self.fig, self.axes, self.graphs = self.initialise_graphs()
        if initialise_widgets:
            self.widget_layout = self._create_widgets()
        self.update_graphs()

    def f_marker(self, spectrum):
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

    def signal(self, f):
        """Define continous signal spectrum."""
        if np.isscalar(f):
            f = np.array([f])

        s = np.zeros_like(f)
        n = np.where(abs(f) < self.bandwidth)
        s[n] = np.cos(0.5 * pi * f[n] / self.bandwidth)

        return s

    @property
    def white_noise(self):
        """Define white noise to add to spectrum.

        Symmetric around zero frequency
        """
        rng = np.random.default_rng()

        n_positive = int(np.floor(self.n_samples / 2))
        r = np.abs(rng.standard_normal(n_positive))

        noise = np.zeros(self.n_samples)
        noise[:n_positive] = r[::-1]
        noise[-n_positive:] = r

        return self.white_noise_level * noise

    @property
    def noise_peak(self):
        """Define noise peak."""

        f_diff = self.frequency - self.f_noise
        n_positive = int(np.floor(self.n_samples / 2))
        f_diff = f_diff[n_positive:]
        print(f_diff)
        idx = np.abs(f_diff) < self.df_noise

        noise_pos = np.zeros_like(self.frequency)
        noise_pos[idx] += (
            self.n_max / 2 * (1 + np.sin(pi * f_diff[idx] / self.df_noise))
        )

        idx_positive = int(np.floor(self.n_samples / 2))
        noise = np.zeros_like(self.frequency)

        print(len(noise))
        print(len(noise_pos))

        print(len(noise[:idx_positive]))
        print(len(noise[-idx_positive:]))

        noise[:idx_positive] = noise_pos
        noise[-idx_positive:] = noise_pos[::-1]

        return noise

        # @property
        # def noise_peak(self):
        #     """Define noise peak.

        #     Symmetric around zero frequency
        #     """
        #     idx_f0 = np.abs(self.frequency).argmin()  # Index of f=0
        #     idx_range = np.where(
        #         abs(self.frequency - self.f_noise) < self.df_noise
        #     )
        #     noise = np.zeros_like(self.frequency)

        #     # Create cosine-shaped peak around noise frequency
        #     f_diff = self.frequency[idx_range] - self.f_noise
        #     noise[idx_range] = (
        #         self.n_max / 2 * (np.cos(pi / self.df_noise * f_diff) + 1)
        #     )

        # Add mirrored copy at negative frequencies
        noise[2 * idx_f0 - idx_range] = np.flip(noise[idx_range])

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
        s = self.signal(self.frequency)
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
        idx_s = 1 / self.df  # Index of sample rate

        n_spectrum = len(s_continuous)
        idx_shifts = np.rint(idx_s * self.frequency_span).astype(int)
        for k, idx_shift in enumerate(idx_shifts):

            if 0 < idx_shift < n_spectrum:
                s_repeated[k, idx_shift:] = s_filtered[:-idx_shift]

            elif -n_spectrum < idx_shift < 0:
                s_repeated[k, :idx_shift] = s_filtered[-idx_shift:]

        s_summed = np.sum(s_repeated, axis=0) + s_filtered

        return s_repeated, s_filtered, s_continuous, s_summed

    # ------------------------------------------------------------
    # Graph display
    # ------------------------------------------------------------
    def initialise_graphs(self):
        """Initialise graphs for spectra."""
        plt.close("all")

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

        axes[0].set_title("Original spectrum - Continous signal")
        axes[1].set_title("Replicas of original spectrum")
        axes[2].set_title("Spectrum after sampling")
        axes[3].set_title("Interpretation: Spectrum inside Nyquist limits")

        axes[n_subplots - 1].set(xlabel="Frequency [$f/f_s$]")

        return fig, axes, graphs

    def update_graphs(self):
        """Update values of all graphs."""
        s_rep, s_filt, s_0, s_sum = self.create_replicated_spectra()

        self.graphs["original"].set_data(self.frequency, s_0)

        f_marks, spectrum_marks = self.f_marker(s_0)
        self.graphs["reference"].set_data(f_marks, spectrum_marks)

        for g in self.graphs["filtered"]:
            g.set_data(self.frequency, s_filt)

        for graph, spectrum in zip(self.graphs["repeated"], s_rep):
            graph.set_data(self.frequency, spectrum)

        self.graphs["summed"].set_data(self.frequency, s_sum)

        self.graphs["sampled"].set_data(
            self.frequency[self.idx_nyquist],
            s_sum[self.idx_nyquist],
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
        title = "Sampling - Repeated Spectra. Ref. Figs. 2-4 and 2-5 in Lyons,"
        ' "Understanding Digital Signal Processing", 3rd ed. (2011)'

        title_widget = widgets.Label(title, style=dict(font_weight="bold"))
        empty_widget = widgets.Label(" ")

        # Layouts definitions
        text_layout = {
            "continuous_update": False,
            "layout": widgets.Layout(width="100%"),
            "style": {"description_width": "70%"},
        }

        checkbox_layout = {"layout": widgets.Layout(width="95%")}

        # slider_layout = {
        #     'continuous_update': True,
        #     'layout': widgets.Layout(width='60%'),
        #     'style': {'description_width': '30%'}}

        # Individual widgets
        bandwidth_widget = widgets.BoundedFloatText(
            min=0.0,
            max=1.0,
            value=self.bandwidth,
            step=0.05,
            description="Bandwidth rel. sample rate",
            readout_format=".2f",
            **text_layout,
        )
        bandwidth_widget.observe(
            self._bandwidth_change_callback,
            names="value",
        )

        marker_widget = widgets.BoundedFloatText(
            min=-2.5,
            max=2.5,
            value=self.f_ref,
            step=0.05,
            description="Reference frequency",
            readout_format=".2f",
            **text_layout,
        )
        marker_widget.observe(
            self._marker_change_callback,
            names="value",
        )

        include_marker_widget = widgets.Checkbox(
            value=self.include_ref,
            description="Include frequency marker",
            **checkbox_layout,
        )
        include_marker_widget.observe(
            self._include_marker_change_callback,
            names="value",
        )

        f_noise_widget = widgets.BoundedFloatText(
            min=0,
            max=5.0,
            value=self.f_noise,
            step=0.05,
            description="Noise peak frequency",
            readout_format=".2f",
            **text_layout,
        )
        f_noise_widget.observe(
            self._f_noise_change_callback,
            names="value",
        )

        white_noise_widget = widgets.BoundedFloatText(
            min=0.0,
            max=0.2,
            value=self.white_noise_level,
            step=0.01,
            description="White noise level",
            readout_format=".3f",
            **text_layout,
        )
        white_noise_widget.observe(
            self._white_noise_change_callback,
            names="value",
        )

        include_noise_widget = widgets.Checkbox(
            value=self.include_noise,
            description="Include noise peak",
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
        widget_items = [
            bandwidth_widget,
            include_anti_alias_widget,
            white_noise_widget,
            empty_widget,
            marker_widget,
            include_marker_widget,
            f_noise_widget,
            include_noise_widget,
        ]

        widget_layout = widgets.GridBox(
            widget_items,
            layout=widgets.Layout(grid_template_columns="repeat(2, 25em)"),
        )

        return widget_layout
