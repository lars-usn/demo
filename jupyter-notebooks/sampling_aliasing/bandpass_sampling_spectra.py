"""Illustrate aliasing as repeated spectra in the frequency domain."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import ipywidgets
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


class SampledSpectra:
    """Demonstation of aliasing as overlaping spectra in the frequency domain.

    All calculations and plotting routines are contained in this class
    """

    def __init__(self, initialise_widgets=True):

        # Fixed parameters
        self.f_max = 3.2  # Max. frequency to plot
        self.n_positive_samples = 1000

        self.min_sample_rate = 0.2
        max_replica = int(np.ceil(2 * self.f_max / self.min_sample_rate))
        self.unit_replicas = np.arange(-max_replica, max_replica + 1)
        self.n_replicas = len(self.unit_replicas)

        self.positive_frequency, self.df = np.linspace(
            0,
            self.f_max,
            self.n_positive_samples,
            retstep=True,
        )
        self.frequency = self._mirror_spectrum(
            self.positive_frequency,
            change_sign=True,
        )

        # White noise as fixed ranfdom numberg
        self.rng = np.random.default_rng(42)
        self.positive_noise = self.rng.standard_normal(self.n_positive_samples)

        # Changed during runtime
        self.f_centre = 1.4
        self.bandwidth = 0.10
        self.sample_rate = 2.0
        self.white_noise_level = 0.03
        self.filter = FilterMode.NONE

        # Initialise display
        self.fig, self.axes, self.graphs = self.initialise_graphs()
        if initialise_widgets:
            self.widget_layout = self._create_widgets()

        self.update_graphs()

    def _mirror_spectrum(self, s, change_sign=False):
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

    @property
    def sample_rate_replicas(self):
        """Find frequencies where to repeat spectrum."""
        return self.sample_rate * self.unit_replicas

    @property
    def mask_nyquist(self):
        """Create Boolean mask for spectum inside Nyquist limit."""
        return np.abs(self.frequency) < self.sample_rate / 2

    @property
    def sample_rate_allowed(self):
        """Create list allowed sample rates for selected frequency band."""
        m = np.arange(0, int(np.ceil(self.f_centre / self.bandwidth - 1 / 2)))
        with np.errstate(divide="ignore"):
            fs_min = (2 * self.f_centre + self.bandwidth) / (m + 1)
            fs_max = (2 * self.f_centre - self.bandwidth) / m

        fs_centre = 4 * self.f_centre / (2 * m + 1)
        snr_gain = 10 * np.log10(m + 1)

        return m, [fs_min, fs_max, fs_centre], snr_gain

    def textbox_allowed(self):
        """Create text-box of allowed frequencies."""
        m, fs, d_snr = self.sample_rate_allowed

        f_header = [
            "m",
            r"$\frac{2f_c+B}{m+1}$",
            r"$\frac{2f_c-B}{m}$",
            r"$\frac{4f_c}{2m+1}$",
            r"$D_{SNR}$ [dB]",
        ]
        f_text = (
            f"{f_header[0]:7} "
            f"{f_header[1]:24} "
            f"{f_header[2]:24} "
            f"{f_header[3]:24} "
            f"{f_header[4]:2} \n"
        )
        for mk, k in enumerate(m):
            f_text += (
                f"{mk:3} {fs[0][k]:10.2f} {fs[1][k]:10.2f} "
                f"{fs[2][k]:10.2f}  {d_snr[k]:10.1f}  \n"
            )

        f_text += "\n"
        f_text += f"     $f_s > 2B $= {2*self.bandwidth:.2f}"

        return f_text

    def anti_alias(self, f):
        """Return frequency response of selected idealized filter."""
        f_abs = np.abs(np.asarray(f))

        f_low = self.f_centre - self.bandwidth / 2
        f_high = self.f_centre + self.bandwidth / 2

        if self.filter == FilterMode.ANTI_ALIAS:
            return (f_abs <= f_high).astype(float)

        if self.filter == FilterMode.BANDPASS:
            return ((f_abs >= f_low) & (f_abs <= f_high)).astype(float)

        return np.ones_like(f_abs, dtype=float)

    # --------------------------------------------------------------
    # Define signals and noise
    # --------------------------------------------------------------
    @property
    def signal_spectrum(self):
        """Spectrum of continous signal."""
        f = self.positive_frequency
        mask = abs(f - self.f_centre) < self.bandwidth / 2
        f_diff = f[mask] - self.f_centre

        s = np.zeros_like(f)
        s[mask] = 0.5 + 0.25 * f_diff / self.bandwidth

        s = self._mirror_spectrum(s)
        s += self.white_noise

        return s

    @property
    def white_noise(self):
        """Define white noise to add to spectrum."""
        return self.white_noise_level * self._mirror_spectrum(
            self.positive_noise
        )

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
        # Continuous signal, anti-aliasing filtered
        s_continuous = self.signal_spectrum
        s_filtered = s_continuous * self.anti_alias(self.frequency)

        # Repeated spectrum after sampling
        replicas = self.sample_rate_replicas
        s_repeated = np.zeros((len(replicas), len(s_filtered)))
        n_spectrum = len(s_filtered)

        for k, f_shift in enumerate(replicas):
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
        # Define figure
        fig = plt.figure(
            figsize=[12, 6],
            constrained_layout=True,
            num="Sampling - Repeated Spectra",
        )

        n_subplots = 3
        gs = GridSpec(n_subplots, 4, figure=fig)
        axes = [fig.add_subplot(gs[k, 0:-1]) for k in range(n_subplots)]
        graphs = {}

        for ax in axes:
            ax.set(
                xlim=(-self.f_max, self.f_max),
                ylim=(0, 2.0),
            )
            ax.axvline(x=0, **LINEFORMATS["gridline"])

        # Axis for textbox
        ax_text = fig.add_subplot(gs[:-1, -1])
        ax_text.set_axis_off()

        graphs["text"] = ax_text.text(
            0.05,
            0.95,
            "Sample rate table",
            transform=ax_text.transAxes,
            verticalalignment="top",
            horizontalalignment="left",
            bbox=dict(
                boxstyle="round,pad=0.6",
                facecolor=(0.95, 0.95, 0.95, 1.0),
                edgecolor="lightgray",
            ),
        )

        # Markers
        graphs["nyquist"] = [
            ax.axvspan(
                -self.sample_rate / 2,
                self.sample_rate / 2,
                color=COLORS["nyquist"],
            )
            for ax in axes
        ]

        graphs["span_labels"] = [
            axes[0].text(
                0, 0, "Span", ha="center", va="bottom", color=COLORS["marker"]
            )
            for _ in range(2)
        ]

        graphs["span_markers"] = [
            axes[0].plot([], [], **LINEFORMATS["marker"])[0] for k in range(2)
        ]

        graphs["band_limits"] = [
            axes[0].axvline(x=0, **LINEFORMATS["marker"]) for k in range(4)
        ]

        multipliers = np.arange(1, 10)
        multipliers = np.concatenate([-multipliers, multipliers])
        graphs["sample_rate"] = [
            [
                (
                    k,
                    ax.axvline(
                        x=k * self.sample_rate,
                        **LINEFORMATS["sample_rate"],
                    ),
                )
                for k in multipliers
            ]
            for ax in [axes[0], axes[1]]
        ]

        # Plots
        graphs["continuous"] = (
            axes[0].plot([], [], **LINEFORMATS["continuous"])[0],
            axes[1].plot([], [], **LINEFORMATS["continuous"])[0],
        )

        graphs["repeated"] = [
            axes[1].plot([], [], **LINEFORMATS["alias"])[0]
            for _ in range(self.n_replicas)
        ]

        (graphs["sampled"],) = axes[2].plot(
            [], [], **LINEFORMATS["continuous"]
        )

        # Scale and mark axes
        for ax in axes:
            ax.set(
                xlim=(-self.f_max, self.f_max),
                ylim=(0, 2.0),
            )

        titles = [
            "Physical Signal - Continous",
            "Continous Signal Spectrum Repeated at Sample Rate Intervals",
            "Interpretation: Spectrum Inside Nyquist Limits",
        ]

        for ax, title in zip(axes, titles):
            ax.set_title(title, loc="left")

        axes[-1].set(xlabel="Frequency")

        return fig, axes, graphs

    def update_graphs(self):
        """Update values of all graphs."""

        s_continuous, s_filtered, s_repeated, s_sum = (
            self.create_replicated_spectra()
        )

        # Update Nyquist limits
        for g in self.graphs["nyquist"]:
            g.set_x(-self.sample_rate / 2)
            g.set_width(self.sample_rate)

        for axis_lines in self.graphs["sample_rate"]:
            for k, line in axis_lines:
                line.set_xdata([k * self.sample_rate])

        # Update frequency span markers
        span_xs = self.f_centre + np.array(
            [-self.bandwidth / 2, self.bandwidth / 2]
        )
        span_ys = [1.0, 1.5]
        span_labels = [
            f"$2f_c - B$={2*span_xs[0]:.2f}",
            f"$2f_c + B$={2*span_xs[1]:.2f}",
        ]

        for g, txt, x, y, label in zip(
            self.graphs["span_markers"],
            self.graphs["span_labels"],
            span_xs,
            span_ys,
            span_labels,
        ):
            g.set_data([-x, x], [y, y])
            txt.set_position((0, y))
            txt.set_text(label)

        x_values = np.concatenate([span_xs, -span_xs])
        for line, x in zip(self.graphs["band_limits"], x_values):
            line.set_xdata([x])

        # Spectrum plots
        for g in self.graphs["continuous"]:
            g.set_data(self.frequency, s_filtered)

        for graph, spectrum in zip(self.graphs["repeated"], s_repeated):
            graph.set_data(self.frequency, spectrum)

        self.graphs["sampled"].set_data(
            self.frequency[self.mask_nyquist],
            s_sum[self.mask_nyquist],
        )

        # Update text-box with allowed sample rates
        self.graphs["text"].set_text(self.textbox_allowed())

        self.fig.canvas.draw_idle()

    # --------------------------------------------------------------
    # Widgets and callbacks
    # --------------------------------------------------------------

    # Callbacks
    def _centre_frequency_change_callback(self, change):
        """Update centre frequency from widget."""
        self.f_centre = change["new"]
        self.update_graphs()

    def _bandwidth_change_callback(self, change):
        """Update bandwidth from widget."""
        self.bandwidth = change["new"]
        self.update_graphs()

    def _sample_rate_change_callback(self, change):
        """Update sample rate from widget."""
        self.sample_rate = change["new"]
        self.update_graphs()

    def _white_noise_change_callback(self, change):
        """Update white noise level from widget."""
        self.white_noise_level = change["new"]
        self.update_graphs()

    def _filter_change_callback(self, change):
        """Update filter mode from widget."""
        self.filter = change["new"]
        self.update_graphs()

    # Interactive widgets
    def _create_widgets(self):
        """Create widgets for interactive operation."""

        # Title
        title = (
            "Sampling - Repeated Spectra. Ref. Figs. 2-6, 2-7 and 2-8 "
            'in Lyons, "Understanding Digital Signal Processing", '
            "3rd ed. (2011)"
        )
        title_widget = ipywidgets.Label(title, style=dict(font_weight="bold"))

        # Layout definitions

        slider_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="98%"),
            "style": {"description_width": "120px"},
        }

        dropdown_layout = {
            "layout": ipywidgets.Layout(width="90%"),
            "style": {"description_width": "40px"},
        }

        # Individual widgets
        centre_frequency_widget = ipywidgets.FloatSlider(
            min=0.0,
            max=3.0,
            value=self.f_centre,
            step=0.1,
            description="Centre frequency",
            readout_format=".1f",
            **slider_layout,
        )
        centre_frequency_widget.observe(
            self._centre_frequency_change_callback,
            names="value",
        )

        bandwidth_widget = ipywidgets.FloatSlider(
            min=0.01,
            max=1.0,
            value=self.bandwidth,
            step=0.01,
            description="Bandwidth",
            readout_format=".2f",
            **slider_layout,
        )
        bandwidth_widget.observe(
            self._bandwidth_change_callback,
            names="value",
        )

        sample_rate_widget = ipywidgets.FloatSlider(
            min=self.min_sample_rate,
            max=3.0,
            value=self.sample_rate,
            step=0.01,
            description="Sample rate",
            readout_format=".2f",
            **slider_layout,
        )
        sample_rate_widget.observe(
            self._sample_rate_change_callback,
            names="value",
        )

        white_noise_widget = ipywidgets.FloatSlider(
            min=0.0,
            max=0.2,
            value=self.white_noise_level,
            step=0.01,
            description="White noise level",
            readout_format=".2f",
            **slider_layout,
        )
        white_noise_widget.observe(
            self._white_noise_change_callback,
            names="value",
        )

        filter_widget = ipywidgets.Dropdown(
            options=[
                ("None", FilterMode.NONE),
                ("Lowpass", FilterMode.LOWPASS),
                ("Bandpass", FilterMode.BANDPASS),
            ],
            value=self.filter,
            description="Filter",
            **dropdown_layout,
        )
        filter_widget.observe(
            self._filter_change_callback,
            names="value",
        )

        # Arrange in columns and lines
        widget_col_1 = ipywidgets.VBox(
            [
                centre_frequency_widget,
                bandwidth_widget,
            ],
            layout=ipywidgets.Layout(width="90%"),
        )
        widget_col_2 = ipywidgets.VBox(
            [
                sample_rate_widget,
                white_noise_widget,
            ],
            layout=ipywidgets.Layout(width="90%"),
        )
        dropdown_col = ipywidgets.VBox(
            [
                filter_widget,
            ]
        )

        widget_col_1.layout = ipywidgets.Layout(width="42%")
        widget_col_2.layout = ipywidgets.Layout(width="42%")
        dropdown_col.layout = ipywidgets.Layout(width="12%")

        widget_layout = ipywidgets.HBox(
            [widget_col_1, widget_col_2, dropdown_col],
            layout=ipywidgets.Layout(
                width="95%",
                display="flex",
                gap="20px",
                align_items="flex-start",
            ),
        )
        return ipywidgets.VBox([title_widget, widget_layout])
