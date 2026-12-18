"""Demonstrate Fourier synthesis: Build waveform from cosine-waves."""

# Import libraries

from math import pi
import numpy as np
from scipy.fft import fft, fftshift, fftfreq
from scipy.signal import square, sawtooth
import matplotlib.pyplot as plt
import ipywidgets
from enum import Enum

N_COLORS = 10
COLORS = {
    "original": "C0",
    "partial": [f"C{k}" for k in range(N_COLORS)],
    "time_background": "#DCECF5",
    "frequency_background": "#DFF2E3",
    "background": "#E8F3FA",
    "baseline": "0.65",
}

MAX_COEFF = 20


class Waveforms(Enum):
    SQUARE = 0
    TRIANGLE = 1
    SAWTOOTH = 2
    COSINE = 3


class FourierSynthesis:
    """Demonstation of Fourier synthesis.

    All calculations and plotting routines are contained in this class
    """

    def __init__(self, initialise_graphs=True, create_widgets=False):
        """Initialise signal."""

        if create_widgets and not initialise_graphs:
            raise ValueError("Widgets require initialised graphs.")

        # Fixed parameters
        self.n_samples = 1024
        self.display_cycles = 3
        self.t = np.linspace(0, 2 * pi, self.n_samples, endpoint=False)
        self.f = fftshift(fftfreq(self.n_samples, 1 / self.n_samples))

        # Changed during runtime
        self.waveform = Waveforms.SQUARE
        self.phase = 0  # Phase [degrees]
        self.offset = 0  # DC offset
        self.duty_cycle = 50  # Waveform duty cycle [%]
        self.max_coeff = 4  # Number of coefficients to show

        # Initialise display
        if initialise_graphs:
            self.fig, self.axes, self.graphs = self._initialise_graphs()
            self.update_graphs()

        if create_widgets:
            self.widget_layout = self._create_widgets()

    def signal(self):
        """Create signal array."""
        phi = np.radians(self.phase)
        if self.waveform == Waveforms.SQUARE:
            s = square(self.t + phi, duty=self.duty_cycle / 100)
        elif self.waveform == Waveforms.TRIANGLE:
            s = sawtooth(self.t + pi / 2 + phi, width=0.5)
        elif self.waveform == Waveforms.SAWTOOTH:
            s = sawtooth(self.t + phi)
        elif self.waveform == Waveforms.COSINE:
            s = np.cos(self.t + phi)
        else:
            print("Unknown waveform")
            s = np.zeros_like(self.t)

        return s + self.offset

    def fourier_coefficients(self):
        """Fourier coefficients."""
        a = fft(self.signal()) / self.n_samples  # Fourier coefficients, scaled
        a = fftshift(a)

        a[np.abs(a) < 1e-3] = 0  # Set very small coefficients to zero

        return a

    def partial_waves(self):
        """Calculate individual harmonic waves for the signal, and their sum.

        Returns
        -------
        sp : ndarray, shape (n_coeff + 1, n_samples)
            Individual harmonic components, including DC.
        ss : ndarray, shape (n_samples,)
            Signal reconstructed from the selected harmonics.
        """
        k_max = self.max_coeff + 1
        a = self.fourier_coefficients()
        sp = np.zeros((k_max, self.n_samples))

        for k in range(k_max):
            idx = np.flatnonzero(np.abs(self.f) == k)

            # Sum positive and negative frequency components
            x = np.sum(
                a[idx] * np.exp(1j * self.f[idx] * self.t[:, None]),
                axis=1,
            )

            sp[k] = x.real

        ss = sp.sum(axis=0)

        return sp, ss

    # ------------------------------------------------------------
    # Graph display
    # ------------------------------------------------------------
    def _display_stem_plot(self, graph, x, y, base=0):
        """Update values on a stem-plot.

        Parameters
        ----------
        graph : StemContainer
            Plot values returned from stem-command
        x : 1D array of float
            x-values
        y : 1D array of float
            y-values
        """
        markerline, stemlines, baseline = graph

        baseline.set_data(
            [x[0], x[-1]],
            [base, base],
        )

        markerline.set_data(x, y)
        stemlines.set_segments(
            [[[xi, base], [xi, yi]] for xi, yi in zip(x, y)]
        )

    def _extend_signal(self, s):
        """Extend signal to several cycles for display."""
        return np.tile(s, self.display_cycles)

    def update_graphs(self):
        """Update values of continuous plots."""
        # Extend the graphs to several cycles
        # For display only, not used in calculations

        s = self._extend_signal(self.signal())
        t = np.arange(len(s)) / self.n_samples

        self.graphs["original"].set_data(t, s)

        s_partial, s_summed = self.partial_waves()

        for g in self.graphs["partial"]:
            g.set_data([], [])

        for g, sp in zip(self.graphs["partial"], s_partial):
            g.set_data(t, self._extend_signal(sp))

        self.graphs["summed"].set_data(t, self._extend_signal(s_summed))

        a = self.fourier_coefficients()
        kp = abs(self.f) < self.max_coeff + 1

        self._display_stem_plot(
            self.graphs["magnitude"], self.f[kp], np.abs(a[kp])
        )

        self._display_stem_plot(
            self.graphs["phase"], self.f[kp], np.angle(a[kp]) / pi
        )

    def _initialise_graphs(self):
        """Initialise graphs for signals and spectra."""

        # Define figure and axes
        figure_name = "Fourier Synthesis"
        plt.close(figure_name)

        fig, axes = plt.subplot_mosaic(
            [
                ["original", "magnitude"],
                ["original", "magnitude"],
                ["partial", "magnitude"],
                ["partial", "phase"],
                ["summed", "phase"],
                ["summed", "phase"],
            ],
            figsize=(12, 6),
            layout="constrained",
            num=figure_name,
        )

        print(axes)
        # Scales and labels
        axes["original"].set_title("Original signal")
        axes["partial"].set_title("Harmonic components")
        axes["summed"].set_title("Reconstructed signal")
        axes["magnitude"].set_title("Magnitude")
        axes["phase"].set_title(r"Phase [$\pi$ radians]")

        s_max = 1.5

        for name, ax in axes.items():
            if name in ("original", "partial", "summed"):
                ax.set(
                    xlim=(0, self.display_cycles),
                    ylim=(-s_max, s_max),
                    facecolor=COLORS["time_background"],
                )
                ax.grid(True, color="white", linewidth=1.0)
            else:
                ax.set(
                    xlim=(-MAX_COEFF, MAX_COEFF),
                    facecolor=COLORS["frequency_background"],
                )
                ax.axvline(x=0, color=COLORS["baseline"])
                ax.grid(True, color="white", linewidth=1.0)

            ax.axhline(y=0, color=COLORS["baseline"])

        axes["magnitude"].set_ylim(0, s_max / 2)
        axes["phase"].set_ylim(-1.1, 1.1)

        # Define empty graphs
        graphs = {}

        (graphs["original"],) = axes["original"].plot(
            [], [], color=COLORS["original"]
        )

        graphs["partial"] = [
            axes["partial"].plot(
                [],
                [],
                linestyle="-",
                color=COLORS["partial"][k % N_COLORS],
            )[0]
            for k in range(MAX_COEFF + 1)
        ]

        (graphs["summed"],) = axes["summed"].plot(
            [], [], color=COLORS["original"]
        )

        graphs["magnitude"] = axes["magnitude"].stem(
            [0],
            [0],
            linefmt=COLORS["original"],
            basefmt=COLORS["baseline"],
        )

        graphs["phase"] = axes["phase"].stem(
            [0],
            [0],
            linefmt=COLORS["original"],
            basefmt=COLORS["baseline"],
        )

        return fig, axes, graphs

    # --------------------------------------------------------------
    # Widgets and callbacks
    # --------------------------------------------------------------

    # Callbacks
    def _phase_callback(self, change):
        """Update phase from widget."""
        self.phase = change["new"]
        self.update_graphs()

    def _offset_callback(self, change):
        """Update DC offset from widget."""
        self.offset = change["new"]
        self.update_graphs()

    def _n_coeff_callback(self, change):
        """Update number of Fourier coefficients from widget."""
        self.max_coeff = change["new"]
        self.update_graphs()

    def _duty_cycle_callback(self, change):
        """Update duty cycle from widget."""
        self.duty_cycle = change["new"]
        self.update_graphs()

    def _waveform_callback(self, change):
        """Update waveform type from widget."""
        self.waveform = change["new"]
        self.update_graphs()

    # Interactive widgets
    def _create_widgets(self):
        """Create widgets for interactive operation."""
        # Title
        title = "Fourier Synthesis"
        title_widget = ipywidgets.Label(title, style=dict(font_weight="bold"))

        # Layouts definitions
        text_layout = {
            "continuous_update": False,
            "layout": ipywidgets.Layout(width="70%"),
            "style": {"description_width": "120px"},
        }

        dropdown_layout = {
            "layout": ipywidgets.Layout(width="70%"),
            "style": {"description_width": "120px"},
        }

        slider_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="80%"),
            "style": {"description_width": "120px"},
        }

        phase_widget = ipywidgets.BoundedFloatText(
            min=-360.0,
            max=360.0,
            value=self.phase,
            step=5,
            description="Phase [deg]",
            readout_format=".0f",
            **text_layout,
        )
        phase_widget.observe(
            self._phase_callback,
            names="value",
        )

        offset_widget = ipywidgets.BoundedFloatText(
            min=-1.0,
            max=1.0,
            value=self.offset,
            step=0.1,
            description="DC offset",
            readout_format=".2f",
            **text_layout,
        )
        offset_widget.observe(
            self._offset_callback,
            names="value",
        )

        n_coeff_widget = ipywidgets.IntSlider(
            min=0,
            max=MAX_COEFF,
            value=self.max_coeff,
            step=1,
            description="No. of coefficients",
            **slider_layout,
        )
        n_coeff_widget.observe(
            self._n_coeff_callback,
            names="value",
        )

        duty_cycle_widget = ipywidgets.BoundedFloatText(
            min=5,
            max=95,
            value=self.duty_cycle,
            step=5,
            description="Duty cycle [%]",
            readout_format=".0f",
            **text_layout,
        )
        duty_cycle_widget.observe(
            self._duty_cycle_callback,
            names="value",
        )

        waveform_widget = ipywidgets.Dropdown(
            options=[
                ("Square", Waveforms.SQUARE),
                ("Triangle", Waveforms.TRIANGLE),
                ("Sawtooth", Waveforms.SAWTOOTH),
                ("Cosine", Waveforms.COSINE),
            ],
            description="Shape",
            **dropdown_layout,
        )
        waveform_widget.observe(
            self._waveform_callback,
            names="value",
        )

        # Arrange in columns and lines
        widget_col_1 = ipywidgets.VBox(
            [
                waveform_widget,
                duty_cycle_widget,
                phase_widget,
                offset_widget,
            ],
            layout=ipywidgets.Layout(width="40%"),
        )

        widget_layout = ipywidgets.HBox(
            [widget_col_1, n_coeff_widget],
            layout=ipywidgets.Layout(
                width="60%",
                display="flex",
                gap="20px",
                align_items="flex-start",
            ),
        )

        return ipywidgets.VBox([title_widget, widget_layout])
