"""Demonstrate Fourier synthesis: Build waveform from cosine-waves."""

# Import libraries

from math import pi
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets

COLORS = {
    "incoming": "C1",
    "marker": "C0",
    "partial": "C0",
    "time_background": "#DCECF5",
    "frequency_background": "#DFF2E3",
    "background": "#E8F3FA",
    "baseline": "0.65",
}

LINEFORMATS = {
    "incoming": {
        "linestyle": "-",
        "linewidth": 1.5,
        "color": COLORS["incoming"],
    },
    "dtft": {
        "linestyle": "-",
        "linewidth": 1.0,
        "color": COLORS["incoming"],
    },
    "marker": {
        "linestyle": "-",
        "linewidth": 1.5,
        "color": COLORS["marker"],
    },
    "bin_marker": {
        "linestyle": ":",
        "linewidth": 1.5,
        "color": COLORS["marker"],
        "alpha": 1.0,
    },
    "partial": {
        "linestyle": "-",
        "linewidth": 0.5,
        "color": COLORS["partial"],
    },
}


class DFTLeakage:
    """Demonstration of Fourier synthesis.

    All calculations and plotting routines are contained in this class
    """

    def __init__(self, initialise_graphs=True, create_widgets=False):
        """Initialise signal."""

        # Fixed
        self.n_samples = 16  # Number of coefficients in DFT
        self.n_curves = self.n_samples // 2 + 1
        self.n = np.arange(self.n_samples)
        self.n_interpolated = np.arange(0, self.n_samples, 1 / 300)

        # Changed during runtime
        self.amplitude = 1.0  # Amplitude
        self.phase = 0  # Phase [radians]
        self.f_in = 2.0  # Incoming frequency [rel DFT bin]
        self.m = 2  # Bin to show
        self.show_dtft = False  # Display DTFT spectrum

        if initialise_graphs:
            self.fig, self.axes, self.graphs = self._initialise_graphs()
            self.update_graphs()

        if create_widgets:
            self.widget_layout = self._create_widgets()

    def s_in(self, n):
        """Create incoming signal as array."""
        s = self.amplitude * np.cos(
            2 * pi * self.f_in * n / self.n_samples + self.phase
        )
        return s

    def partial_waves(self, f, X):
        """Calculate interpolated sinusoids for DFT bins.

        Parameters
        ----------
        f : float
            Frequency cpmponent to show
        X : Numpy 1D array of complex
            DFT of signal
        """
        m = np.arange(self.n_curves)

        xc = np.array(
            [X[k] * np.exp(2j * pi * k * f / self.n_samples) for k in m]
        )

        x = 2 / self.n_samples * np.real(xc)

        x[0] /= 2
        x[-1] /= 2

        return x

    def dft(self):
        """Calculate DFT."""
        n = self.n

        ma = np.arange(self.n_samples)
        X = np.zeros_like(ma, dtype=np.complex64)

        for m in np.arange(self.n_samples):
            e = np.exp(-2j * pi * n * m / self.n_samples)
            X[m] = np.sum(self.s_in(n) * e, axis=0)

        threshold = 1e-4 * np.max(np.abs(X))
        X[np.abs(X) < threshold] = 0

        return X

    def dirichlet(self, x, N):
        """Dirichlet kernel."""
        nr = np.sin(pi * x)
        dr = np.sin(pi * x / N)

        return np.divide(nr, dr, out=np.full_like(nr, N), where=dr != 0)

    def dtft(self):
        """Discrete time Fourier transform (DTFT).

        Using the analytical solution in the frequency domain,
        the  Dirichlet-kernel
        """
        m = self.n_interpolated
        N = self.n_samples

        Xi = [
            np.exp(1j * phase)
            * np.exp(-1j * pi * (N - 1) / N * (m - f))
            * self.dirichlet(f - m, N)
            for f, phase in [
                (self.f_in, self.phase),
                (-self.f_in, -self.phase),
            ]
        ]

        X = self.amplitude / 2 * np.sum(Xi, axis=0)

        return X, m

    # ------------------------------------------------------------
    # Graph display
    # ------------------------------------------------------------
    def _initialise_graphs(self):
        """Initialise graphs for signals and spectra."""

        # Create figure
        figure_name = "DFT Leakage"
        plt.close(figure_name)

        fig, axes = plt.subplot_mosaic(
            [
                ["time", "magnitude"],
                ["time", "phase"],
            ],
            figsize=(12, 6),
            layout="constrained",
            num=figure_name,
        )

        # Configure axes
        axes["time"].set_title("Incoming signal with DFT waves")
        axes["magnitude"].set_title("DFT magnitude")
        axes["phase"].set_title("DFT phase")

        n_range = [-0.5, self.n_samples - 0.5]

        axes["time"].set(
            xlabel="n",
            xlim=n_range,
            ylim=(-1.2, 1.2),
        )

        for ax in (axes["magnitude"], axes["phase"]):
            ax.set(
                xlabel="m",
                xlim=n_range,
            )

        axes["magnitude"].set(
            ylim=(0, self.n_samples / 2 + 1),
        )

        axes["phase"].set(
            ylim=(-180, 180),
            yticks=range(-180, 181, 45),
        )

        axes["magnitude"].set_ylabel("Magnitude")
        axes["phase"].set_ylabel("Phase [deg]")

        # Initialise graphs
        graphs = {}
        (graphs["incoming"],) = axes["time"].plot(
            [],
            [],
            **LINEFORMATS["incoming"],
            label="Incoming signal",
        )

        graphs["partial"] = [
            axes["time"].plot(
                [],
                [],
                **LINEFORMATS["partial"],
            )[0]
            for _ in range(self.n_curves)
        ]

        (graphs["marker"],) = axes["time"].plot(
            [],
            [],
            **LINEFORMATS["marker"],
            label="Selected DFT bin",
        )

        (graphs["dtft_magnitude"],) = axes["magnitude"].plot(
            [],
            [],
            **LINEFORMATS["dtft"],
            label="DTFT spectrum",
        )

        (graphs["dtft_phase"],) = axes["phase"].plot(
            [],
            [],
            **LINEFORMATS["dtft"],
            label="DTFT spectrum",
        )

        graphs["magnitude"] = axes["magnitude"].stem(
            [0],
            [0],
            linefmt=COLORS["partial"],
            basefmt=COLORS["baseline"],
        )

        graphs["phase"] = axes["phase"].stem(
            [0],
            [0],
            linefmt=COLORS["partial"],
            basefmt=COLORS["baseline"],
        )

        graphs["marked_bin"] = [
            ax.axvline(
                x=0,
                **LINEFORMATS["bin_marker"],
            )
            for ax in [axes["magnitude"], axes["phase"]]
        ]

        graphs["dtft_legend"] = axes["magnitude"].legend()
        graphs["dtft_legend"].set_visible(False)

        return fig, axes, graphs

    def update_graphs(self):
        """Update values of continuous plots."""
        # Extend the graphs to several cycles
        # For display only, not used in calculations

        # Time domain
        self.graphs["incoming"].set_data(
            self.n_interpolated,
            self.s_in(self.n_interpolated),
        )

        X = self.dft()
        xp = self.partial_waves(self.n_interpolated, X)

        self.graphs["marker"].set_data(
            self.n_interpolated,
            xp[self.m],
        )

        for graph, y in zip(self.graphs["partial"], xp):
            graph.set_data(
                self.n_interpolated,
                y,
            )

        # Frequency domain
        # DFT bins
        self._display_stem_plot(
            self.graphs["magnitude"],
            y=np.abs(X),
        )

        self._display_stem_plot(
            self.graphs["phase"],
            y=np.degrees(np.angle(X)),
        )

        for line in self.graphs["marked_bin"]:
            line.set_xdata([self.m, self.m])

        # DTFT curve
        self.graphs["dtft_legend"].set_visible(self.show_dtft)
        if self.show_dtft:
            Xi, mi = self.dtft()
            self.graphs["dtft_magnitude"].set_data(
                mi,
                np.abs(Xi),
            )

            self.graphs["dtft_phase"].set_data(
                mi,
                np.degrees(np.angle(Xi)),
            )

        for graph in [
            self.graphs["dtft_magnitude"],
            self.graphs["dtft_phase"],
        ]:
            graph.set_visible(self.show_dtft)

        self.fig.canvas.draw_idle()

    def _display_stem_plot(self, graph, y, x=None, base=0):
        """Update values on a stem-plot.

        Parameters
        ----------
        graph : StemContainer
            Plot values returned from stem-command
        y : 1D array of float
            y-values
        x : 1D array of float
            x-values
        """
        markerline, stemlines, baseline = graph

        if x is None:
            x = np.arange(len(y))

        baseline.set_data(
            [x[0], x[-1]],
            [base, base],
        )

        markerline.set_data(x, y)
        stemlines.set_segments(
            [[[xi, base], [xi, yi]] for xi, yi in zip(x, y)]
        )

    # --------------------------------------------------------------
    # Widgets and callbacks
    # --------------------------------------------------------------
    # Callbacks
    def _selected_coefficient_change_callback(self, change):
        """Update selected DFT coefficient from widget."""
        self.m = change["new"]
        self.update_graphs()

    def _incoming_frequency_change_callback(self, change):
        """Update incoming frequency from widget."""
        self.f_in = change["new"]
        self.update_graphs()

    def _show_dtft_change_callback(self, change):
        """Update DTFT spectrum visibility from widget."""
        self.show_dtft = change["new"]
        self.update_graphs()

    # Interactive widgets
    def _create_widgets(self):
        """Create widgets for interactive operation."""
        # Title
        title = "DFT leakage"
        title_widget = ipywidgets.Label(title, style=dict(font_weight="bold"))

        # Layouts definitions
        slider_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="95%"),
            "style": {"description_width": "160px"},
        }

        text_layout = {
            "continuous_update": False,
            "layout": ipywidgets.Layout(width="95%"),
            "style": {"description_width": "160px"},
        }
        # Individual widgets
        selected_coefficient_widget = ipywidgets.BoundedIntText(
            min=0,
            max=self.n_samples // 2,
            value=self.m,
            description="Selected coefficient  $m$",
            **text_layout,
        )

        incoming_frequency_widget = ipywidgets.FloatSlider(
            min=0,
            max=self.n_samples / 2,
            value=self.f_in,
            step=0.1,
            description="Incoming frequency",
            readout_format=".1f",
            **slider_layout,
        )

        show_dtft_widget = ipywidgets.Checkbox(
            value=self.show_dtft,
            description="Display DTFT spectrum",
        )

        # Observers
        selected_coefficient_widget.observe(
            self._selected_coefficient_change_callback,
            names="value",
        )

        incoming_frequency_widget.observe(
            self._incoming_frequency_change_callback,
            names="value",
        )

        show_dtft_widget.observe(
            self._show_dtft_change_callback,
            names="value",
        )

        # Widget display
        widget_col_1 = ipywidgets.VBox(
            [
                incoming_frequency_widget,
            ],
            layout=ipywidgets.Layout(width="70%"),
        )
        widget_col_2 = ipywidgets.VBox(
            [
                selected_coefficient_widget,
                show_dtft_widget,
            ],
            layout=ipywidgets.Layout(width="25%"),
        )
        widget_line = ipywidgets.HBox(
            [
                widget_col_1,
                widget_col_2,
            ]
        )

        return ipywidgets.VBox(
            [
                title_widget,
                widget_line,
            ]
        )
