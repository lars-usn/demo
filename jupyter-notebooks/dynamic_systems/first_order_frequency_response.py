import numpy as np
from math import pi
import matplotlib.pyplot as plt
import ipywidgets

COLORS = {
    "response": "C0",
    "fc_marker": "C1",
    "limits": "0.65",
    "ok": "#DCE8D5",
}

LINEFORMATS = {
    "response": {
        "linestyle": "-",
        "linewidth": 1.5,
        "color": COLORS["response"],
    },
    "fc_marker": {
        "linestyle": "--",
        "linewidth": 1.5,
        "color": COLORS["fc_marker"],
    },
    "limits": {
        "linestyle": "-",
        "linewidth": 1.5,
        "color": COLORS["limits"],
    },
}


class FrequencyResponse:
    """Demonstration of first order system frequency response.

    All calculations and plotting routines are contained in this class
    """

    def __init__(self, initialise_graphs=True, create_widgets=False):
        """Initialise system parameters."""
        # Changed during runtime
        self.tau = 0.1  # Time constant

        # Fixed
        self.n_f = 300  # Number of frequency samples
        self.flim = [-1, 3]  # Frequency limits, logarithmic

        self.frequency = np.logspace(min(self.flim), max(self.flim), self.n_f)

        if initialise_graphs:
            self.fig, self.axes, self.graphs = self.initialise_graphs()
            self.update_graphs()

        if create_widgets:
            self.widget_layout = self._create_widgets()

    @property
    def fc(self):
        """Calculate cut-off frequency."""
        return 1 / (2 * pi * self.tau)

    @property
    def H(self):
        """Calculate frequency response."""
        return 1 / (1 + 1j * self.frequency / self.fc)

    @property
    def info_text(self):
        """Create text for information box."""

        return (
            rf"Time constant  $\tau$ = {self.tau:.2g} s "
            "\n"
            rf"Cut-off frequency $f_c = \frac{{1}}{{2\pi\tau}}$ = "
            f"{self.fc:.3g} Hz"
        )

    # --------------------------------------------------------------
    # Graphs
    # --------------------------------------------------------------
    def initialise_graphs(self):
        """Initialise frequency response graphs."""
        figname = "First Order Frequency Response"
        plt.close(figname)
        fig = plt.figure(
            figsize=[12, 6],
            constrained_layout=True,
            num=figname,
        )

        # Define and scale axes
        axes = fig.subplots(2, 1, sharex=True)

        for ax in axes:  # Common for both plots
            ax.set(xlim=(1e-1, 1e3))
            ax.grid(True, which="major", axis="both")
            ax.grid(True, which="minor", axis="x")

        db_min = -24
        axes[0].set(
            ylabel="Magnitude $|H| $[dB]",
            ylim=(db_min, 2),
            yticks=np.arange(db_min, 2, 3),
        )

        phi_min = -90
        axes[1].set(
            ylabel=r"Phase $\angle H(f)$ [°]",
            ylim=(phi_min, 0),
            yticks=np.arange(phi_min, 1, 15),
        )

        # Axis labels
        axes[1].set(xlabel="Frequency [Hz]")

        # Axis markers
        # -3 dB limits
        y_lim = [-3, 0]
        for y in y_lim:
            axes[0].axhline(y=y, **LINEFORMATS["limits"])

        axes[0].axhspan(y_lim[0], y_lim[1], color=COLORS["ok"])

        # -45 degree phase
        axes[1].axhline(y=-45, **LINEFORMATS["limits"])

        graphs = {}
        (graphs["magnitude"],) = axes[0].semilogx(
            [],
            [],
            **LINEFORMATS["response"],
        )
        (graphs["phase"],) = axes[1].semilogx(
            [],
            [],
            **LINEFORMATS["response"],
        )

        graphs["fc_marker"] = [
            ax.axvline(
                x=self.fc,
                **LINEFORMATS["fc_marker"],
            )
            for ax in axes
        ]

        graphs["fc_text"] = axes[0].text(
            self.fc,
            -15,
            f" $f_c$ = {self.fc:.3g} Hz ",
            color=COLORS["fc_marker"],
            clip_on=True,
            va="center",
            ha="left",
        )

        graphs["info_box"] = axes[0].text(
            0.05,
            0.05,
            self.info_text,
            transform=axes[0].transAxes,
            va="bottom",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.6",
                facecolor="#EAF2F8",
                edgecolor="#A9C4D6",
            ),
        )

        return fig, axes, graphs

    def update_graphs(self):
        """Update values of plots."""
        H = self.H

        self.graphs["magnitude"].set_data(
            self.frequency,
            20 * np.log10(np.abs(H)),
        )

        self.graphs["phase"].set_data(
            self.frequency,
            np.degrees(np.angle(H)),
        )

        for g in self.graphs["fc_marker"]:
            g.set_xdata([self.fc, self.fc])

        self.graphs["fc_text"].set_x(self.fc)
        self.graphs["fc_text"].set_text(f" $f_c$ = {self.fc:.3g} Hz ")

        self.graphs["info_box"].set_text(self.info_text)

        self.fig.canvas.draw_idle()

    # --------------------------------------------------------------
    # Widgets and callbacks
    # --------------------------------------------------------------

    # Callbacks
    def _tau_widget_change_callback(self, change):
        """Update initial value from widget."""
        self.tau = change["new"]
        self.update_graphs()

    def _create_widgets(self):
        """Create widgets for interactive operation."""
        title_widget = ipywidgets.Label(
            "First Order System Frequency Response",
            style=dict(font_weight="bold"),
        )

        slider_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="80%"),
            "style": {"description_width": "160px"},
        }

        tau_widget = ipywidgets.FloatLogSlider(
            min=-4,
            max=1,
            value=self.tau,
            step=0.01,
            description="Time constant [s]",
            readout_format=".2g",
            **slider_layout,
        )
        tau_widget.observe(
            self._tau_widget_change_callback,
            names="value",
        )

        return ipywidgets.VBox([title_widget, tau_widget])
