# -*- coding: utf-8 -*-
"""
Created on Tue Dec 30 09:52:32 2025

@author: larsh
"""

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets

COLORS = {
    "response": "C0",
    "f0_marker": "C1",
    "limits": "0.65",
    "ok": "#DCE8D5",
}

LINEFORMATS = {
    "response": {
        "linestyle": "-",
        "linewidth": 1.5,
        "color": COLORS["response"],
    },
    "f0_marker": {
        "linestyle": "--",
        "linewidth": 1.5,
        "color": COLORS["f0_marker"],
    },
    "limits": {
        "linestyle": "-",
        "linewidth": 2.0,
        "color": COLORS["limits"],
    },
}

CRITICAL_TEXT = ["Overcritical", "Undercritical"]
CRITICAL_COLOR = ["#753B50", "#175A70"]


class FrequencyResponse:
    """Demonstation of second order system frequency response.

    All calculations and plotting routines are contained in this class
    """

    def __init__(self, initialise_graphs=True, create_widgets=False):
        """Initialise system parameters."""

        # Changed during runtime
        self.f0 = 1.0  # Undamped natural frequency
        self.zeta = 0.5  # Damping ratio

        # Normally fixed
        self.n_f = 1000  # Number of points in frequency vectors
        self.flim = [-1.5, 1.5]  # Frequency limits, logarithmic
        self.frequency = np.logspace(*self.flim, self.n_f)

        if initialise_graphs:
            self.fig, self.ax, self.graphs = self.initialise_graphs()
            self.update_graphs()

        if create_widgets:
            self.widget_layout = self._create_widgets()

    @property
    def undercritical(self):
        """Determine whether damping is under- or overcritical."""
        return self.zeta < 1

    @property
    def H(self):
        """Calculate frequency response."""
        return 1 / (
            1
            - (self.frequency / self.f0) ** 2
            + 2j * self.zeta * self.frequency / self.f0
        )

    # --------------------------------------------------------------
    # Graphs
    # --------------------------------------------------------------
    def initialise_graphs(self):
        """Initialise frequency response graphs."""
        figname = "Second Order Frequency Response"
        plt.close(figname)
        fig = plt.figure(
            figsize=[12, 6],
            constrained_layout=True,
            num=figname,
        )

        # Define and scale axes
        axes = fig.subplots(2, 1, sharex=True)

        for ax in axes:  # Common for both plots
            ax.set(xlim=10 ** np.asarray(self.flim))
            ax.grid(True, which="major", axis="both")
            ax.grid(True, which="minor", axis="x")

        db_min = -24
        db_max = 20
        axes[0].set(
            ylabel="Magnitude $|H| $[dB]",
            ylim=(db_min, db_max),
            yticks=np.arange(db_min, db_max + 1, 6),
        )

        phi_min = -180
        axes[1].set(
            ylabel=r"Phase $\angle H(f)$ [°]",
            ylim=(phi_min, 0),
            yticks=np.arange(phi_min, 1, 30),
        )

        # Axis labels
        axes[1].set(xlabel="Frequency [Hz]")

        # Axis markers
        # 3 dB limits
        y_lim = [-3, 3]
        for y in y_lim:
            axes[0].axhline(y=y, **LINEFORMATS["limits"])

        axes[0].axhspan(y_lim[0], y_lim[1], color=COLORS["ok"])

        # -90 degree phase
        axes[1].axhline(y=-90, **LINEFORMATS["limits"])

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

        graphs["f0_marker"] = [
            ax.axvline(
                x=self.f0,
                **LINEFORMATS["f0_marker"],
            )
            for ax in axes
        ]

        graphs["f0_text"] = axes[0].text(
            self.f0,
            -15,
            f" $f_0$ = {self.f0:.3g} Hz ",
            color=COLORS["f0_marker"],
            clip_on=True,
            va="center",
            ha="left",
        )

        is_undercritical = int(self.undercritical)
        ax = axes[0]
        graphs["critical"] = ax.text(
            0.95,
            0.05,
            CRITICAL_TEXT[is_undercritical],
            transform=ax.transAxes,
            color="white",
            ha="right",
            va="bottom",
            bbox=dict(
                facecolor=CRITICAL_COLOR[is_undercritical],
                edgecolor="none",
                boxstyle="round,pad=0.4",
            ),
        )
        return fig, axes, graphs

    def update_graphs(self):
        """Update values of plots."""
        H = self.H
        magnitude = 20 * np.log10(np.abs(H))
        phase = np.degrees(np.angle(H))

        self.graphs["magnitude"].set_data(
            self.frequency,
            magnitude,
        )

        self.graphs["phase"].set_data(
            self.frequency,
            phase,
        )

        for g in self.graphs["f0_marker"]:
            g.set_xdata([self.f0, self.f0])

        self.graphs["f0_text"].set_x(self.f0)
        self.graphs["f0_text"].set_text(f" $f_0$ = {self.f0:.3g} Hz ")

        is_undercritical = int(self.undercritical)
        self.graphs["critical"].set_text(CRITICAL_TEXT[is_undercritical])
        self.graphs["critical"].get_bbox_patch().set_facecolor(
            CRITICAL_COLOR[is_undercritical]
        )

        self.fig.canvas.draw_idle()

    # --------------------------------------------------------------
    # Widgets
    # --------------------------------------------------------------

    # Callbacks
    def _f0_widget_change_callback(self, change):
        self.f0 = change["new"]
        self.update_graphs()

    def _zeta_widget_change_callback(self, change):
        self.zeta = change["new"]
        self.update_graphs()

    def _create_widgets(self):
        """Create widgets for interactive operation."""
        slider_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="80%"),
            "style": {"description_width": "160px"},
        }

        title_widget = ipywidgets.Label(
            "Second Order System Frequency Response",
            style=dict(font_weight="bold"),
        )

        f0_widget = ipywidgets.FloatSlider(
            min=0.1,
            max=4,
            value=self.f0,
            step=0.1,
            description="Natural Frequency [Hz]",
            readout_format=".1f",
            **slider_layout,
        )
        f0_widget.observe(
            self._f0_widget_change_callback,
            names="value",
        )

        zeta_widget = ipywidgets.FloatLogSlider(
            min=-2,
            max=1,
            value=self.zeta,
            step=0.02,
            description="Damping Ratio",
            readout_format=".2f",
            **slider_layout,
        )
        zeta_widget.observe(
            self._zeta_widget_change_callback,
            names="value",
        )

        return ipywidgets.VBox([title_widget, f0_widget, zeta_widget])
