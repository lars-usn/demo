"""
Created on Tue Dec 30 09:33:04 2025

@author: larsh
"""

import numpy as np
from math import pi, sqrt
import matplotlib.pyplot as plt
import ipywidgets

COLORS = {
    "response": "C0",
    "t0_marker": "C2",
    "td_marker": "C3",
    "limits": "0.65",
}

LINEFORMATS = {
    "response": {
        "linestyle": "-",
        "linewidth": 1.5,
        "color": COLORS["response"],
    },
    "t0_marker": {
        "linestyle": "--",
        "linewidth": 1.5,
        "color": COLORS["t0_marker"],
    },
    "td_marker": {
        "linestyle": "--",
        "linewidth": 1.5,
        "color": COLORS["td_marker"],
    },
    "limits": {
        "linestyle": "-",
        "linewidth": 2.5,
        "color": COLORS["limits"],
    },
}

CRITICAL_TEXT = ["Overcritical", "Undercritical"]
CRITICAL_COLOR = ["#753B50", "#175A70"]


class StepResponse:
    """Demonstration of second order system step response.

    All calculations and plotting routines are contained in this class
    """

    def __init__(self, initialise_graphs=True, create_widgets=False):
        """Initialise system parameters."""

        # Changed during runtime
        self.f0 = 1.0  # Undamped natural frequency
        self.zeta = 0.7  # Damping ratio

        # Normally fixed
        self.t_min = -0.2  # Minimum time on plot
        self.t_max = 4  # Maximum time on plot
        self.n_t = 300  # Number of points in time vectors
        self.time = np.linspace(self.t_min, self.t_max, self.n_t)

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
    def fd(self):
        """Calculate frequency of free oscillations."""
        if self.undercritical:
            fd = self.f0 * sqrt(1 - self.zeta**2)
        else:
            fd = 0
        return fd

    @property
    def T0(self):
        """Calculate resonance period."""
        return 1 / self.f0

    @property
    def Td(self):
        """Calculate period of free oscillations."""
        if self.undercritical:
            Td = 1 / self.fd
        else:
            Td = 0
        return Td

    def step_response(self, t):
        """Calculate step response."""
        w0 = 2 * pi * self.f0
        zeta = self.zeta
        if zeta == 1.0:
            zeta += 1e-4

        if self.undercritical:
            zt = sqrt(1 - zeta**2)
            wd = w0 * zt  # Frequency of damped oscillations
            phi = np.arctan2(-zeta, zt)
            s = 1 - np.exp(-zeta * w0 * t) * 1 / zt * np.cos(wd * t + phi)
        else:
            z = sqrt(zeta**2 - 1)
            s = (
                1
                - (zeta + z) / (2 * z) * np.exp((-zeta + z) * w0 * t)
                + (zeta - z) / (2 * z) * np.exp((-zeta - z) * w0 * t)
            )

        s = np.where(t < 0, 0, s)

        return s

    # --------------------------------------------------------------
    # Graphs
    # --------------------------------------------------------------
    def initialise_graphs(self):
        """Initialise result graph."""
        figname = "Second Order Step Response"
        plt.close(figname)
        fig = plt.figure(
            figsize=[12, 6],
            constrained_layout=True,
            num=figname,
        )

        ax = fig.add_subplot(1, 1, 1)

        ax.set(
            xlim=(self.t_min, self.t_max),
            ylim=(0, 2),
            xlabel=r"Time $t$ [s]",
            ylabel=r"Response $s(t)$",
        )
        ax.grid(True)

        ax.axhline(y=1.0, **LINEFORMATS["limits"])

        graphs = {}
        (graphs["response"],) = ax.plot([], [], **LINEFORMATS["response"])

        graphs["t0_marker"] = ax.axvline(x=self.T0, **LINEFORMATS["t0_marker"])
        graphs["td_marker"] = ax.axvline(x=self.Td, **LINEFORMATS["td_marker"])

        graphs["t0_text"] = ax.text(
            self.T0,
            0.3,
            f" $T_0$ = {self.T0:0.2f} s",
            color=COLORS["t0_marker"],
        )

        graphs["td_text"] = ax.text(
            self.Td,
            0.40,
            f" $T_0$ = {self.T0:0.2f} s",
            color=COLORS["td_marker"],
        )

        is_undercritical = int(self.undercritical)
        graphs["critical"] = ax.text(
            0.95,
            0.95,
            CRITICAL_TEXT[is_undercritical],
            transform=ax.transAxes,
            color="white",
            ha="right",
            va="top",
            bbox=dict(
                facecolor=CRITICAL_COLOR[is_undercritical],
                edgecolor="none",
                boxstyle="round,pad=0.4",
            ),
        )

        return fig, ax, graphs

    def _set_timeconstant_text(self, g, t_val, t_symbol):
        g[0].set_xdata([t_val, t_val])
        g[1].set(
            x=t_val,
            text=f" {t_symbol} = {t_val:.2f} s ",
        )

    def update_graphs(self):
        """Update values of plots."""
        self.graphs["response"].set_data(
            self.time,
            self.step_response(self.time),
        )
        self._set_timeconstant_text(
            [self.graphs["t0_marker"], self.graphs["t0_text"]],
            self.T0,
            "$T_0$",
        )

        is_undercritical = int(self.undercritical)

        if is_undercritical:
            self._set_timeconstant_text(
                [self.graphs["td_marker"], self.graphs["td_text"]],
                self.Td,
                "$T_d$",
            )

        for g in [self.graphs["td_marker"], self.graphs["td_text"]]:
            g.set_visible(is_undercritical)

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
            "Second Order System Step Response", style=dict(font_weight="bold")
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
