"""
Created on Mon Dec 29 23:45:30 2025

@author: larsh
"""

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets

COLORS = {
    "response": "C0",
    "taumarker": "C1",
    "limits": "0.65",
}

LINEFORMATS = {
    "response": {
        "linestyle": "-",
        "linewidth": 1.5,
        "color": COLORS["response"],
    },
    "response_markers": {
        "linestyle": "None",
        "marker": "o",
        "markersize": 10,
        "color": COLORS["response"],
    },
    "taumarker": {
        "linestyle": ":",
        "linewidth": 1.5,
        "color": COLORS["taumarker"],
    },
    "limits": {
        "linestyle": "-",
        "linewidth": 1.5,
        "color": COLORS["limits"],
    },
}


class WidgetLayout:
    """Container for widgets and layout."""

    def __init__(self, layout, widget):
        self.layout = layout
        self.widget = widget


class StepResponse:
    """Demonstration of first order system step response.

    All calculations and plotting routines are contained in this class
    """

    def __init__(self, initialise_graphs=True, create_widgets=False):
        """Initialise system parameters."""

        # Changed during runtime
        self.s_0 = 0  # Initial value
        self.s_inf = 1  # Final value
        self.tau = 1.0  # Time constant

        # Fixed
        self.t_min = -0.7  # Minimum time on plot
        self.t_max = 30  # Maximum time on plot
        self.n_t = 300  # Number of points in time vectors

        self.time = np.linspace(self.t_min, self.t_max, self.n_t)

        if initialise_graphs:
            self.fig, self.ax, self.graphs = self.initialise_graphs()

        if create_widgets:
            self.widget = self._create_widgets()

        return

    @property
    def t_tau(self):
        """Time vector at integer no of time constants."""
        return self.tau * np.arange(1, 10)

    def step_response(self, t):
        """Calculate step response.

        Parameters
        ----------
        t : nd_array
            Time vector

        Returns
        -------
        nd_array : Step response at selected time points
        """

        s = self.s_0 * np.ones_like(t)

        idx_positive = t > 0
        t_positive = t[idx_positive]

        s[idx_positive] = (
            self.s_inf * np.ones_like(t_positive)
            if self.tau == 0
            else self.s_inf
            - (self.s_inf - self.s_0) * np.exp(-t_positive / self.tau)
        )

        return s

    def initialise_graphs(self):
        """Initialise result graph ."""
        figname = "First Order Step Response"
        plt.close(figname)
        fig = plt.figure(
            figsize=[12, 6],
            constrained_layout=True,
            num=figname,
        )

        ax = fig.add_subplot(1, 1, 1)

        ax.set(
            xlim=(self.t_min, self.t_max),
            xlabel="Time [s]",
            ylabel="Response s(t)",
        )

        graphs = {}
        (graphs["response"],) = ax.plot([], [], **LINEFORMATS["response"])
        (graphs["response_markers"],) = ax.plot(
            [], [], **LINEFORMATS["response_markers"]
        )

        graphs["limits"] = [
            ax.axhline(
                y=0,
                **LINEFORMATS["limits"],
            )
            for _ in range(2)
        ]

        graphs["taumarker"] = ax.axvline(x=0, **LINEFORMATS["taumarker"])

        ax.grid(True)

        return fig, ax, graphs

    def update_graphs(self):
        """Update values of plots."""
        self.graphs["response"].set_data(
            self.time,
            self.step_response(self.time),
        )

        self.graphs["response_markers"].set_data(
            self.t_tau,
            self.step_response(self.t_tau),
        )

        self.graphs["taumarker"].set_xdata([self.tau, self.tau])

        for line, s_lim in zip(self.graphs["limits"], (self.s_0, self.s_inf)):
            line.set_ydata([s_lim, s_lim])

        self.scale_graphs()

    def scale_graphs(self):
        """Scale time anc response axes."""
        ds = abs(self.s_inf - self.s_0)
        s_min = min(self.s_inf, self.s_0) - 0.1 * ds
        s_max = max(self.s_inf, self.s_0) + 0.1 * ds
        self.ax.set_ylim(s_min, s_max)

    def display(self):
        """Plot result in graph."""
        for art in list(self.ax.lines):
            art.remove()
        for art in list(self.ax.texts):
            art.remove()

        # Response at integer no. of time constants
        t_tau = self.tau * np.arange(1, 10)
        s_tau = self._calc_response(t_tau)

        self.ax.plot(self.t(), self.s(), "-", color="C0")
        self.ax.plot(t_tau, s_tau, "o", color="C0")
        self.ax.axvline(x=self.tau, color="C1", linestyle="--")
        self.ax.axhline(y=self.s_0, color="gray", linestyle="-")
        self.ax.axhline(y=self.s_inf, color="gray", linestyle="-")
        self.ax.grid(True)

        for k in range(len(t_tau)):
            self.ax.text(
                t_tau[k],
                s_tau[k],
                rf"   {k+1}$\tau$   ",
                color="C0",
                clip_on=True,
                va="bottom",
                ha="right",
            )

        ds = abs(self.s_inf - self.s_0)
        s_min = min(self.s_inf, self.s_0) - 0.1 * ds
        s_max = max(self.s_inf, self.s_0) + 0.1 * ds
        self.ax.set_ylim(s_min, s_max)

        return 0

    def interact(self, tau=None, s_0=None, s_inf=None):
        """Set values and call plotting function."""
        if tau is not None:
            self.tau = tau
        if s_0 is not None:
            self.s_0 = s_0
        if s_inf is not None:
            self.s_inf = s_inf

        self.display()
        return

    def _create_widgets(self):
        """Create widgets for interactive operation."""
        title_widget = ipywidgets.Label(
            "First Order System Frequency Response",
            style=dict(font_weight="bold"),
        )

        slider_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="50%"),
            "style": {"description_width": "20%"},
        }

        text_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="70%"),
            "style": {"description_width": "50%"},
        }

        s_0_widget = ipywidgets.FloatText(
            min=-10,
            max=10,
            value=0,
            step=0.5,
            description="Initial value ",
            readout_format=".1f",
            **text_layout,
        )

        s_inf_widget = ipywidgets.FloatText(
            min=-10,
            max=10,
            value=1,
            step=0.5,
            description="Final value ",
            readout_format=".1f",
            **text_layout,
        )

        tau_widget = ipywidgets.FloatSlider(
            min=0,
            max=10,
            value=3,
            step=0.1,
            description="Time constant [s]",
            readout_format=".1f",
            **slider_layout,
        )

        widget_layout = ipywidgets.VBox([s_0_widget, s_inf_widget])
        widget_layout = ipywidgets.HBox([widget_layout, tau_widget])

        widget_layout = ipywidgets.VBox([title_widget, widget_layout])

        # Export as dictionary
        widget = {"tau": tau_widget, "s_0": s_0_widget, "s_inf": s_inf_widget}

        w = WidgetLayout(widget_layout, widget)

        return w
