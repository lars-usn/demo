"""
Created on Mon Dec 29 23:45:30 2025

@author: larsh
"""

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets

COLORS = {
    "response": "C0",
    "taumarker": "C0",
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
        "markersize": 6,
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
        self.time = np.r_[self.t_min, np.linspace(0, self.t_max, self.n_t)]

        self.tau_display = np.arange(1, 10)
        self.tau_text = [rf"  {k}$\tau$  " for k in self.tau_display]

        if initialise_graphs:
            self.fig, self.ax, self.graphs = self.initialise_graphs()
            self.update_graphs()

        if create_widgets:
            self.widget_layout = self._create_widgets()

    @property
    def t_tau(self):
        """Time vector at integer no of time constants."""
        return self.tau * self.tau_display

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

        graphs["tau_text"] = [
            ax.text(
                0,
                0,
                self.tau_text[k],
                color=COLORS["response"],
                clip_on=True,
                va="bottom",
                ha="right",
            )
            for k in range(len(self.tau_display))
        ]

        ax.grid(True)

        return fig, ax, graphs

    def update_graphs(self):
        """Update values of plots."""
        self.graphs["response"].set_data(
            self.time,
            self.step_response(self.time),
        )

        t_tau = self.t_tau
        s_tau = self.step_response(t_tau)
        self.graphs["response_markers"].set_data(
            t_tau,
            s_tau,
        )
        for g, x, y in zip(self.graphs["tau_text"], t_tau, s_tau):
            g.set_position((x, y))

        self.graphs["taumarker"].set_xdata([self.tau, self.tau])

        for line, s_lim in zip(self.graphs["limits"], (self.s_0, self.s_inf)):
            line.set_ydata([s_lim, s_lim])

        self.scale_graphs()

    def scale_graphs(self):
        """Scale time anc response axes."""
        ds = abs(self.s_inf - self.s_0)
        if ds == 0:
            return

        s_min = min(self.s_inf, self.s_0) - 0.1 * ds
        s_max = max(self.s_inf, self.s_0) + 0.1 * ds
        self.ax.set_ylim(s_min, s_max)

    # --------------------------------------------------------------
    # Widgets and callbacks
    # --------------------------------------------------------------

    # Callbacks
    def _s_0_widget_change_callback(self, change):
        """Update initial value from widget."""
        self.s_0 = change["new"]
        self.update_graphs()

    def _s_inf_widget_change_callback(self, change):
        """Update final value from widget."""
        self.s_inf = change["new"]
        self.update_graphs()

    def _tau_widget_change_callback(self, change):
        """Update time constant from widget."""
        self.tau = change["new"]
        self.update_graphs()

    # Callbacks
    def _create_widgets(self):
        """Create widgets for interactive operation."""
        title_widget = ipywidgets.Label(
            "First Order System Frequency Response",
            style=dict(font_weight="bold"),
        )

        slider_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="95%"),
            "style": {"description_width": "180px"},
        }

        text_layout = {
            "continuous_update": True,
            "layout": ipywidgets.Layout(width="95%"),
            "style": {"description_width": "100px"},
        }

        s_0_widget = ipywidgets.BoundedFloatText(
            value=self.s_0,
            min=-10,
            max=10,
            step=0.5,
            description="Initial value ",
            readout_format=".1f",
            **text_layout,
        )
        s_0_widget.observe(
            self._s_0_widget_change_callback,
            names="value",
        )

        s_inf_widget = ipywidgets.BoundedFloatText(
            min=-10,
            max=10,
            value=self.s_inf,
            step=0.5,
            description="Final value ",
            readout_format=".1f",
            **text_layout,
        )
        s_inf_widget.observe(
            self._s_inf_widget_change_callback,
            names="value",
        )

        tau_widget = ipywidgets.FloatSlider(
            min=0,
            max=10,
            value=self.tau,
            step=0.1,
            description="Time constant [s]",
            readout_format=".1f",
            **slider_layout,
        )
        tau_widget.observe(
            self._tau_widget_change_callback,
            names="value",
        )

        # Arrange in columns and lines
        left_col = ipywidgets.VBox(
            [
                s_0_widget,
                s_inf_widget,
            ],
        )
        right_col = ipywidgets.VBox(
            [
                tau_widget,
            ],
        )

        left_col.layout = ipywidgets.Layout(width="15%")
        right_col.layout = ipywidgets.Layout(width="75%")

        widget_layout = ipywidgets.HBox(
            [
                left_col,
                right_col,
            ],
            layout=ipywidgets.Layout(
                width="80%",
                display="flex",
                gap="20px",
                align_items="flex-start",
            ),
        )

        return ipywidgets.VBox([title_widget, widget_layout])
