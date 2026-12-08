"""Illustrate aliasing in the time domain.

Created on Wed Oct 22 10:39:03 2025
@author: lah
"""

# Load external modules
from math import pi
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets

COLORS = {
    "original": "C1",
    "sampled": "C0",
}

LINEFORMATS = {
    "original": {
        "linestyle": "-",
        "linewidth": 1.0,
        "color": COLORS["original"],
    },
}


class MultipleAliasSignal:
    """Demonstration of multiple aliasing frequencies.

    All calculations and plotting routines are contained in this class
    """

    def __init__(self, create_widgets=True):
        """Initialise signal."""
        self.frequency = 0.2  # Original frequency
        self.phase = 0  # Phase [radians]
        self.sample_rate = 1  # Sample rate

        self.alias_number = 0  # Alias frequencies
        self.t_max = 20  # Length of time axis

        self.display_alias = True
        self.display_sampled = True

        self.fig, self.axis, self.graphs = self._initialise_graphs()
        self.update_continuous()
        self.update_sampled()
        if create_widgets:
            self.widget_layout = self._create_widgets()

    # -----------------------------------------------------------
    # Calculations
    # -----------------------------------------------------------

    # Time vectors
    @property
    def ti(self):
        """Original time vector."""
        return np.arange(0, self.t_max, 1 / (40 * self.sample_rate))

    @property
    def t_sampled(self):
        """Get sampled time vector."""
        return np.arange(
            0,
            self.t_max + 0.5 / self.sample_rate,
            1 / self.sample_rate,
        )

    # Original and sampled signals
    @property
    def original(self):
        """Original signal."""
        return np.cos(2 * pi * self.frequency * self.ti + self.phase)

    @property
    def sampled(self):
        """Calculate sampled signal."""
        return np.cos(2 * pi * self.frequency * self.t_sampled + self.phase)

    @property
    def alias(self):
        """Reconstructed signal."""
        return np.cos(2 * pi * self.alias_frequency * self.ti + self.phase)

    # Frequencies
    @property
    def alias_frequency(self):
        """Find alias no. m of frequency."""
        return self.frequency + self.alias_number * self.sample_rate

    # -----------------------------------------------------------
    # Plotting
    # -----------------------------------------------------------
    def _initialise_graphs(self):
        """Initialise graphs for signals and spectra."""
        plt.close("all")

        fig = plt.figure(
            figsize=(12, 6),
            constrained_layout=True,
            num="Aliasing Demo",
        )

        axis = fig.add_subplot(1, 1, 1)
        axis.set(
            xlim=(0, self.t_max),
            ylim=(-1.1, 1.1),
            xlabel="Time [s]",
        )

        graphs = {}
        graphs["continuous"] = axis.plot([], [], **LINEFORMATS["original"])[0]
        graphs["sampled"] = axis.stem([0], [0], linefmt=COLORS["sampled"])
        axis.axhline(y=0)

        return fig, axis, graphs

    def _update_stem_plot(self, graph, x, y, base=0):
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

    def _display_stem_plot(self, graph, display=True):
        """Update values on a stem-plot.

        Parameters
        ----------
        graph : StemContainer
            Plot values returned from stem-command
        display : bool
            Display stem plot graph
        """
        markerline, stemlines, baseline = graph
        markerline.set_visible(display)
        stemlines.set_visible(display)
        baseline.set_visible(display)

    def update_continuous(self):
        """Update values of continuous plot."""
        self.graphs["continuous"].set_data(self.ti, self.alias)
        self.axis.set_title(f"Frequency = {self.alias_frequency:.2f}")
        self.fig.canvas.draw_idle()

    def update_sampled(self):
        """Update values sampled plot."""
        self._update_stem_plot(
            self.graphs["sampled"],
            self.t_sampled,
            self.sampled,
        )

        self.fig.canvas.draw_idle()

    # -----------------------------------------------------------
    # Widgets
    # -----------------------------------------------------------

    # Callbacks
    def _sample_rate_change_callback(self, change):
        """Update sample rate from widget."""
        self.sample_rate = change["new"]
        self.update_sampled()
        self.update_continuous()

    def _alias_number_change_callback(self, change):
        """Update sample rate from widget."""
        self.alias_number = change["new"]
        self.update_sampled()
        self.update_continuous()

    def _frequency_change_callback(self, change):
        """Update phase from widget."""
        self.frequency = change["new"]
        self.update_sampled()
        self.update_continuous()

    def _phase_change_callback(self, change):
        """Update phase from widget."""
        self.phase = np.radians(change["new"])
        self.update_sampled()
        self.update_continuous()

    def _show_curve_callback(self, change):
        """Show or hide a continuous curve through the samples."""
        self.display_alias = change["new"]
        self.graphs["continuous"].set_visible(self.display_alias)
        self.fig.canvas.draw_idle()

    def _show_samples_callback(self, change):
        """Show or hide the samples."""
        self.display_sampled = change["new"]
        self._display_stem_plot(
            graph=self.graphs["sampled"],
            display=self.display_sampled,
        )
        self.fig.canvas.draw_idle()

    # Widget definitions
    def _create_widgets(self):
        """Create widgets for interactive operation."""
        # Title
        title = "Aliasing in the Time Domain"
        title_widget = widgets.Label(title, style=dict(font_weight="bold"))

        # Layouts definitions
        text_layout = {
            "continuous_update": False,
            "layout": widgets.Layout(width="95%"),
            "style": {"description_width": "70%"},
        }

        checkbox_layout = {
            "layout": widgets.Layout(width="95%"),
            "style": {"description_width": "20%"},
        }

        # Individual widgats
        sample_rate_widget = widgets.BoundedFloatText(
            min=0.1,
            max=4,
            value=self.sample_rate,
            step=0.1,
            description="Sample rate [1/s]",
            readout_format=".1f",
            **text_layout,
        )

        sample_rate_widget.observe(
            self._sample_rate_change_callback,
            names="value",
        )

        alias_number_widget = widgets.BoundedIntText(
            value=0,
            min=-10,
            max=10,
            description="Alias number",
            **text_layout,
        )

        alias_number_widget.observe(
            self._alias_number_change_callback,
            names="value",
        )

        frequency_widget = widgets.BoundedFloatText(
            min=0.1,
            max=2,
            value=self.frequency,
            step=0.1,
            description="Frequency [Hz]",
            readout_format=".1f",
            **text_layout,
        )

        frequency_widget.observe(
            self._frequency_change_callback,
            names="value",
        )

        phase_widget = widgets.BoundedFloatText(
            min=-180,
            max=180,
            value=np.degrees(self.phase),
            step=15,
            description="Phase [deg]",
            readout_format=".0f",
            **text_layout,
        )

        phase_widget.observe(
            self._phase_change_callback,
            names="value",
        )

        show_curve_widget = widgets.Checkbox(
            value=self.display_alias,
            description="Display curve",
            **checkbox_layout,
        )

        show_curve_widget.observe(
            self._show_curve_callback,
            names="value",
        )

        show_samples_widget = widgets.Checkbox(
            value=self.display_sampled,
            description="Display samples",
            **checkbox_layout,
        )

        show_samples_widget.observe(
            self._show_samples_callback,
            names="value",
        )

        # Arrange in columns and lines
        left_column = widgets.VBox(
            [sample_rate_widget, alias_number_widget],
            layout=widgets.Layout(width="20%"),
        )

        checkbox_column = widgets.VBox(
            [show_curve_widget, show_samples_widget],
            layout=widgets.Layout(width="20%"),
        )

        last_column = widgets.VBox(
            [phase_widget, frequency_widget],
            layout=widgets.Layout(width="20%"),
        )

        widget_layout = widgets.HBox(
            [left_column, last_column, checkbox_column],
            layout=widgets.Layout(width="90%"),
        )

        widget_layout = widgets.VBox([title_widget, widget_layout])

        return widget_layout
