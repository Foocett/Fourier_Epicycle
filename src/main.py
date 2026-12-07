import argparse
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from matplotlib.widgets import Button, CheckButtons, Slider
from drawFigure import draw_shape, resample_by_arclength

MAX_N = 200  # 100 Default
MAX_SPEED = 20  # 5 Default
LATEX_SAMPLE_COUNT = 1000
LATEX_CURVE_SUBDIVISIONS = 32

EPICYCLE_DTYPE = np.dtype(
    [
        ("magnitude", np.float64),
        ("period", np.float64),
        ("phase", np.float64),
        ("frequency", np.float64),
    ]
)


def _flatten_text_path(text_path: TextPath) -> list[np.ndarray]:
    """Convert closed Bezier contours to finely subdivided polylines."""
    polygons: list[np.ndarray] = []
    polygon: list[np.ndarray] = []
    for segment, code in text_path.iter_bezier():
        if code == Path.MOVETO:
            polygon = [segment.control_points[0]]
        elif code == Path.LINETO and polygon:
            polygon.append(segment.control_points[-1])
        elif code in (Path.CURVE3, Path.CURVE4) and polygon:
            polygon.extend(
                segment.point_at_t(step / LATEX_CURVE_SUBDIVISIONS)
                for step in range(1, LATEX_CURVE_SUBDIVISIONS + 1)
            )
        elif code == Path.CLOSEPOLY and polygon:
            if not np.array_equal(polygon[-1], polygon[0]):
                polygon.append(polygon[0])
            polygons.append(np.asarray(polygon))
            polygon = []
    return polygons


def create_latex_shape(
    expression: str,
    sample_count: int = LATEX_SAMPLE_COUNT,
) -> np.ndarray:
    """Create complex samples from the outline of a LaTeX math expression."""
    if not expression.strip():
        raise ValueError("the LaTeX expression must not be empty")

    text_path = TextPath((0, 0), f"${expression}$", size=1, usetex=True)
    polygons = [
        polygon
        for polygon in _flatten_text_path(text_path)
        if len(polygon) >= 2
    ]
    if not polygons:
        raise ValueError("the LaTeX expression has no drawable outline")

    outline = np.concatenate(polygons)
    minimum = np.min(outline, axis=0)
    maximum = np.max(outline, axis=0)
    extent = float(np.max(maximum - minimum))
    if extent == 0:
        raise ValueError("the LaTeX expression has no drawable outline")

    outline = (outline - (minimum + maximum) / 2) * (600 / extent)
    points = [(float(x), float(y)) for x, y in outline]
    return resample_by_arclength(
        points,
        sample_count=sample_count,
        closed=True,
    )


def generate_epicycles(shape: np.ndarray, n: int) -> np.ndarray:
    """Generate the ``n`` strongest Fourier epicycles for a complex curve.

    ``shape`` must contain complex coordinates sampled uniformly over one
    traversal of the curve. The returned structured array is sorted from
    largest to smallest magnitude and contains:

    - ``magnitude``: radius of the rotating vector
    - ``period``: positive period in traversal units
    - ``phase``: initial angle in radians
    - ``frequency``: signed rotations per traversal, used for direction

    At normalized time ``t`` in ``[0, 1]``, an epicycle is
    ``magnitude * exp(1j * (2*pi*frequency*t + phase))``.
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")

    samples = np.asarray(shape, dtype=np.complex128)
    if samples.ndim != 1 or samples.size < 2:
        raise ValueError(
            "shape must be a one-dimensional array with at least 2 samples")
    if not np.isfinite(samples).all():
        raise ValueError("shape must contain only finite complex coordinates")
    if n > samples.size:
        raise ValueError("n cannot exceed the number of shape samples")

    coefficients = fft(samples) / samples.size
    frequencies = fftfreq(samples.size) * samples.size
    magnitudes = np.abs(coefficients)
    strongest = np.argsort(magnitudes)[::-1][:n]

    selected_frequencies = frequencies[strongest]
    periods = np.full(n, np.inf, dtype=float)
    nonzero = selected_frequencies != 0
    periods[nonzero] = 1.0 / np.abs(selected_frequencies[nonzero])

    epicycles = np.empty(n, dtype=EPICYCLE_DTYPE)
    epicycles["magnitude"] = magnitudes[strongest]
    epicycles["period"] = periods
    epicycles["phase"] = np.angle(coefficients[strongest])
    epicycles["frequency"] = selected_frequencies
    return epicycles


def recreate_shape(shape: np.ndarray, n: int) -> np.ndarray:
    """Recreate a shape from its ``n`` strongest epicycles."""
    if n == 0:
        return np.zeros_like(shape, dtype=np.complex128)
    epicycles = generate_epicycles(shape, n)
    sample_times = np.arange(shape.size, dtype=float) / shape.size
    return np.sum(
        epicycles["magnitude"][:, np.newaxis]
        * np.exp(
            1j
            * (
                2 * np.pi * epicycles["frequency"][:, np.newaxis]
                * sample_times
                + epicycles["phase"][:, np.newaxis]
            )
        ),
        axis=0,
    )


def quick_render(samples: np.ndarray | None = None) -> None:
    if samples is None:
        samples = draw_shape()
    if samples is None:
        return

    maximum_n = min(MAX_N, samples.size)
    initial_n = min(20, maximum_n)
    reconstructed = recreate_shape(samples, initial_n)

    coefficients = fft(samples) / samples.size
    frequencies = (fftfreq(samples.size) * samples.size).astype(int)
    analysis_n = np.arange(maximum_n + 1)
    rmse = np.array(
        [
            np.sqrt(np.mean(np.abs(samples - recreate_shape(samples, n)) ** 2))
            for n in analysis_n
        ]
    )
    plotted_rmse = np.maximum(rmse, np.finfo(float).tiny)

    figure = plt.figure(figsize=(12, 8))
    grid = figure.add_gridspec(2, 2, height_ratios=(2, 1))
    axes = figure.add_subplot(grid[0, :])
    error_axes = figure.add_subplot(grid[1, 0])
    spectrum_axes = figure.add_subplot(grid[1, 1])
    figure.subplots_adjust(bottom=0.2, hspace=0.35)
    axes.plot(
        samples.real,
        samples.imag,
        color="0.7",
        label="Drawn shape",
    )
    reconstructed_line, = axes.plot(
        reconstructed.real,
        reconstructed.imag,
        color="tab:blue",
        label=f"Recreated ({initial_n})",
    )
    axes.set_aspect("equal", adjustable="datalim")
    axes.set_title(f"Fourier epicycle reconstruction ({initial_n})")
    axes.legend()

    error_axes.plot(analysis_n, plotted_rmse, color="tab:red")
    error_marker, = error_axes.plot(
        initial_n,
        plotted_rmse[initial_n],
        "o",
        color="black",
        label=f"N = {initial_n}",
    )
    error_axes.set_title("RMSE by number of epicycles")
    error_axes.set_xlabel("N")
    error_axes.set_ylabel("RMSE")
    error_axes.set_yscale("log")
    error_axes.legend()

    order = np.argsort(frequencies)
    spectrum_stems = spectrum_axes.stem(
        frequencies[order],
        np.maximum(np.abs(coefficients[order]), np.finfo(float).tiny),
        linefmt="-",
        markerfmt=".",
        basefmt=" ",
        label="All coefficients",
    )
    spectrum_stems.stemlines.set_color("0.7")
    included = generate_epicycles(samples, initial_n)
    included_frequencies = included["frequency"].astype(int)
    included_mask = np.isin(frequencies, included_frequencies)
    included_scatter = spectrum_axes.scatter(
        frequencies[included_mask],
        np.maximum(
            np.abs(coefficients[included_mask]),
            np.finfo(float).tiny,
        ),
        color="tab:orange",
        zorder=3,
        label="Included",
    )
    spectrum_axes.set_title("Complex Fourier spectrum")
    spectrum_axes.set_xlabel("Signed frequency")
    spectrum_axes.set_ylabel(r"$|c_n|$")
    spectrum_axes.set_yscale("log")
    spectrum_axes.legend()

    slider_axes = figure.add_axes((0.15, 0.06, 0.7, 0.04))
    n_slider = Slider(
        slider_axes,
        "N",
        valmin=0,
        valmax=maximum_n,
        valinit=initial_n,
        valstep=1,
    )

    def update(value: float) -> None:
        n = int(value)
        recreated = recreate_shape(samples, n)
        reconstructed_line.set_data(recreated.real, recreated.imag)
        reconstructed_line.set_label(f"Recreated ({n})")
        axes.set_title(f"Fourier epicycle reconstruction ({n})")
        axes.legend()
        error_marker.set_data([n], [plotted_rmse[n]])
        error_marker.set_label(f"N = {n}")
        error_axes.legend()
        selected = generate_epicycles(samples, n) if n else np.empty(
            0, dtype=EPICYCLE_DTYPE
        )
        selected_frequencies = selected["frequency"].astype(int)
        selected_mask = np.isin(frequencies, selected_frequencies)
        included_scatter.set_offsets(
            np.column_stack(
                (
                    frequencies[selected_mask],
                    np.maximum(
                        np.abs(coefficients[selected_mask]),
                        np.finfo(float).tiny,
                    ),
                )
            )
        )
        figure.canvas.draw_idle()

    n_slider.on_changed(update)
    plt.show()


def animate_shape(samples: np.ndarray | None = None) -> None:
    if samples is None:
        samples = draw_shape()
    if samples is None:
        return

    sample_count = samples.size
    maximum_n = min(MAX_N, sample_count)
    initial_n = min(20, maximum_n)
    epicycles = generate_epicycles(samples, initial_n)
    frame_position = 0.0
    playing = True
    looping = False
    trace: list[complex] = []

    coefficients = fft(samples) / samples.size
    frequencies = (fftfreq(sample_count) * sample_count).astype(int)
    analysis_n = np.arange(maximum_n + 1)
    rmse = np.array(
        [
            np.sqrt(
                np.mean(np.abs(samples - recreate_shape(samples, n)) ** 2)
            )
            for n in analysis_n
        ]
    )
    plotted_rmse = np.maximum(rmse, np.finfo(float).tiny)

    figure = plt.figure(figsize=(12, 9))
    grid = figure.add_gridspec(2, 2, height_ratios=(2, 1))
    axes = figure.add_subplot(grid[0, :])
    error_axes = figure.add_subplot(grid[1, 0])
    spectrum_axes = figure.add_subplot(grid[1, 1])
    figure.subplots_adjust(bottom=0.27, hspace=0.4)
    axes.plot(samples.real, samples.imag, color="0.85", label="Drawn shape")
    trace_line, = axes.plot([], [], color="tab:blue", label="Trace")
    axes.set_aspect("equal", adjustable="datalim")
    axes.set_title("Fourier epicycles")
    axes.legend()

    extent = max(
        float(np.max(np.abs(samples.real))),
        float(np.max(np.abs(samples.imag))),
        float(np.sum(epicycles["magnitude"])),
        1.0,
    )
    padding = extent * 0.1
    axes.set_xlim(-extent - padding, extent + padding)
    axes.set_ylim(-extent - padding, extent + padding)

    error_axes.plot(analysis_n, plotted_rmse, color="tab:red")
    error_marker, = error_axes.plot(
        initial_n,
        plotted_rmse[initial_n],
        "o",
        color="black",
        label=f"N = {initial_n}",
    )
    error_axes.set_title("RMSE by number of epicycles")
    error_axes.set_xlabel("N")
    error_axes.set_ylabel("RMSE")
    error_axes.set_yscale("log")
    error_axes.legend()

    order = np.argsort(frequencies)
    spectrum_stems = spectrum_axes.stem(
        frequencies[order],
        np.maximum(np.abs(coefficients[order]), np.finfo(float).tiny),
        linefmt="-",
        markerfmt=".",
        basefmt=" ",
        label="All coefficients",
    )
    spectrum_stems.stemlines.set_color("0.7")
    included = generate_epicycles(samples, initial_n)
    included_frequencies = included["frequency"].astype(int)
    included_mask = np.isin(frequencies, included_frequencies)
    included_scatter = spectrum_axes.scatter(
        frequencies[included_mask],
        np.maximum(
            np.abs(coefficients[included_mask]),
            np.finfo(float).tiny,
        ),
        color="tab:orange",
        zorder=3,
        label="Included",
    )
    spectrum_axes.set_title("Complex Fourier spectrum")
    spectrum_axes.set_xlabel("Signed frequency")
    spectrum_axes.set_ylabel(r"$|c_n|$")
    spectrum_axes.set_yscale("log")
    spectrum_axes.legend()

    circle_artists: list[Circle] = []
    vector_artists = []

    def configure_epicycles(new_n: int) -> None:
        nonlocal epicycles
        for artist in circle_artists + vector_artists:
            artist.remove()
        circle_artists.clear()
        vector_artists.clear()
        epicycles = generate_epicycles(samples, new_n)
        colors = plt.cm.viridis(np.linspace(0.1, 0.9, new_n))
        for epicycle, color in zip(epicycles, colors):
            circle = Circle((0, 0), epicycle["magnitude"], color=color,
                            fill=False, alpha=0.45)
            vector, = axes.plot([], [], color=color, linewidth=1)
            axes.add_patch(circle)
            circle_artists.append(circle)
            vector_artists.append(vector)
        axes.set_title(f"Fourier epicycles ({new_n})")

    def render_frame(frame: int) -> None:
        time = frame / sample_count
        endpoint = 0j
        for epicycle, circle, vector in zip(
            epicycles, circle_artists, vector_artists
        ):
            start = endpoint
            endpoint += epicycle["magnitude"] * np.exp(
                1j * (
                    2 * np.pi * epicycle["frequency"] * time
                    + epicycle["phase"]
                )
            )
            circle.center = (start.real, start.imag)
            vector.set_data(
                [start.real, endpoint.real],
                [start.imag, endpoint.imag],
            )
        trace.append(endpoint)
        trace_array = np.asarray(trace, dtype=np.complex128)
        trace_line.set_data(trace_array.real, trace_array.imag)
        figure.canvas.draw_idle()

    configure_epicycles(initial_n)
    render_frame(0)

    n_slider_axes = figure.add_axes((0.15, 0.12, 0.7, 0.04))
    n_slider = Slider(
        n_slider_axes,
        "N",
        valmin=1,
        valmax=maximum_n,
        valinit=initial_n,
        valstep=1,
    )
    speed_slider_axes = figure.add_axes((0.15, 0.06, 0.7, 0.04))
    speed_slider = Slider(
        speed_slider_axes,
        "Speed",
        valmin=0.1,
        valmax=MAX_SPEED,
        valinit=1.0,
    )
    play_button_axes = figure.add_axes((0.02, 0.06, 0.1, 0.06))
    play_button = Button(play_button_axes, "Pause")
    loop_button_axes = figure.add_axes((0.86, 0.06, 0.12, 0.06))
    loop_button = CheckButtons(loop_button_axes, ["Loop"], [False])
    timer = figure.canvas.new_timer(interval=30)

    def advance() -> None:
        nonlocal frame_position, playing
        frame_position += speed_slider.val
        if frame_position >= sample_count:
            if looping:
                frame_position %= sample_count
                trace.clear()
            else:
                frame_position = sample_count - 1
                playing = False
                timer.stop()
                play_button.label.set_text("Play")
        render_frame(int(frame_position))

    def toggle_play(_event) -> None:
        nonlocal playing
        del _event
        playing = not playing
        if playing:
            timer.start()
            play_button.label.set_text("Pause")
        else:
            timer.stop()
            play_button.label.set_text("Play")
        figure.canvas.draw_idle()

    def toggle_loop(_label) -> None:
        nonlocal looping
        del _label
        looping = not looping

    def update_n(value: float) -> None:
        nonlocal frame_position
        n = int(value)
        was_playing = playing
        timer.stop()
        frame_position = 0.0
        trace.clear()
        configure_epicycles(n)
        render_frame(0)
        axes.set_title(f"Fourier epicycles ({n})")
        error_marker.set_data([n], [plotted_rmse[n]])
        error_marker.set_label(f"N = {n}")
        error_axes.legend()
        selected = generate_epicycles(samples, n)
        selected_frequencies = selected["frequency"].astype(int)
        selected_mask = np.isin(frequencies, selected_frequencies)
        included_scatter.set_offsets(
            np.column_stack(
                (
                    frequencies[selected_mask],
                    np.maximum(
                        np.abs(coefficients[selected_mask]),
                        np.finfo(float).tiny,
                    ),
                )
            )
        )
        if was_playing:
            timer.start()

    timer.add_callback(advance)
    play_button.on_clicked(toggle_play)
    loop_button.on_clicked(toggle_loop)
    n_slider.on_changed(update_n)
    timer.start()
    plt.show()


def show_menu(
    initial_quick: bool = False,
) -> tuple[str | None, str, bool]:
    """Show the shape-selection window and return the user's choice."""
    root = tk.Tk()
    root.title("Fourier Epicycle")
    root.resizable(False, False)

    frame = ttk.Frame(root, padding=20)
    frame.grid(sticky="nsew")
    ttk.Label(
        frame,
        text="Fourier Epicycle",
        font=("TkDefaultFont", 16, "bold"),
    ).grid(row=0, column=0, sticky="w")
    ttk.Label(
        frame,
        text="Choose a curve to explore with Fourier epicycles.",
    ).grid(row=1, column=0, sticky="w", pady=(2, 14))

    selection: tuple[str | None, str, bool] = (
        None,
        "",
        initial_quick,
    )
    quick_mode = tk.BooleanVar(root, value=initial_quick)

    def select(mode: str, expression: str = "") -> None:
        nonlocal selection
        expression = expression.strip()
        if mode == "latex" and not expression:
            messagebox.showwarning(
                "LaTeX expression required",
                "Enter a LaTeX expression to render.",
                parent=root,
            )
            return
        selection = (mode, expression, quick_mode.get())
        root.destroy()

    def submit_latex(_event: tk.Event) -> None:
        del _event
        select("latex", latex_entry.get())

    draw_frame = ttk.LabelFrame(frame, text="Draw a shape", padding=12)
    draw_frame.grid(row=2, column=0, sticky="ew", pady=(0, 10))
    ttk.Label(
        draw_frame,
        text="Sketch a curve in the drawing window.",
    ).grid(row=0, column=0, sticky="w")
    ttk.Button(
        draw_frame,
        text="Draw a shape",
        command=lambda: select("draw"),
    ).grid(row=0, column=1, padx=(16, 0))

    latex_frame = ttk.LabelFrame(frame, text="Use LaTeX", padding=12)
    latex_frame.grid(row=3, column=0, sticky="ew")
    latex_entry = ttk.Entry(latex_frame, width=34)
    latex_entry.grid(row=0, column=0, sticky="ew")
    ttk.Button(
        latex_frame,
        text="Render outline",
        command=lambda: select("latex", latex_entry.get()),
    ).grid(row=0, column=1, padx=(8, 0))
    latex_entry.bind("<Return>", submit_latex)

    footer = ttk.Frame(frame)
    footer.grid(row=4, column=0, sticky="ew", pady=(14, 0))
    ttk.Checkbutton(
        footer,
        text="Quick render",
        variable=quick_mode,
    ).pack(side=tk.LEFT)
    ttk.Button(
        footer,
        text="Exit",
        command=root.destroy,
    ).pack(side=tk.RIGHT)

    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
    return selection


def run_menu(initial_quick: bool = False) -> None:
    """Keep presenting the menu after each visualization is closed."""
    quick_mode = initial_quick
    while True:
        mode, expression, quick_mode = show_menu(quick_mode)
        if mode is None:
            return

        if mode == "draw":
            samples = draw_shape()
        else:
            try:
                samples = create_latex_shape(expression)
            except (RuntimeError, ValueError) as error:
                messagebox.showerror("LaTeX rendering failed", str(error))
                continue
        if samples is None:
            continue
        if quick_mode:
            quick_render(samples)
        else:
            animate_shape(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-q",
        "--quick",
        action="store_true",
        help="render the non-animated reconstruction test",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "-d",
        "--draw",
        action="store_true",
        help="open the drawing window",
    )
    source.add_argument(
        "-l",
        "--latex",
        metavar="EXPRESSION",
        help=(
            "draw the outline of a LaTeX math expression instead of a "
            "freehand curve"
        ),
    )
    arguments = parser.parse_args()

    if arguments.draw:
        samples = draw_shape()
    elif arguments.latex is not None:
        samples = create_latex_shape(arguments.latex)
    else:
        run_menu(arguments.quick)
        return

    if samples is not None:
        if arguments.quick:
            quick_render(samples)
        else:
            animate_shape(samples)
    run_menu(arguments.quick)


if __name__ == "__main__":
    main()
