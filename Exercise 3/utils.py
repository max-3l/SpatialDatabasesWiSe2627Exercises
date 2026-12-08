"""Utility functions for Exercise 3: learned indices."""
from __future__ import annotations

import bisect
import html
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from matplotlib.path import Path

# MARK: city data (same generator as in Exercise 1)
rng = np.random.default_rng(0)

# (lon, lat), clockwise from the Danish border.
GERMANY = np.array([
    (8.52, 54.88), (9.91, 54.80), (9.55, 54.51), (10.03, 54.67), (10.13, 54.31),
    (11.13, 54.39), (10.89, 53.96), (11.45, 53.90), (12.52, 54.48), (14.22, 53.93),
    (13.81, 53.86), (14.28, 53.74), (14.12, 52.84), (14.64, 52.58), (14.93, 50.99),
    (14.29, 51.05), (12.09, 50.26), (12.66, 49.43), (13.84, 48.78), (12.75, 48.12),
    (13.01, 47.47), (12.25, 47.74), (11.27, 47.39), (10.43, 47.59), (10.17, 47.27),
    (9.04, 47.82), (7.67, 47.54), (8.23, 48.97), (6.35, 49.46), (5.96, 51.82),
    (7.07, 52.24), (6.68, 52.56), (7.26, 53.00), (7.16, 53.63), (8.02, 53.71),
    (8.25, 53.40), (8.61, 53.88), (9.10, 53.86),
])
GERMANY_PATH = Path(GERMANY)

LON_MIN, LAT_MIN = GERMANY.min(axis=0)
LON_MAX, LAT_MAX = GERMANY.max(axis=0)


def inside_germany(lat, lon):
    return GERMANY_PATH.contains_points(np.c_[lon, lat])


# MARK: sampling
# name: (lat, lon, population in millions, approx.)
CITIES = {
    "Berlin": (52.52, 13.40, 3.7), "Hamburg": (53.55, 9.99, 1.9),
    "München": (48.14, 11.58, 1.5), "Köln": (50.94, 6.96, 1.1),
    "Frankfurt": (50.11, 8.68, 0.77), "Stuttgart": (48.78, 9.18, 0.63),
    "Düsseldorf": (51.23, 6.78, 0.62), "Leipzig": (51.34, 12.37, 0.62),
    "Dortmund": (51.51, 7.47, 0.59), "Essen": (51.46, 7.01, 0.58),
    "Bremen": (53.08, 8.80, 0.57), "Dresden": (51.05, 13.74, 0.56),
}
LAT, LON, POP = map(np.array, zip(*CITIES.values()))


def sample_background(n, rng=rng):
    """Uniform points inside the outline (rejection sampling)."""
    out = np.empty((0, 2))
    while len(out) < n:
        lat = rng.uniform(LAT_MIN, LAT_MAX, 2 * n)
        lon = rng.uniform(LON_MIN, LON_MAX, 2 * n)
        keep = inside_germany(lat, lon)
        out = np.vstack([out, np.c_[lat[keep], lon[keep]]])
    return out[:n]


def sample(n, background=0.15, k=6.0, rng=rng):
    """Return (n, 2) array of (lat, lon)."""
    w = POP / POP.sum()
    sigma_km = k * np.sqrt(POP)            # Berlin ≈ 12 km, Dresden ≈ 4.5 km
    n_bg = rng.binomial(n, background)
    idx = rng.choice(len(w), size=n - n_bg, p=w)
    dlat = rng.normal(0, sigma_km[idx] / 111)
    dlon = rng.normal(0, sigma_km[idx] / (111 * np.cos(np.radians(LAT[idx]))))
    pts = np.c_[LAT[idx] + dlat, LON[idx] + dlon]
    return np.vstack([pts, sample_background(n_bg, rng)])


MAX = 2**16 - 1
KM_PER_DEG = 111.32
LAT_REF = (LAT_MIN + LAT_MAX) / 2                      # ≈ 51°, for the lon scale
HEIGHT_KM = (LAT_MAX - LAT_MIN) * KM_PER_DEG           # Germany's max y extent
UNITS_PER_KM = MAX / HEIGHT_KM                         # same scale on both axes


def to_uint16(pts):
    """(lat, lon) -> (x, y) integers, y growing northward.

    Germany's north-south extent maps to 0..65535; x uses the same units per km,
    so proportions are kept and x only reaches about 47,000.
    """
    x_km = (pts[:, 1] - LON_MIN) * KM_PER_DEG * np.cos(np.radians(LAT_REF))
    y_km = (pts[:, 0] - LAT_MIN) * KM_PER_DEG
    xy = np.c_[x_km, y_km] * UNITS_PER_KM
    return np.clip(np.rint(xy), 0, MAX).astype(np.uint16)


def generate_city_data(n, seed=None):
    """Sample n city points as (x, y) tuples of Python ints on the uint16 grid."""
    pts = to_uint16(sample(n, rng=np.random.default_rng(seed)))
    return [(int(x), int(y)) for x, y in pts]


# MARK: tests
@dataclass
class Test:
    """One row of the test table.

    description: short text of the test case.
    check: runs the test and raises an AssertionError with a helpful message if it fails.
    """
    description: str
    check: Callable[[], None]
    number: int = 0  # assigned by run_tests, used by debug_test


_TESTS: dict[int, Test] = {}


def _mark(ok: bool) -> str:
    return "✅" if ok else "❌"


def _run_test_groups(groups: dict[str, list[Test]]) -> None:
    """Run all tests and show one table per group. Hover over a failed test to see the reason."""
    _TESTS.clear()
    for title, tests in groups.items():
        rows = []
        for test in tests:
            test.number = len(_TESTS) + 1
            _TESTS[test.number] = test
            error = ""
            try:
                test.check()
                ok = True
            except Exception as exc:  # noqa: BLE001 - every failure is shown in the table
                ok = False
                error = f"{type(exc).__name__}: {exc}"
            tip = f' title="{html.escape(error)}"' if error else ""
            rows.append(f'<tr><td>{test.number}</td><td class="test"{tip}>{html.escape(test.description)}</td>'
                        f"<td>{_mark(ok)}</td></tr>")
        display(HTML(
            f"<h4>{html.escape(title)}</h4>"
            "<style>.ex-tests td.test {white-space: normal; max-width: 34em; text-align: left;}"
            ".ex-tests td, .ex-tests th {text-align: center;}</style>"
            '<table class="ex-tests"><thead><tr><th>#</th><th>Test</th><th>Passed</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>'
        ))


def debug_test(number: int) -> None:
    """Run a single test without catching its exception, so the traceback points at the failing line."""
    if number not in _TESTS:
        raise KeyError(f"Unknown test {number}. Run the test table first.")
    test = _TESTS[number]
    print(f"Test {number}: {test.description}\n")
    test.check()
    print("✅ passed")


def _close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


# MARK: Z-curve (solution of Exercise 1, Task 1.1)
def z_curve_index(x: int, y: int) -> int:
    """Interleave the bits of x and y. Within each pair of bits, the bit of y is the more significant one."""
    z = 0
    for i in range(max(x.bit_length(), y.bit_length())):
        z |= ((x >> i) & 1) << (2 * i)
        z |= ((y >> i) & 1) << (2 * i + 1)
    return z


def generate_city_keys(n: int, seed: int | None = None) -> tuple[list[tuple[int, int]], list[int]]:
    """Sample n city points and return the points and their sorted, unique Z-curve keys."""
    points = generate_city_data(n, seed=seed)
    keys = sorted({z_curve_index(x, y) for x, y in points})
    return points, keys


# MARK: counting accesses
class CountingList(Sequence):
    """A read-only list that counts how often an element is accessed with `[]`.

    Wrap the sorted keys in it to measure how many keys a search inspects.
    """

    def __init__(self, values: Sequence[int]):
        self._values = list(values)
        self.accesses = 0

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, index):
        if isinstance(index, slice):
            values = self._values[index]
            self.accesses += len(values)
            return values
        self.accesses += 1
        return self._values[index]

    def __iter__(self):
        for value in self._values:
            self.accesses += 1
            yield value

    def reset(self) -> None:
        self.accesses = 0


def evaluate_lookups(keys: Sequence[int], queries: Sequence[int],
                     methods: dict[str, Callable[[Sequence[int], int], int]],
                     sizes: dict[str, str] | None = None,
                     windows: dict[str, Callable[[int], tuple[int, int]]] | None = None,
                     plot: bool = True) -> dict[str, float]:
    """Run every lookup method on all queries and compare the number of inspected keys.

    Each method is called as `method(counting_keys, query)` and must return the lower bound position of
    `query`, i.e., the position of the first key that is greater than or equal to `query`.
    `sizes` gives the index size and `windows` the search window function of a method, if it has one.
    Shows a table and, if `plot` is set, a bar chart. Returns the average number of inspected keys per method.
    """
    counting = CountingList(keys)
    sizes, windows = sizes or {}, windows or {}
    rows, averages = [], {}
    for name, method in methods.items():
        accesses, correct = [], 0
        for query in queries:
            counting.reset()
            try:
                position = method(counting, query)
            except Exception:  # noqa: BLE001 - a crash counts as a wrong answer
                position = None
            accesses.append(counting.accesses)
            correct += position == bisect.bisect_left(keys, query)
        averages[name] = float(np.mean(accesses))
        window = f"{np.mean([hi - lo for lo, hi in map(windows[name], queries)]):,.1f}" if name in windows else "–"
        rows.append(
            f"<tr><td style='text-align:left'>{html.escape(name)}</td><td>{np.mean(accesses):.1f}</td>"
            f"<td>{np.max(accesses)}</td><td>{window}</td><td>{correct / len(queries):.1%}</td>"
            f"<td>{html.escape(sizes.get(name, '–'))}</td></tr>"
        )
    display(HTML(
        "<table><thead><tr><th style='text-align:left'>Method</th><th>Avg. inspected keys</th>"
        "<th>Max. inspected keys</th><th>Avg. window</th><th>Correct</th><th>Index size</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    ))
    if not plot:
        return averages
    fig, ax = plt.subplots(figsize=(10, 0.5 + 0.55 * len(averages)))
    names = list(averages)[::-1]
    ax.barh(names, [averages[name] for name in names], color="#2a6fdb")
    for i, name in enumerate(names):
        ax.annotate(f"{averages[name]:.1f}", (averages[name], i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Average number of inspected keys per lookup (log scale)")
    ax.set_title(f"{len(queries):,} lookups on {len(keys):,} keys")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    plt.show()
    return averages


# MARK: plots
def plot_cdf(keys: Sequence[int], predictors: dict[str, Callable[[int], float]] | None = None,
             title: str = "Sorted Z-curve keys") -> None:
    """Plot the position of every key over the key (the scaled CDF) and, if given, the predicted positions
    of some models. The lower plot shows the error (true position − predicted position) of every model."""
    predictors = predictors or {}
    keys_array = np.asarray(keys, dtype=float)
    positions = np.arange(len(keys))
    rows = 2 if predictors else 1
    fig, axes = plt.subplots(rows, 1, figsize=(11, 4 * rows), sharex=True, squeeze=False)
    ax = axes[0, 0]
    ax.plot(keys_array, positions, color="black", linewidth=1.5, label="true position (n · CDF)")
    for (name, predict), color in zip(predictors.items(), _PALETTE):
        predictions = np.array([predict(key) for key in keys])
        ax.plot(keys_array, predictions, color=color, linewidth=1, label=name)
        axes[1, 0].plot(keys_array, positions - predictions, color=color, linewidth=1, label=name)
    ax.set_ylabel("Position in the sorted array")
    ax.set_title(title)
    ax.legend(loc="upper left")
    if predictors:
        axes[1, 0].axhline(0, color="black", linewidth=0.8)
        axes[1, 0].set_ylabel("Error: true − predicted position")
        axes[1, 0].legend(loc="upper left")
    axes[-1, 0].set_xlabel("Z-curve key")
    for a in axes[:, 0]:
        a.grid(alpha=0.3)
    plt.show()


def plot_models_in_space(points: Sequence[tuple[int, int]], model_of_point: Callable[[tuple[int, int]], int],
                         title: str = "Points colored by their second-stage model") -> None:
    """Color every point by the id of the model that is responsible for it."""
    pts = np.asarray(points)
    ids = np.array([model_of_point(tuple(int(v) for v in p)) for p in points])
    colors = np.array(_PALETTE)[ids % len(_PALETTE)]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.scatter(pts[:, 0], pts[:, 1], s=2, c=colors, linewidths=0)
    ax.set_aspect("equal")
    ax.set_xlim(0, 2**16)
    ax.set_ylim(0, 2**16)
    ax.set_title(f"{title}\n({len(set(ids.tolist()))} distinct models are used)")
    plt.show()


def plot_absent_keys(keys: Sequence[int], index, absent_keys: Sequence[int], zoom: int = 30) -> None:
    """Show the lookups of absent keys with a learned index that has the methods `predict`, `window` and
    `lower_bound`. The upper plot compares the returned position with the correct lower bound of every absent
    key. The lower plot shows the predicted position and the search window of every key around the first
    `zoom` stored keys."""
    n = len(keys)
    zoom = min(zoom, n - 1)
    queries = sorted(absent_keys)
    correct = np.array([bisect.bisect_left(keys, query) for query in queries])
    result = np.array([index.lower_bound(query) for query in queries])
    queries = np.array(queries, dtype=float)
    wrong = result != correct
    positions = np.arange(n)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 9.5), height_ratios=[1, 1.15])

    def draw_lookups(ax, selected, size):
        ok, bad = selected & ~wrong, selected & wrong
        ax.vlines(queries[bad], result[bad], correct[bad], color=_WRONG, linewidth=0.8, alpha=0.6)
        ax.scatter(queries[ok], correct[ok], s=size, facecolors="white", edgecolors=_INK, linewidths=min(size / 14, 1.2),
                   zorder=3, label=f"absent key, correct result ({int(ok.sum()):,})")
        ax.scatter(queries[bad], result[bad], s=size * 1.3, marker="x", color=_WRONG, linewidths=1.5, zorder=4,
                   label=f"absent key, wrong result ({int(bad.sum()):,}), with a line to its correct lower bound")

    # Upper plot: all lookups on the whole array.
    top.step(np.asarray(keys, dtype=float), positions, where="pre", color=_INK, linewidth=1.5,
             label="correct lower bound")
    draw_lookups(top, np.ones(len(queries), dtype=bool), 10)
    top.set_title(f"Lookups of {len(queries):,} absent keys: {int(wrong.sum()):,} return a wrong lower bound",
                  loc="left")

    # Lower plot: the predictions and search windows of all keys around the first stored keys.
    padding = (keys[zoom] - keys[0]) * 0.03
    grid = np.unique(np.linspace(keys[0] - padding, keys[zoom] + padding, 3000).astype(np.int64))
    grid = grid[grid >= 0]
    windows = np.array([index.window(int(key)) for key in grid], dtype=float)
    predictions = np.array([index.predict(int(key)) for key in grid])
    bottom.fill_between(grid, windows[:, 0], windows[:, 1], step="mid", color=_MODEL, alpha=0.25, linewidth=0,
                        label="search window of the key")
    jumps = np.flatnonzero(np.abs(np.diff(predictions)) > 0.5) + 1  # do not connect the lines of two models
    for part_keys, part_predictions in zip(np.split(grid, jumps), np.split(predictions, jumps)):
        bottom.plot(part_keys, part_predictions, color=_MODEL, linewidth=2)
    bottom.plot([], [], color=_MODEL, linewidth=2, label="predicted position of the key (0 if its model has no keys)")
    bottom.step(np.asarray(keys[:zoom + 1], dtype=float), positions[:zoom + 1], where="pre", color=_INK,
                linewidth=1.2, label="correct lower bound")
    bottom.scatter(keys[:zoom + 1], positions[:zoom + 1], s=16, color=_INK, zorder=3, label="stored key")
    draw_lookups(bottom, (queries >= grid[0]) & (queries <= grid[-1]), 60)
    bottom.set_xlim(grid[0], grid[-1])
    bottom.set_ylim(-1.5, zoom + 2)
    bottom.set_title(f"Zoom: predicted positions and search windows around the first {zoom} stored keys",
                     loc="left")
    bottom.set_xlabel("Z-curve key")

    top.axvspan(grid[0], grid[-1], color=_MUTED, alpha=0.15, linewidth=0)
    top.annotate("zoom below", (grid[-1], n * 0.5), xytext=(6, 0), textcoords="offset points", color=_MUTED,
                 va="center")
    for ax in (top, bottom):
        ax.set_ylabel("Position in the sorted array")
        ax.legend(loc="upper left", facecolor="white", framealpha=1, edgecolor="none")
        ax.grid(alpha=0.3)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    plt.show()


_PALETTE = list(plt.get_cmap("tab10").colors) + list(plt.get_cmap("Dark2").colors)
_INK, _MUTED, _MODEL, _WRONG = "#191919", "#666666", "#257de0", "#dc3c3d"


# MARK: exercise 3 tests
LECTURE_KEYS = [0, 1, 3, 8, 10, 12, 15]


def _city_keys():
    if "_cache" not in _city_keys.__dict__:
        _, keys = generate_city_keys(4000, seed=11)
        _, other = generate_city_keys(1000, seed=12)
        stored = set(keys)
        absent = sorted({k for k in other if k not in stored} | {0, keys[0] - 1, keys[-1] + 1, 2**32})
        absent = [k for k in absent if k >= 0]
        _city_keys._cache = (keys, absent)
    return _city_keys._cache


def _assert_lower_bounds(lower_bound: Callable[[int], int], keys: Sequence[int], queries: Sequence[int]) -> None:
    for query in queries:
        got, expected = lower_bound(query), bisect.bisect_left(keys, query)
        assert got == expected, f"lower_bound({query}) returned {got}, expected {expected}"


def _close_rel(a: float, b: float, tol: float = 1e-6) -> bool:
    """Relative comparison for the small slopes and intercepts of a CDF model."""
    return abs(float(a) - float(b)) <= tol * abs(float(b)) + 1e-15


def _exact_cdf_line(keys: Sequence[int], positions: Sequence[int], n: int) -> tuple[float, float]:
    """Least squares line through (key, position / n), computed with exact integer arithmetic."""
    m = len(keys)
    sum_x, sum_y = sum(keys), sum(positions)
    sum_xx, sum_xy = sum(x * x for x in keys), sum(x * y for x, y in zip(keys, positions))
    numerator, denominator = m * sum_xy - sum_x * sum_y, m * sum_xx - sum_x * sum_x
    slope = Fraction(numerator, denominator) / n
    intercept = Fraction(sum_y, m * n) - slope * Fraction(sum_x, m)
    return float(slope), float(intercept)


def _linear_model_tests(LinearModel) -> list[Test]:
    def lecture_example():
        model = LinearModel().fit(LECTURE_KEYS, list(range(7)), 7)
        assert model is not None, "fit must return the model itself (return self)"
        assert not (_close(model.slope, 0.37) and _close(model.intercept, 0.41)), \
            "got slope 0.37 and intercept 0.41: fit the CDF values positions / n, not the positions"
        assert _close_rel(model.slope, 0.37 / 7) and _close_rel(model.intercept, 0.41 / 7), \
            f"expected slope 0.0529 and intercept 0.0586, got {model.slope} and {model.intercept}"

    def lecture_positions():
        model = LinearModel().fit(LECTURE_KEYS, list(range(7)), 7)
        assert model.n == 7, f"fit must store n in self.n, expected 7, got {model.n}"
        for key, expected in [(0, 0.41), (8, 3.37), (15, 5.96)]:
            got = model.predict(key)
            assert _close(got, expected), f"predict({key}) returned {got}, expected {expected}"

    def part_of_array():
        model = LinearModel().fit([10, 20, 30], [5, 6, 7], 10)
        assert _close_rel(model.slope, 0.01) and _close_rel(model.intercept, 0.4), \
            f"expected slope 0.01 and intercept 0.4, got {model.slope} and {model.intercept}"
        assert _close(model.predict(20), 6.0), f"predict(20) returned {model.predict(20)}, expected 6"

    def single_key():
        model = LinearModel().fit([42], [17], 20)
        assert _close(model.slope, 0.0) and _close_rel(model.intercept, 0.85), \
            f"expected slope 0 and intercept 17 / 20 = 0.85, got {model.slope} and {model.intercept}"

    def empty():
        for n in (0, 20):
            model = LinearModel().fit([], [], n)
            assert _close(model.slope, 0.0) and _close(model.intercept, 0.0), \
                f"expected slope 0 and intercept 0, got {model.slope} and {model.intercept}"

    def large_keys():
        keys, _ = _city_keys()
        n = len(keys)
        model = LinearModel().fit(keys, range(n), n)
        slope, intercept = _exact_cdf_line(keys, range(n), n)
        assert _close_rel(model.slope, slope, 1e-4) and _close_rel(model.intercept, intercept, 1e-4), \
            f"expected slope {slope} and intercept {intercept}, got {model.slope} and {model.intercept}"

    return [
        Test("Lecture example [0, 1, 3, 8, 10, 12, 15]: F(x) = 0.0529 x + 0.0586", lecture_example),
        Test("Lecture example: fit stores n, predict returns the position n · F(x) = 0.37 x + 0.41",
             lecture_positions),
        Test("Keys of a part of the array (n = 10) on a line are fitted exactly", part_of_array),
        Test("A single key: slope 0, intercept = its position / n", single_key),
        Test("No keys: slope 0, intercept 0", empty),
        Test("4,000 Z-curve keys (large values) are fitted correctly", large_keys),
    ]


def _error_bound_tests(LinearModel, compute_error_bounds, search_window) -> list[Test]:
    def lecture_bounds():
        model = LinearModel()
        model.slope, model.intercept, model.n = 0.37 / 7, 0.41 / 7, 7
        err_min, err_max = compute_error_bounds(model, LECTURE_KEYS, list(range(7)))
        assert _close(err_min, -0.41) and _close(err_max, 0.48), \
            f"expected (-0.41, 0.48), got ({err_min}, {err_max})"

    def no_keys():
        model = LinearModel()
        model.slope, model.intercept, model.n = 1.0, 3.0, 1
        bounds = tuple(compute_error_bounds(model, [], []))
        assert bounds == (0.0, 0.0), f"expected (0.0, 0.0), got {bounds}"

    def window_basic():
        got = tuple(search_window(2.3, -0.41, 0.48, 7))
        assert got == (1, 4), f"search_window(2.3, -0.41, 0.48, 7) returned {got}, expected (1, 4)"

    def window_clamped():
        got = tuple(search_window(-5.0, -1.0, 1.0, 7))
        assert got == (0, 0), f"search_window(-5.0, -1.0, 1.0, 7) returned {got}, expected (0, 0)"
        got = tuple(search_window(6.6, -1.0, 2.0, 7))
        assert got == (5, 7), f"search_window(6.6, -1.0, 2.0, 7) returned {got}, expected (5, 7)"
        got = tuple(search_window(50.0, -2.0, 2.0, 7))
        assert got == (7, 7), f"search_window(50.0, -2.0, 2.0, 7) returned {got}, expected (7, 7)"

    return [
        Test("Error bounds of the lecture example: (-0.41, 0.48)", lecture_bounds),
        Test("Error bounds without keys: (0.0, 0.0)", no_keys),
        Test("Window around a prediction", window_basic),
        Test("Windows are clamped to [0, n]", window_clamped),
    ]


def _learned_index_tests(LearnedIndex) -> list[Test]:
    def stored():
        keys, _ = _city_keys()
        index = LearnedIndex(keys)
        _assert_lower_bounds(index.lower_bound, keys, keys)

    def absent():
        keys, absent_keys = _city_keys()
        index = LearnedIndex(keys)
        _assert_lower_bounds(index.lower_bound, keys, absent_keys)

    return [
        Test("Learned index finds all 4,000 stored keys", stored),
        Test("Learned index returns the lower bound for absent keys (also below the minimum, above the maximum)",
             absent),
    ]


def _rmi_tests(RecursiveModelIndex) -> list[Test]:
    def routing():
        keys, absent_keys = _city_keys()
        rmi = RecursiveModelIndex(keys, num_models=50)
        ids = [rmi.model_id(key) for key in sorted(keys + absent_keys)]
        assert all(0 <= i < 50 for i in ids), "model_id must lie in [0, num_models)"
        assert ids == sorted(ids), "model_id must not decrease for increasing keys"
        assert len(set(ids)) > 1, "all keys are routed to the same model"

    def bounds():
        keys, _ = _city_keys()
        rmi = RecursiveModelIndex(keys, num_models=50)
        assert len(rmi.models) == 50 and len(rmi.bounds) == 50, \
            f"expected 50 models and 50 error bounds, got {len(rmi.models)} and {len(rmi.bounds)}"
        errors: dict[int, list[float]] = {}
        for position, key in enumerate(keys):
            model_id = rmi.model_id(key)
            errors.setdefault(model_id, []).append(position - rmi.models[model_id].predict(key))
        for model_id in range(50):
            expected = (min(errors[model_id]), max(errors[model_id])) if model_id in errors else (0.0, 0.0)
            got = tuple(rmi.bounds[model_id])
            assert _close(got[0], expected[0]) and _close(got[1], expected[1]), \
                f"model {model_id} has the error bounds {got}, expected {expected}"

    def one_model_like_linear():
        keys, _ = _city_keys()
        rmi = RecursiveModelIndex(keys, num_models=1)
        _assert_lower_bounds(rmi.lower_bound, keys, keys[::7])

    def stored(m):
        def check():
            keys, _ = _city_keys()
            rmi = RecursiveModelIndex(keys, num_models=m)
            _assert_lower_bounds(rmi.lower_bound, keys, keys)
        return check

    def smaller_windows():
        keys, _ = _city_keys()
        rmi = RecursiveModelIndex(keys, num_models=100)
        widths = [hi - lo for lo, hi in map(rmi.window, keys)]
        assert np.mean(widths) < 400, \
            f"the average window has {np.mean(widths):.0f} positions, expected < 400 (a single linear model: ~1,300)"

    return [
        Test("model_id stays in range and is monotone", routing),
        Test("Each model stores the error bounds of the keys routed to it, (0.0, 0.0) without keys", bounds),
        Test("RMI with a single second-stage model finds stored keys", one_model_like_linear),
        Test("RMI with 100 models finds all stored keys", stored(100)),
        Test("RMI with 2,000 models (many of them empty) finds all stored keys", stored(2000)),
        Test("RMI with 100 models has small search windows", smaller_windows),
    ]


def _exponential_tests(exponential_search) -> list[Test]:
    def from_true_position():
        keys, _ = _city_keys()
        for key in keys[::13]:
            position = bisect.bisect_left(keys, key)
            got = exponential_search(keys, key, position)
            assert got == position, f"exponential_search(keys, {key}, {position}) returned {got}"

    def from_wrong_positions():
        keys, _ = _city_keys()
        rng = np.random.default_rng(3)
        n = len(keys)
        for key in keys[::11]:
            for start in [0, n, int(rng.integers(0, n + 1))]:
                got, expected = exponential_search(keys, key, start), bisect.bisect_left(keys, key)
                assert got == expected, f"exponential_search(keys, {key}, start={start}) returned {got}, " \
                                        f"expected {expected}"

    def absent():
        keys, absent_keys = _city_keys()
        rng = np.random.default_rng(4)
        for key in absent_keys:
            start = int(rng.integers(0, len(keys) + 1))
            got, expected = exponential_search(keys, key, start), bisect.bisect_left(keys, key)
            assert got == expected, f"exponential_search(keys, {key}, start={start}) returned {got}, " \
                                    f"expected {expected}"

    def cheap():
        keys, _ = _city_keys()
        counting = CountingList(keys)
        position = 2000
        got = exponential_search(counting, keys[position], position)
        assert got == position, f"exponential_search returned {got}, expected {position}"
        assert counting.accesses <= 4, \
            f"{counting.accesses} keys inspected although the start position is correct (expected at most 4)"
        counting.reset()
        got = exponential_search(counting, keys[position], position + 1000)
        assert got == position, f"exponential_search returned {got}, expected {position}"
        assert counting.accesses <= 2 * 10 + 4, \
            f"{counting.accesses} keys inspected for an error of 1,000 positions (expected at most 24)"

    return [
        Test("Finds stored keys when the start position is correct", from_true_position),
        Test("Finds stored keys from wrong start positions (including 0 and n)", from_wrong_positions),
        Test("Returns the lower bound for absent keys", absent),
        Test("Inspects O(log |error|) keys", cheap),
    ]


def run_all_tests(LinearModel=None, compute_error_bounds=None, search_window=None, LearnedIndex=None,
                  RecursiveModelIndex=None, exponential_search=None) -> None:
    """Run the tests of all tasks whose implementation is passed."""
    groups: dict[str, list[Test]] = {}
    if LinearModel is not None:
        groups["Task 3.1: Linear model"] = _linear_model_tests(LinearModel)
    if None not in (LinearModel, compute_error_bounds, search_window):
        groups["Task 3.2: Error bounds and search window"] = _error_bound_tests(
            LinearModel, compute_error_bounds, search_window)
    if LearnedIndex is not None:
        groups["Tasks 3.1 + 3.2: Learned index"] = _learned_index_tests(LearnedIndex)
    if RecursiveModelIndex is not None:
        groups["Task 3.3: Recursive model index"] = _rmi_tests(RecursiveModelIndex)
    if exponential_search is not None:
        groups["Task 3.4: Exponential search"] = _exponential_tests(exponential_search)
    _run_test_groups(groups)
