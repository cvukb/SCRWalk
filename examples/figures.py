"""Draws every figure of the README: python examples/figures.py [name ...]"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scrwalk as sw
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from PIL import Image

IMAGES = Path(__file__).resolve().parents[1] / "docs" / "images"
HOLES = [(-0.5, -0.45, 0.25), (0.35, 0.4, 0.25)]  # the complex of the 2022 example
ONE, MORE, FILL, MESH, TEXT = "#1F5FBF", "#D9480F", "#E9EDF3", "#C3CBD6", "#5A6270"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
    }
)


def draw_mesh(ax: plt.Axes, c: sw.Complex, mesh: float = 0.3) -> LineCollection:
    """Draws the complex and returns the (empty) collection that will hold the chain."""
    triangles, edges = c.points[c.cofaces], c.points[c.faces]
    keep = np.ptp(triangles, axis=1).max(1) < 0.5 * np.ptp(c.points)  # a torus wraps around
    ax.add_collection(PolyCollection(triangles[keep], facecolors=FILL, edgecolors="none", rasterized=True))
    keep = np.ptp(edges, axis=1).max(1) < 0.5 * np.ptp(c.points)
    ax.add_collection(LineCollection(edges[keep], colors=MESH, linewidths=mesh, rasterized=True))
    chain = LineCollection([], capstyle="round", zorder=3)
    ax.add_collection(chain)
    margin = 0.03 * np.ptp(c.points)
    ax.set(
        xlim=(c.points[:, 0].min() - margin, c.points[:, 0].max() + margin),
        ylim=(c.points[:, 1].min() - margin, c.points[:, 1].max() + margin),
        aspect="equal",
    )
    ax.axis("off")
    return chain


def set_chain(chain: LineCollection, c: sw.Complex, z: np.ndarray, width: float = 1.8) -> None:
    used = np.flatnonzero(z)
    segments = c.points[c.faces[used]]
    used, segments = (a[np.ptp(segments, axis=1).max(1) < 0.5 * np.ptp(c.points)] for a in (used, segments))
    size = np.abs(z[used])
    chain.set_segments(segments)
    chain.set_color(np.where(size == 1, ONE, MORE))
    chain.set_linewidth(width * np.where(size == 1, 1, 1.5))


def rips() -> tuple[sw.Complex, np.ndarray]:
    c = sw.Complex.rips(300, 0.3, HOLES, seed=16)
    return c, c.hole_cycles()


def annealing() -> Figure:
    c, cycles = rips()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), width_ratios=[1, 1, 1.05], layout="constrained")
    hot = [sw.Walk(c, 1, z, seed=3 + i).advance(0.25).state[0].copy() for i, z in enumerate(cycles)]
    results = [c.anneal(z, restarts=64, steps=300_000, t0=1, alpha=0.99999, seed=5 + i) for i, z in enumerate(hot)]
    for ax, states, title in (
        (axes[0], hot, "After the walk"),
        (axes[1], [b[np.abs(b).sum(1).argmin()] for b, _ in results], "After annealing"),
    ):
        for state in states:
            set_chain(draw_mesh(ax, c, 0.15), c, state)
        ax.set_title(title)
    energy = results[0][1]
    x = np.linspace(0, 300, energy.shape[1])
    axes[2].plot(x, energy.T, color=ONE, lw=0.5, alpha=0.2)
    axes[2].plot(x, np.median(energy, 0), color=ONE, lw=2)
    axes[2].set(
        title="64 restarts in parallel (line: median)",
        xlabel="Annealing steps (thousands)",
        yscale="log",
        ylabel="Length of the cycle (edges)",
    )
    axes[2].set_yticks([5, 10, 20, 50, 100, 200, 500], ["5", "10", "20", "50", "100", "200", "500"])
    axes[2].set_ylim(energy.min() * 0.85, energy.max() * 1.2)
    axes[2].minorticks_off()
    print("lengths", [int(np.abs(h).sum()) for h in hot], [int(np.abs(b).sum(1).min()) for b, _ in results])
    return fig


def torus() -> Figure:
    c = sw.Complex.torus(48, 48)
    walk = sw.Walk(c, 2000, c.disc(15), seed=2)
    times = [0, 2, 20, 60]
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.35), layout="constrained")
    for column, time in enumerate(times):
        walk.advance(time - walk.time)
        set_chain(draw_mesh(axes[0, column], c), c, walk.state[0], 1.5)
        axes[0, column].set_title(f"t = {time}")
        ax = axes[1, column]
        draw_mesh(ax, c, 0)
        presence = (walk.state != 0).mean(0)
        segments = c.points[c.faces]
        near = np.ptp(segments, axis=1).max(1) < 0.5 * np.ptp(c.points)
        image = LineCollection(segments[near], cmap="Blues", array=presence[near], clim=(0, 0.3), linewidths=1.6)
        ax.add_collection(image)
        print("torus", time, np.abs(walk.state).sum(1).mean(), (walk.state == 0).all(1).mean())
    fig.colorbar(image, ax=axes[1], label="Probability that\nan edge is used", shrink=0.9, extend="max")
    axes[0, 0].text(-0.06, 0.5, "One chain", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.06, 0.5, "2000 chains", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
    return fig


def mean_field() -> Figure:
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.8), layout="constrained")
    times = np.linspace(0, 6, 25)
    styles = ((0.05, "#8FB4E8", "o"), (0.3, ONE, "s"), (0.9, "#0B2A5B", "^"))
    c = sw.Complex.linial_meshulam(80)
    for density, color, marker in styles:
        walk = sw.Walk(c, 32, density=density, seed=1, rate_scale=1 / 80)
        used = []
        for t in times:
            walk.advance(t - walk.time)
            used.append(1 - walk.law()[:, 0])
        used = np.array(used)
        fine = np.linspace(0, 6, 121)
        left.plot(fine, [1 - sw.mean_field(density, t)[8] for t in fine], color=color, lw=1.5)
        left.errorbar(
            times,
            used.mean(1),
            2 * used.std(1) / np.sqrt(32),
            fmt=marker,
            ms=3.5,
            color=color,
            lw=1,
            label=f"started at {density:g}",
        )
    left.set(
        title="80 vertices (marks) and the limit equation (lines)",
        xlabel="Time, in units of 1/n",
        ylabel="Fraction of edges in the cycle",
        ylim=(0, 0.95),
    )
    left.legend()
    sizes = [10, 14, 20, 28, 40, 56, 80, 112]
    mean, error = [], []
    for n in sizes:
        c = sw.Complex.linial_meshulam(n)
        walk = sw.Walk(c, 64, density=0.37, seed=4, rate_scale=1 / n).advance(5)
        samples = []
        for _ in range(20):
            alive = np.abs(walk.advance(0.5).state).any(1)
            samples.append(np.where(alive, 1 - walk.law()[:, 0], np.nan))
        per_chain = np.nanmean(samples, 0)
        mean.append(np.nanmean(per_chain))
        error.append(2 * np.nanstd(per_chain) / np.sqrt(np.isfinite(per_chain).sum()))
    limit = 1 - sw.mean_field(0.37, 40)[8]
    right.axhline(limit, color=MORE, lw=1.5)
    right.errorbar([1 / n for n in sizes], mean, error, fmt="s", ms=4, color=ONE, lw=1)
    right.set(
        title=f"Long-lived state (line: limit equation, {limit:.4f})",
        xlabel="Number of vertices n (scale 1/n)",
        ylabel="Fraction of edges in the cycle",
        xlim=(0, 0.104),
    )
    right.set_xticks([0, *(1 / n for n in (112, 56, 28, 20, 14, 10))], ["∞", "112", "56", "28", "20", "14", "10"])
    print("mean field", dict(zip(sizes, np.round(mean, 4), strict=True)), limit)
    return fig


def engines() -> Figure:
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.8), layout="constrained")
    c = sw.Complex.linial_meshulam(12, 0.6, seed=3)
    start = sum(c.boundary(t) for t in range(6))
    exact = c.expected(start, 0.1)
    chains = 200_000
    for i, (engine, label, color, marker) in enumerate(
        (
            ("rejection", "rejection (exact)", ONE, "o"),
            ("gillespie", "Gillespie (exact)", "#6B7280", "s"),
            ("tau_leap", "tau-leaping, step 0.0005", MORE, "^"),
        )
    ):
        z = sw.Walk(c, chains, start, seed=i).advance(0.1, engine, 0.0005).state
        score = (z.mean(0) - exact) / (z.std(0) / np.sqrt(chains))
        left.plot(np.sort(score), (np.arange(len(score)) + 0.5) / len(score), marker, ms=3, color=color, label=label)
    x = np.linspace(-3.3, 3.3, 200)
    from scipy.stats import norm

    left.plot(x, norm.cdf(x), color="black", lw=1, label="perfect sampler")
    left.set(
        title="Mean of each edge against exp(−tL)", xlabel="Error, in standard errors", ylabel="Fraction of edges below"
    )
    left.legend(loc="lower right", handletextpad=0.3)
    left.set_xlim(-4.5, 7)
    c = sw.Complex.linial_meshulam(20)
    chains, steps = 40_000, np.array([0.5, 0.25, 0.1, 0.05, 0.025, 0.01])
    law = sw.Walk(c, chains, density=0.3, seed=9, rate_scale=1 / 20).advance(2).law().mean(0)
    noise = (
        np.abs(
            sw.Walk(c, chains, density=0.3, seed=99, rate_scale=1 / 20).advance(2, "gillespie").law().mean(0) - law
        ).sum()
        / 2
    )
    gaps = [
        np.abs(
            sw.Walk(c, chains, density=0.3, seed=10, rate_scale=1 / 20).advance(2, "tau_leap", h).law().mean(0) - law
        ).sum()
        / 2
        for h in steps
    ]
    right.loglog(steps, gaps, "^-", color=MORE, ms=5)
    right.axhline(noise, color=TEXT, lw=1, ls="--")
    right.text(0.5, noise * 1.15, "two exact engines (sampling noise)", color=TEXT, ha="right", va="bottom", fontsize=8)
    right.set(
        title="The step of tau-leaping sets its error",
        xlabel="Time step",
        ylabel="Distance to the exact law\nof a coefficient",
        ylim=(min(noise, *gaps) / 3, max(gaps) * 2),
    )
    right.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
    right.minorticks_off()
    right.text(0.03, gaps[4] * 1.8, "tau-leaping", color=MORE, ha="right", fontsize=8)
    print("tau gaps", dict(zip(steps, np.round(gaps, 5), strict=True)), "noise", noise)
    return fig


def filling(c: sw.Complex, states: np.ndarray) -> np.ndarray:
    """Heights h of mean zero with z = harmonic part + boundary(h), one row per chain (docs/PROOF.md, part A)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import splu

    index = {tuple(f): i for i, f in enumerate(c.faces.tolist())}
    rows, columns, values = [], [], []
    for t in range(len(c.cofaces)):
        boundary = c.boundary(t)
        for e in [index[pair] for pair in combinations(c.cofaces[t].tolist(), 2)]:
            rows.append(e), columns.append(t), values.append(float(boundary[e]))
    d = csr_matrix((values, (rows, columns)), (len(c.faces), len(c.cofaces)))
    laplacian = (d.T @ d).tolil()
    laplacian[0, :] = 0
    laplacian[0, 0] = 1  # heights are defined up to a constant on a closed surface
    solver = splu(laplacian.tocsc())
    orientation = solver.solve(np.eye(1, len(c.cofaces))[0])  # the coherent orientation of the surface, +1 or -1
    right = np.asarray(d.T @ states.T.astype(float))
    right[0] = 0
    h = solver.solve(right).T
    return h - (h @ orientation)[:, None] * orientation / len(orientation)


def flat_norm() -> Figure:
    """Conjecture 33 of the article: the area swept stays bounded while the length explodes."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.8), layout="constrained")
    for size, color, marker in ((16, "#8FB4E8", "o"), (32, ONE, "s"), (64, "#0B2A5B", "^")):
        c = sw.Complex.torus(size, size)
        walk = sw.Walk(c, 200, c.disc(0.3 * size), seed=3, rate_scale=size**2)
        times, area, length = np.linspace(0, 0.1, 11), [], []
        for t in times:
            walk.advance(t - walk.time, "gillespie")
            h = filling(c, walk.state)
            area.append(np.sqrt((h**2).mean(1)))
            length.append(np.abs(walk.state).sum(1) / size)
        for ax, values in ((left, np.array(area)), (right, np.array(length))):
            ax.errorbar(
                times,
                values.mean(1),
                2 * values.std(1) / np.sqrt(200),
                fmt=marker + "-",
                ms=3.5,
                lw=1.2,
                color=color,
                label=f"{size} × {size} vertices",
            )
        print("flat", size, np.round(np.mean(area, 1), 4), np.round(np.mean(length, 1), 2))
    left.set(
        title="The filling stays bounded",
        xlabel="Time (diffusive scale)",
        ylabel="Filling of the cycle\n(root mean square height)",
        ylim=(0, 0.55),
    )
    right.set(
        title="The length explodes with the mesh",
        xlabel="Time (diffusive scale)",
        ylabel="Length of the cycle\n(torus side = 1)",
        ylim=(0, None),
    )
    left.legend(loc="lower left")
    return fig


def animation() -> None:
    """One chain on the complex with two holes: it wanders, then annealing tightens it."""
    c, cycles = rips()
    fig, ax = plt.subplots(figsize=(4.2, 4.4), dpi=120)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.93)
    chains = [draw_mesh(ax, c, 0.15) for _ in cycles]
    title = ax.set_title("")
    walks = [sw.Walk(c, 1, z, seed=3 + i) for i, z in enumerate(cycles)]
    frames = [(0.0, [w.state[0].copy() for w in walks], "start")] * 6
    for t in np.geomspace(0.002, 0.25, 45):
        frames.append((t, [w.advance(t - w.time).state[0].copy() for w in walks], "walk"))
    hot = [w.state[0].copy() for w in walks]
    for steps in np.linspace(5000, 200_000, 50).astype(int):  # same seed: each run prolongs the previous one
        frames.append(
            (
                steps,
                [c.anneal(z, 1, int(steps), t0=1, alpha=0.99999, seed=5 + i)[0][0] for i, z in enumerate(hot)],
                "annealing",
            )
        )
    frames += [frames[-1]] * 14

    fig.canvas.draw()  # the mesh never changes: draw it once
    background = fig.canvas.copy_from_bbox(fig.bbox)
    images = []
    for value, states, phase in frames:
        fig.canvas.restore_region(background)
        for chain, z in zip(chains, states, strict=True):
            set_chain(chain, c, z, 2.2)
            ax.draw_artist(chain)
        length = sum(int(np.abs(z).sum()) for z in states)
        title.set_text(
            {
                "start": "Two cycles around the holes",
                "walk": f"Random walk, t = {value:.3f}",
                "annealing": "Annealing, best cycle so far",
            }[phase]
            + f"  ·  {length} edges"
        )
        ax.draw_artist(title)
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(48))
    images[0].save(IMAGES / "walk.gif", save_all=True, append_images=images[1:], duration=90, loop=0, optimize=True)
    plt.close(fig)


FIGURES = {"annealing": annealing, "torus": torus, "mean_field": mean_field, "engines": engines, "flat_norm": flat_norm}

if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or [*FIGURES, "animation"]:
        if name == "animation":
            animation()
        else:
            FIGURES[name]().savefig(IMAGES / f"{name}.png")
