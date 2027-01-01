"""Measures the speed of each engine on this machine: python examples/benchmark.py [--plot]"""

from __future__ import annotations

import sys
import time

import scrwalk as sw

CHAINS = [1, 4, 16, 64, 256, 1024, 4096]
DEVICES = ["cpu"] + (["metal"] if sw.metal_device() else [])


def speed(c: sw.Complex, chains: int, engine: str, device: str, step: float = 0.02) -> tuple[float, float]:
    """Jumps and proposals (or coface updates for tau-leaping) per second, on runs of at least 0.5 s."""
    n = c.vertex_count
    walk = sw.Walk(c, chains, density=0.38, seed=1, rate_scale=1 / n, device=device)
    walk.advance(0.1, engine, step)  # warm up
    duration = 0.1
    while True:
        before = walk.counters()
        start = time.perf_counter()
        walk.advance(duration, engine, step)
        seconds = time.perf_counter() - start
        if seconds > 0.5:
            break
        duration *= min(20, max(2, 0.7 / max(seconds, 1e-4)))
    after = walk.counters()
    if engine == "tau_leap":
        work = float(len(c.cofaces)) * chains * round(duration / step)
    else:
        work = float(after["proposals"].sum() - before["proposals"].sum())
    return (after["jumps"].sum() - before["jumps"].sum()) / seconds, work / seconds


def main() -> None:
    c = sw.Complex.linial_meshulam(64)
    print(
        f"full complex on 64 vertices: {len(c.faces)} edges, {len(c.cofaces)} triangles;"
        f" GPU: {sw.metal_device() or 'none'}"
    )
    results: dict[tuple[str, str], list[float]] = {}
    for engine in ("rejection", "gillespie", "tau_leap"):
        for device in DEVICES if engine != "gillespie" else ["cpu"]:
            for chains in CHAINS:
                jumps, work = speed(c, chains, engine, device)
                results.setdefault((engine, device), []).append(work)
                # tau-leaping on the GPU does not count its jumps
                shown = "         -" if (engine, device) == ("tau_leap", "metal") else f"{jumps / 1e6:10.2f}"
                print(
                    f"{engine:10} {device:6} {chains:5} chains  {shown} M jumps/s  {work / 1e6:10.1f} M updates/s",
                    flush=True,
                )
    if "--plot" in sys.argv:
        plot(results)


def plot(results: dict[tuple[str, str], list[float]]) -> None:
    import matplotlib.pyplot as plt
    from figures import IMAGES, MORE, ONE

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), layout="constrained")
    for ax, engine, title in ((axes[0], "rejection", "Exact walk (rejection)"), (axes[1], "tau_leap", "Tau-leaping")):
        for device, label, color, marker in (("cpu", "processor", ONE, "o"), ("metal", "GPU", MORE, "^")):
            if (engine, device) in results:
                ax.loglog(
                    CHAINS, [v / 1e6 for v in results[engine, device]], marker + "-", ms=4, color=color, label=label
                )
        ax.set(title=title, xlabel="Number of parallel chains", xticks=[1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1000"])
        ax.legend()
    axes[0].set_ylabel("Proposals (millions / s)")
    axes[1].set_ylabel("Triangle updates (millions / s)")
    fig.savefig(IMAGES / "benchmark.png")


if __name__ == "__main__":
    main()
