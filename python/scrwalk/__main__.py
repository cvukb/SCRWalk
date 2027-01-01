"""Runs a simulation described by a TOML file: scrwalk run.toml -o result.npz (see examples/runs)."""

from __future__ import annotations

import argparse
import json
import platform
import time
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np

import scrwalk as sw


def main() -> None:
    parser = argparse.ArgumentParser(prog="scrwalk", description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="default: the run file with the extension .npz")
    parser.add_argument("--device", choices=("cpu", "metal", "auto"), help="overrides the run file")
    parser.add_argument("--first-chain", type=int, default=0, help="to split one ensemble over several machines")
    arguments = parser.parse_args()
    text = arguments.run.read_text()
    run = tomllib.loads(text)
    setup = dict(run["complex"])
    complex_ = getattr(sw.Complex, setup.pop("kind"))(**setup)
    options = dict(run["walk"])
    start, engine, step = options.pop("start", None), options.pop("engine", "rejection"), options.pop("step", 0.0)
    if start is not None:  # {boundary = 0}, {disc = 12.0} or {hole = 0}
        ((kind, value),) = start.items()
        start = complex_.hole_cycles()[value] if kind == "hole" else getattr(complex_, kind)(value)
    if arguments.device:
        options["device"] = arguments.device
    walk = sw.Walk(complex_, start=start, first_chain=arguments.first_chain, **options)
    times = np.asarray(run["output"]["times"], float)
    laws, lengths, began = [], [], time.perf_counter()
    for t in times:
        walk.advance(t - walk.time, engine, step)
        laws.append(walk.law())
        lengths.append(np.abs(walk.state).sum(1))
        print(
            f"t = {t:g}  used faces = {1 - laws[-1][:, 0].mean():.5f}  {time.perf_counter() - began:.1f} s", flush=True
        )
    counters = walk.counters()
    record = {
        "run": text,
        "version": version("scrwalk"),
        "machine": platform.platform(),
        "first_chain": arguments.first_chain,
        "device": walk.device,  # the one really used, also with "auto"
        "seconds": time.perf_counter() - began,
        "overflows": counters["overflows"],
    }
    output = arguments.output or arguments.run.with_suffix(".npz")
    np.savez_compressed(
        output,
        times=times,
        law=np.stack(laws),
        length=np.stack(lengths),
        state=walk.state,
        jumps=counters["jumps"],
        record=json.dumps(record),
    )
    print(f"{counters['jumps'].sum():,} jumps, written to {output}")


if __name__ == "__main__":
    main()
