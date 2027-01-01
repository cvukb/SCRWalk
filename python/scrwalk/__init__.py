"""Cycle-valued random walks on simplicial complexes (Bonis, Decreusefond, Tran, Zhang, arXiv:2404.08803)."""

from __future__ import annotations

import ctypes as ct
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

_name = "libscrwalk.dylib" if sys.platform == "darwin" else "libscrwalk.so"
_path = next((Path(folder) / _name for folder in __path__ if (Path(folder) / _name).exists()), None)
if _path is None:
    raise ImportError("the C++ library is not built: run `uv sync`")
_lib = ct.CDLL(str(_path))
_lib.scr_error.restype = ct.c_char_p
_lib.scr_metal_device.restype = ct.c_char_p
_lib.scr_state.restype = ct.POINTER(ct.c_int32)
_u64, _f64, _ptr = ct.c_uint64, ct.c_double, ct.c_void_p

# Handles are pointers: declare it once, or ctypes would cut them to 32 bits.
_lib.scr_state.argtypes = [_ptr]

ENGINES = {"rejection": 0, "gillespie": 1, "tau_leap": 2}


def _call(name: str, *args) -> None:
    if getattr(_lib, name)(*args) != 0:
        raise ValueError(_lib.scr_error().decode())


def _data(array: np.ndarray) -> ct.c_void_p:
    return array.ctypes.data_as(_ptr)


class _Owner:
    """Frees a C++ object once neither its wrapper nor any view of its memory is left."""

    def __init__(self, free: str, *keep: object) -> None:
        self.pointer, self._free, self._keep = _ptr(), getattr(_lib, free), keep

    def __del__(self) -> None:
        self._free(self.pointer)


def metal_device() -> str:
    """Name of the GPU that the walk can use, or an empty string."""
    return _lib.scr_metal_device().decode()


class Complex:
    """A simplicial complex seen from the walk of order k: its k-faces and (k+1)-faces."""

    def __init__(self, kind: str, *args: float, order: int = 1, seed: int = 0, path: str = "") -> None:
        self._owner = _Owner("scr_complex_free")
        self._handle = self._owner.pointer
        values = (ct.c_double * max(1, len(args)))(*args)
        _call("scr_complex", kind.encode(), values, len(args), order, _u64(seed), path.encode(), ct.byref(self._handle))
        sizes = (ct.c_uint64 * 4)()
        _lib.scr_complex_sizes(self._handle, sizes)
        self.order = order
        self.vertex_count = int(sizes[0])
        self.faces = np.empty((sizes[1], order + 1), np.int32)
        self.cofaces = np.empty((sizes[2], order + 2), np.int32)
        self.points = np.empty((sizes[3], 2))
        _lib.scr_complex_export(self._handle, _data(self.faces), _data(self.cofaces), _data(self.points))

    @classmethod
    def linial_meshulam(cls, n: int, p: float = 1.0, order: int = 1, seed: int = 0) -> Complex:
        """Full k-skeleton, each (k+1)-face kept with probability p."""
        return cls("linial_meshulam", n, p, order=order, seed=seed)

    @classmethod
    def flag_triangles(cls, n: int, p: float, seed: int = 0) -> Complex:
        """All the edges; the triangles are the cliques of a random graph G(n, p)."""
        return cls("flag_triangles", n, p, seed=seed)

    @classmethod
    def clique(cls, n: int, p: float, seed: int = 0) -> Complex:
        """Clique complex of G(n, p)."""
        return cls("clique", n, p, seed=seed)

    @classmethod
    def rips(cls, n: int, threshold: float, holes: Sequence[tuple[float, float, float]] = (), seed: int = 0) -> Complex:
        """Vietoris-Rips complex of n uniform points of [-1, 1]^2 outside discs (x, y, radius)."""
        return cls("rips", n, threshold, *(v for hole in holes for v in hole), seed=seed)

    @classmethod
    def torus(cls, columns: int, rows: int) -> Complex:
        """Regular triangulation of a flat torus (Section 4 of the article)."""
        return cls("torus", columns, rows)

    @classmethod
    def from_triangles(cls, path: str) -> Complex:
        """Reads one triangle "a b c" per line, for instance exported from GUDHI."""
        return cls("file", path=str(path))

    def _chain(self, name: str, *args) -> np.ndarray:
        z = np.empty(len(self.faces), np.int32)
        _call(name, self._handle, *args, _data(z))
        return z

    def boundary(self, coface: int = 0) -> np.ndarray:
        """Boundary of one (k+1)-face."""
        return self._chain("scr_boundary", _u64(coface))

    def disc(self, radius: float) -> np.ndarray:
        """Boundary of a disc of a planar or toric triangulation, centred in the domain."""
        return self._chain("scr_disc", _f64(radius))

    def hole_cycles(self) -> np.ndarray:
        """One cycle per class of a basis of H_1 with coefficients in Z/2Z (the number of rows is the Betti number)."""
        found = ct.c_int()
        _call("scr_holes", self._handle, None, 0, ct.byref(found))
        cycles = np.empty((found.value, len(self.faces)), np.int32)
        _call("scr_holes", self._handle, _data(cycles), found.value, ct.byref(found))
        return cycles

    def is_cycle(self, z: np.ndarray) -> bool:
        return bool(_lib.scr_is_cycle(self._handle, _data(np.ascontiguousarray(z, np.int32))))

    def expected(self, start: np.ndarray, duration: float, rate_scale: float = 1.0) -> np.ndarray:
        """Exact mean of the walk, exp(-t L_up) applied to the initial chain."""
        out = np.empty(len(self.faces))
        _call(
            "scr_expected",
            self._handle,
            _data(np.ascontiguousarray(start, np.int32)),
            _f64(rate_scale),
            _f64(duration),
            _data(out),
        )
        return out

    def langevin(
        self, z: np.ndarray, duration: float, step: float, rate_scale: float = 1.0, seed: int = 0, first_step: int = 0
    ) -> np.ndarray:
        """Gaussian approximation with real coefficients; z has shape (chains, faces)."""
        out = np.array(z, np.float32, ndmin=2, order="C")
        _call(
            "scr_langevin",
            self._handle,
            _data(out),
            _u64(len(out)),
            _u64(seed),
            _f64(rate_scale),
            _f64(duration),
            _f64(step),
            _u64(first_step),
        )
        return out

    def anneal(
        self,
        start: np.ndarray,
        restarts: int = 64,
        steps: int = 20_000,
        t0: float = 10.0,
        alpha: float = 0.9995,
        samples: int = 200,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulated annealing of Section 5. Returns the best chain of each restart and the energies over time."""
        best = np.empty((restarts, len(self.faces)), np.int32)
        energy = np.empty((restarts, samples), np.int32)
        _call(
            "scr_anneal",
            self._handle,
            _data(np.ascontiguousarray(start, np.int32)),
            _u64(restarts),
            _u64(seed),
            _f64(t0),
            _f64(alpha),
            _u64(steps),
            _u64(samples),
            _data(best),
            _data(energy),
        )
        return best, energy


class Walk:
    """Independent copies of the walk. `state` is a view of the simulation memory, shared with the GPU.

    Chain i depends only on (seed, first_chain + i): a large ensemble can be split over several machines.
    """

    def __init__(
        self,
        complex_: Complex,
        chains: int,
        start: np.ndarray | None = None,
        *,
        density: float | None = None,
        seed: int = 0,
        rate_scale: float = 1.0,
        mod2: bool = False,
        device: str = "cpu",
        first_chain: int = 0,
    ) -> None:
        if device == "auto":  # the same script runs on Linux and on a Mac, with the same paths
            device = "metal" if metal_device() else "cpu"
        if device not in ("cpu", "metal"):
            raise ValueError("device must be 'cpu', 'metal' or 'auto'")
        if (start is None) == (density is None):
            raise ValueError("give either start or density")
        self.complex, self.time, self.device = complex_, 0.0, device
        owner = _Owner("scr_ensemble_free", complex_)
        self._handle = owner.pointer
        _call(
            "scr_ensemble",
            complex_._handle,
            _u64(chains),
            _u64(seed),
            _f64(rate_scale),
            int(mod2),
            int(device == "metal"),
            first_chain,
            ct.byref(self._handle),
        )
        address = ct.cast(_lib.scr_state(self._handle), _ptr).value
        memory = (ct.c_int32 * (chains * len(complex_.faces))).from_address(address)
        memory.owner = owner  # a view may outlive the walk
        self.state = np.frombuffer(memory, np.int32).reshape(chains, -1)
        if density is not None:
            _call("scr_set_random", self._handle, _f64(density))
        else:
            self.state[:] = np.abs(start) % 2 if mod2 else start

    def advance(self, duration: float, engine: str = "rejection", step: float = 0.0) -> Walk:
        """Advances every chain. `step` is the time step of tau-leaping."""
        if duration == 0:
            return self
        _call("scr_advance", self._handle, _f64(duration), ENGINES[engine], _f64(step))
        self.time += duration
        return self

    def counters(self) -> dict[str, np.ndarray | int]:
        """Random blocks used and jumps made by each chain; weights clipped by tau-leaping (CPU only)."""
        proposals, jumps = np.empty(len(self.state), np.uint64), np.empty(len(self.state), np.uint64)
        overflow = ct.c_uint64()
        _lib.scr_counters(self._handle, _data(proposals), _data(jumps), ct.byref(overflow))
        return {"proposals": proposals, "jumps": jumps, "overflows": overflow.value}

    def law(self, size: int = 3) -> np.ndarray:
        """Fraction of the faces with |coefficient| = 0, 1, ..., size (last one: size or more), for each chain."""
        a = np.minimum(np.abs(self.state), size)
        return np.stack([(a == v).mean(1) for v in range(size + 1)], 1)


def mean_field(
    density: float, duration: float, *, order: int = 1, p: float = 1.0, size: int = 8, step: float = 0.005
) -> np.ndarray:
    """Mean-field law of a coefficient on -size..size, started from independent signs with the given density."""
    law = np.zeros(2 * size + 1)
    law[size], law[size - 1], law[size + 1] = 1 - density, density / 2, density / 2
    _call("scr_mean_field", _data(law), _u64(len(law)), order, _f64(p), _f64(duration), _f64(step))
    return law


def philox(counter: Sequence[int], key: Sequence[int]) -> list[int]:
    """The random generator, exposed for the tests."""
    out = (ct.c_uint32 * 4)()
    _lib.scr_philox((ct.c_uint32 * 4)(*counter), (ct.c_uint32 * 2)(*key), out)
    return list(out)
