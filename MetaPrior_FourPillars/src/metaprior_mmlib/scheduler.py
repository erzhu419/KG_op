"""Parallel event scheduling of MMLIB100 assignments with optional C99 acceleration.

Shock columns are (W, P1, P2, J, E_2, ..., E_101), in ascending job ID.
All durations and makespans here are in project units, before normalization by D_i.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from hashlib import sha256
from math import exp, isfinite
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import warnings

import numpy as np

from .manifest import guard
from .parser import Instance, remaining_path

_NOMINAL, _REALIZED, _COMMON, _INDEPENDENT = range(4)
_JOBS = np.arange(100)


@lru_cache(maxsize=1)
def _compiler():
    gcc = shutil.which("gcc")
    if not gcc or os.name != "posix":
        return None, None
    try:
        version = subprocess.check_output([gcc, "--version"], text=True,
                                          timeout=10).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None, None
    return gcc, version


@lru_cache(maxsize=1)
def _library():
    """Serialize builds per source/architecture and publish only complete binaries."""
    gcc, version = _compiler()
    if gcc is None:
        return None
    import fcntl
    source = Path(__file__).with_name("scheduler_c.c")
    try:
        cache = Path(tempfile.gettempdir()) / f"mmlib100-{os.getuid()}"
        cache.mkdir(mode=0o700, exist_ok=True)
        info = cache.lstat()
        if cache.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise OSError("unsafe scheduler cache directory")
        digest = sha256(version.encode() + b"\0" + source.read_bytes()).hexdigest()
        key = f"{platform.system()}-{platform.machine()}-{digest}"
        shared = cache / (key + ".so")
        with (cache / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not shared.exists():
                with tempfile.TemporaryDirectory(dir=cache) as build:
                    tmp = Path(build) / "schedule.so"
                    # Preserve the reference operation order even on FMA targets.
                    subprocess.run([gcc, "-std=c99", "-O3", "-ffp-contract=off",
                                    "-shared", "-fPIC", source, "-o", tmp, "-lm"], check=True)
                    os.replace(tmp, shared)
        lib = ctypes.CDLL(str(shared))
    except (OSError, subprocess.CalledProcessError) as exc:
        warnings.warn(f"Using Python event scheduler ({exc})", RuntimeWarning)
        return None
    integer = ctypes.c_int
    ints = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    doubles = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.simulate_batch.argtypes = ([integer] * 4 + [ctypes.c_double] + [ints] * 7
                                   + [integer, ints, ints] + [doubles] * 3)
    lib.simulate_batch.restype = integer
    return lib


def c_available() -> bool:
    return _library() is not None


def backend_info(*, require_c=False):
    """Identify the single cached scheduler implementation used by this worker."""
    compiled = c_available()
    if require_c and not compiled:
        raise RuntimeError("C scheduler required for this run. Check gcc and the build cache.")
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.partition(":")[0].strip() in ("model name", "Hardware"):
                cpu = line.partition(":")[2].strip()
                break
    except OSError:
        pass
    return dict(scheduler_backend="c_compiled" if compiled else "python_fallback",
                compiler_version=_compiler()[1], cpu_identifier=cpu)


def draw_shocks(rng: np.random.Generator, shape, p: float) -> np.ndarray:
    """Draw a shared (K,104) or independent (M,K,104) panel from the supplied RNG."""
    if not 0 <= p <= 1:
        raise ValueError("p must be a probability")
    if isinstance(shape, (int, np.integer)):
        shape = (shape,)
    panel = rng.standard_normal((*shape, 104))
    panel[..., 3] = rng.random(shape) < p
    return panel


def _modes(modes, *, batch=False):
    x = np.asarray(modes)
    if (x.ndim not in ((1, 2) if batch else (1,)) or x.shape[-1] != 100
            or x.dtype.kind not in "iu" or np.any((x < 0) | (x > 2))):
        raise ValueError("expected 100 integer modes in {0, 1, 2} per assignment")
    return np.ascontiguousarray(x, dtype=np.int32)


def _shocks(shocks, zeta):
    s = np.ascontiguousarray(shocks, dtype=float)
    if (s.shape[-1] != 104 or not np.isfinite(s).all() or not isfinite(zeta)
            or not np.all((s[..., 3] == 0) | (s[..., 3] == 1))):
        raise ValueError("expected finite shocks with a binary J and finite zeta")
    return s


def _realized(d, w, shock, zeta):
    # Use scalar libm exp, as in C, to preserve even near ties at completion events.
    weather, p1, p2, jump, *noise = shock.tolist()
    result = []
    for nominal, share, e in zip(d, w, noise):
        other = 1.0 - share
        g = 0.11*weather + 0.18*(share*p1 + other*p2) + 0.12*e
        var = 0.11**2 + 0.18**2*(share*share + other*other) + 0.12**2
        result.append(nominal * exp(zeta*(2*share - 1) + g - var/2) * (1 + 1.5*share*jump))
    return result


def stochastic_durations(instance: Instance, modes, shocks, *, zeta=0.0,
                         allow_confirm=False, confirm_token=None) -> np.ndarray:
    """Overlay one assignment with one shock vector or a panel of vectors."""
    guard(instance, allow_confirm=allow_confirm, confirm_token=confirm_token)
    ix = _JOBS, _modes(modes)
    d, w = instance.dur[ix].tolist(), instance.w[ix].tolist()
    s = _shocks(shocks, zeta)
    values = [_realized(d, w, row, float(zeta)) for row in s.reshape(-1, 104)]
    return np.asarray(values).reshape(*s.shape[:-1], 100)


def _reference(instance, modes):
    """Freeze priorities once, before accessing any scenario durations."""
    path = remaining_path(instance, modes)
    priority = np.lexsort((instance.job_ids, -path)).argsort().tolist()
    r1, r2 = (x[_JOBS, modes].tolist() for x in (instance.r1, instance.r2))
    counts = np.diff(instance.pred_ptr).tolist()
    edges = instance.succ_idx.tolist()
    ptr = instance.succ_ptr.tolist()
    successors = [edges[lo:hi] for lo, hi in zip(ptr, ptr[1:])]

    def schedule(duration):
        t = 0.0
        free1, free2 = instance.ren_cap.tolist()
        need = counts.copy()
        ready = [j for j, count in enumerate(need) if not count]
        active = {}
        completed = 0
        while completed < len(need):
            pending = []
            for j in sorted(ready, key=priority.__getitem__):
                if r1[j] <= free1 and r2[j] <= free2:
                    free1 -= r1[j]
                    free2 -= r2[j]
                    active[j] = t + duration[j]
                else:
                    pending.append(j)
            ready = pending
            if not active:
                raise ValueError("no feasible eligible job")
            t = min(active.values())
            for j in [j for j, end in active.items() if end == t]:
                del active[j]
                completed += 1
                free1 += r1[j]
                free2 += r2[j]
                for v in successors[j]:
                    need[v] -= 1
                    if not need[v]:
                        ready.append(v)
        return t

    return schedule


def _durations(values):
    v = np.ascontiguousarray(values, dtype=float)
    if v.shape != (100,) or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("expected 100 finite nonnegative durations")
    return v


def schedule_makespan_py(instance: Instance, modes, realized_dur=None, *,
                         allow_confirm=False, confirm_token=None) -> float:
    guard(instance, allow_confirm=allow_confirm, confirm_token=confirm_token)
    modes = _modes(modes)
    schedule = _reference(instance, modes)
    d = instance.dur[_JOBS, modes] if realized_dur is None else _durations(realized_dur)
    return schedule(d.tolist())


def _c_batch(instance, modes, panel, kind, count, zeta):
    lib = _library()
    if lib is None:
        raise RuntimeError("C scheduler unavailable")
    x = instance
    if (any(a.shape != (100, 3) for a in (x.dur, x.r1, x.r2, x.w))
            or x.ren_cap.shape != (2,) or x.succ_ptr.shape != (101,)
            or x.topo.shape != (100,) or x.job_ids.shape != (100,)):
        raise ValueError("inconsistent instance arrays")
    out = np.empty((len(modes), count))
    status = lib.simulate_batch(100, len(modes), count, kind, zeta, modes,
                                x.dur, x.r1, x.r2, x.ren_cap, x.succ_ptr, x.succ_idx,
                                x.succ_idx.size, x.topo, x.job_ids, x.w, panel, out)
    if status:
        raise ValueError("invalid precedence graph" if status == -1 else "infeasible schedule")
    return out


def schedule_makespan_c(instance: Instance, modes, realized_dur=None, *,
                        allow_confirm=False, confirm_token=None) -> float:
    guard(instance, allow_confirm=allow_confirm, confirm_token=confirm_token)
    x = _modes(modes)[None, :]
    if realized_dur is None:
        return float(_c_batch(instance, x, np.empty(0), _NOMINAL, 1, 0)[0, 0])
    return float(_c_batch(instance, x, _durations(realized_dur), _REALIZED, 1, 0)[0, 0])


def simulate_batch(instance: Instance, modes, shocks=None, *, zeta=0.0, use_c=True,
                   allow_confirm=False, confirm_token=None) -> np.ndarray:
    """Return M x K makespans. No shocks means K=1 with exact nominal durations.

    Pass (K,104) common shocks for paired comparisons, or (M,K,104) independent
    shocks for training. The accelerated implementation uses a single C call.
    """
    guard(instance, allow_confirm=allow_confirm, confirm_token=confirm_token)
    x = np.atleast_2d(_modes(modes, batch=True))
    if shocks is None:
        panel, kind, count = np.empty(0), _NOMINAL, 1
    else:
        panel = _shocks(shocks, zeta)
        if panel.ndim == 2:
            kind = _COMMON
        elif panel.ndim == 3 and panel.shape[0] == len(x):
            kind = _INDEPENDENT
        else:
            raise ValueError("shock shape must be (K,104) or (M,K,104)")
        count = panel.shape[-2]
    if use_c and c_available():
        return _c_batch(instance, x, panel, kind, count, zeta)
    out = np.empty((len(x), count))
    for i, assignment in enumerate(x):
        schedule = _reference(instance, assignment)
        d = instance.dur[_JOBS, assignment].tolist()
        if kind == _NOMINAL:
            out[i, 0] = schedule(d)
        else:
            w = instance.w[_JOBS, assignment].tolist()
            rows = panel if kind == _COMMON else panel[i]
            for k, row in enumerate(rows):
                out[i, k] = schedule(_realized(d, w, row, float(zeta)))
    return out
