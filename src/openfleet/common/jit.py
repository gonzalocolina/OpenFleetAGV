"""Optional numba compilation of the simulator's innermost loops.

Every kernel compiled here has a NumPy twin next to it that computes exactly the same
numbers (same operations in the same order, no fused multiply-add unless NumPy's BLAS
uses one, transcendental functions left to NumPy). The kernels only remove NumPy's
per-call overhead, which dominates on the small arrays of a 2D simulation.

A few NumPy operations go through BLAS (``a @ b``), whose rounding depends on the CPU
kernel OpenBLAS picks. Kernels that reproduce such an operation are checked against
NumPy on random inputs the first time they load (`verified`) and stay unused where
they disagree, so a run gives the same numbers with or without compilation on any
machine. Without numba (e.g. the ROS 2 environment) or with ``OPENFLEET_NO_JIT=1``
the NumPy versions run; the tests compare both.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

try:  # pragma: no cover - depends on the environment
    if os.environ.get("OPENFLEET_NO_JIT", "") not in ("", "0"):
        raise ImportError("disabled by OPENFLEET_NO_JIT")
    from llvmlite import ir as _ir
    from numba import njit as _njit
    from numba import types as _types
    from numba.core import cgutils as _cgutils
    from numba.core.extending import intrinsic as _intrinsic
    from numba.extending import register_jitable as _register_jitable
except ImportError:  # pragma: no cover
    _njit = None

ENABLED = _njit is not None


def kernel(fn: Callable[..., Any], parallel: bool = False) -> Callable[..., Any] | None:
    """Compile `fn` (cached on disk, strict IEEE arithmetic), or None without numba.

    `parallel` runs its `prange` loops on several threads; only for loops whose
    iterations are independent, so the result does not depend on the thread count."""
    if _njit is None:
        return None
    # fastmath stays off: no reassociation and no contraction into fused multiply-adds,
    # so every operation rounds exactly like its NumPy counterpart.
    return _njit(cache=True, nogil=True, fastmath=False, error_model="numpy", parallel=parallel)(fn)


try:  # pragma: no cover - depends on the environment
    from numba import prange
except ImportError:  # pragma: no cover
    prange = range


def jitable(fn: Callable[..., Any]) -> Callable[..., Any]:
    """A helper that stays a plain Python function but can also be called from kernels.

    Kernels written in plain Python on top of such helpers run unchanged without numba
    (`kernel(fn) or fn`), which makes the Python function their bit-exact reference."""
    return fn if _njit is None else _register_jitable(fn)


def verified(
    compiled: Callable[..., Any] | None, probe: Callable[[Callable[..., Any]], bool], name: str
) -> Callable[..., Any] | None:
    """`compiled` if `probe(compiled)` confirms it matches NumPy bit for bit on this machine."""
    if compiled is None:
        return None
    try:
        ok = probe(compiled)
    except Exception:  # pragma: no cover - a compile error must not break the simulator
        log.exception("compiled %s failed to run; using NumPy", name)
        return None
    if not ok:  # pragma: no cover - only on CPUs whose BLAS rounds differently
        log.info("compiled %s differs from NumPy's BLAS on this CPU; using NumPy", name)
        return None
    return compiled


if _njit is not None:

    @_intrinsic
    def fma(typingctx, a, b, c):  # pragma: no cover - compiled
        """a * b + c with a single rounding (what OpenBLAS's FMA kernels compute)."""
        sig = _types.float64(_types.float64, _types.float64, _types.float64)

        def codegen(context, builder, signature, args):
            d = _ir.DoubleType()
            fn = _cgutils.get_or_insert_function(
                builder.module, _ir.FunctionType(d, [d, d, d]), "llvm.fma.f64"
            )
            return builder.call(fn, args)

        return sig, codegen

else:  # pragma: no cover
    fma = None
