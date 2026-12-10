"""Optional allocation-free division, with NumPy fallback and identical arithmetic."""

import ctypes
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("normalize_positive.c")
LIBRARY = None


def divide(matrix, safe):
    global LIBRARY
    if LIBRARY is None:
        target = Path(tempfile.gettempdir()) / (
            "ac-fsm-normalize-"
            + hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
            + ".so"
        )
        try:
            if not target.exists():
                import os

                temporary = target.with_suffix(f".{os.getpid()}.so")
                subprocess.run(
                    [
                        "cc",
                        "-O3",
                        "-shared",
                        "-fPIC",
                        "-ffp-contract=off",
                        "-fno-fast-math",
                        str(SOURCE),
                        "-o",
                        str(temporary),
                    ],
                    check=True,
                    capture_output=True,
                )
                temporary.replace(target)
            LIBRARY = ctypes.CDLL(str(target))
            for name in ("divide_i32", "divide_i64", "sum_i32", "sum_i64"):
                fn = getattr(LIBRARY, name)
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                fn.restype = None
        except (OSError, subprocess.CalledProcessError):
            LIBRARY = False
    if (
        LIBRARY
        and matrix.data.dtype == np.float64
        and matrix.indices.dtype in (np.int32, np.int64)
    ):
        fn = (
            LIBRARY.divide_i32
            if matrix.indices.dtype == np.int32
            else LIBRARY.divide_i64
        )
        fn(
            matrix.data.ctypes.data,
            matrix.indices.ctypes.data,
            safe.ctypes.data,
            matrix.data.size,
        )
    else:
        matrix.data /= safe[matrix.indices]


def column_sum(matrix):
    # CSR data/index iteration has the same accumulation order as SciPy's
    # transposed sparse matrix/vector sum. Each incoming matrix has its own sum.
    values = np.zeros(matrix.shape[1], dtype=np.float64)
    if (
        LIBRARY
        and matrix.data.dtype == np.float64
        and matrix.indices.dtype in (np.int32, np.int64)
    ):
        fn = LIBRARY.sum_i32 if matrix.indices.dtype == np.int32 else LIBRARY.sum_i64
        fn(
            values.ctypes.data,
            matrix.data.ctypes.data,
            matrix.indices.ctypes.data,
            matrix.data.size,
        )
        return values
    return np.asarray(matrix.sum(axis=0)).ravel()
