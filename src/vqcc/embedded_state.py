"""Loader for the continuation state embedded in the wave5 kernel.

kernels/cpu_w5v10_c41_prepolished.py carries its starting point inline: the
constant EMB_C41_B85 is a base85-encoded, lzma-compressed .npz holding the
continuous (U, W) tensors of a C=41 dfthcsos factorization, with
U of shape (9, 127, 76) and W of shape (9, 127, 41). This module extracts
that constant from the kernel source with the ast parser (the kernel itself
is never imported or executed) and decodes it.
"""

import ast
import base64
import io
import lzma
import os

import numpy as np

_KERNEL = os.path.join(
    os.path.dirname(__file__), "..", "..", "kernels", "cpu_w5v10_c41_prepolished.py"
)


def load_embedded_c41(kernel_path=None):
    """Return (U, W) as float64 arrays decoded from the wave5 kernel."""
    path = os.path.normpath(kernel_path or _KERNEL)
    tree = ast.parse(open(path, encoding="utf-8").read())
    blob = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "EMB_C41_B85" for t in node.targets
        ):
            blob = ast.literal_eval(node.value)
            break
    if blob is None:
        raise KeyError("EMB_C41_B85 not found in " + path)
    raw = lzma.decompress(base64.b85decode(blob))
    z = np.load(io.BytesIO(raw))
    U = np.asarray(z["U"], np.float64)
    W = np.asarray(z["W"], np.float64)
    return U, W
