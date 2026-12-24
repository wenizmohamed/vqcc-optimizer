"""Weight penalty used by the dfthcsos kernels.

d_pen_np is copied verbatim from kernels/tpu_wave3_chem_rel94.py, where it is
defined inside main(). It measures, for a weight tensor W of shape (R, B, C),
how far the per-(r, b) weight vectors are from being concentrated: for each
row w it adds (|w|_1)^2 - (sum w)^2, summed over rows and halved. The kernels
require this penalty to stay at 0.000 for a valid rounded state.
"""

import numpy as np


def d_pen_np(w):
    return 0.5 * float(np.sum(np.abs(w).sum(axis=1) ** 2 - w.sum(axis=1) ** 2))
