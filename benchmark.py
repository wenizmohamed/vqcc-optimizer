#!/usr/bin/env python3
"""Benchmark for the runnable parts of the downloaded VQCC kernels.

Run:  python benchmark.py

What this measures, using only code and data from the four downloaded
kernels in kernels/:

1. The C=41 continuation state embedded in the wave5 kernel: tensor shapes,
   the unit-norm check the kernel performs on U, and the author's d_pen
   weight penalty evaluated on W.
2. The two relation layouts (REL_G10_LEAF9, REL_G10_WIRES50): line, wire
   and relation counts produced by parsing the layout strings.

What this does not measure: a before/after gate-count or circuit-depth
comparison. The optimization passes the kernels call (rounding, StageLM
refit, relation placement, verification) are implemented in a separate
tools package that ships with the competition environment on Kaggle and
was not part of the kernel downloads, and the competition data files the
kernels read (table/all_c.npz, FeMoCo76o113e.fixed_shifts.npz, the kickmix
native extension) were not in the downloads either. No number for those
passes is printed, because none was measured.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from vqcc.embedded_state import load_embedded_c41
from vqcc.penalty import d_pen_np
from vqcc.relations import REL_G10_LEAF9, REL_G10_WIRES50, summarize


def main():
    print("task      status   detail")
    print("--------  -------  ----------------------------------------------------")
    print("invsqrt   not run  no invsqrt code in the four downloaded kernels")
    print("dqi       not run  no dqi code in the four downloaded kernels")
    print("dfthcsos  partial  embedded state, layouts and penalty measured below;")
    print("                   pass pipeline is external to the downloads")
    print()

    U, W = load_embedded_c41()
    norms = np.linalg.norm(U, axis=2)
    print("embedded C=41 continuation state (from kernels/cpu_w5v10_c41_prepolished.py)")
    print(f"  U shape                 {U.shape}")
    print(f"  W shape                 {W.shape}")
    print(f"  U row norm min / max    {norms.min():.6f} / {norms.max():.6f}")
    print(f"  W nonzero entries       {int(np.count_nonzero(W))} of {W.size}")
    print(f"  d_pen(W)                {d_pen_np(W):.6f}")
    print()

    for name, text in (("REL_G10_LEAF9", REL_G10_LEAF9), ("REL_G10_WIRES50", REL_G10_WIRES50)):
        s = summarize(text)
        print(f"relation layout {name}")
        print(f"  lines                   {s['lines']}")
        print(f"  bit-0 wires             {s['bit0_wires']}")
        print(f"  bit-1 relations         {s['bit1_relations']}")
        print(f"  loaders                 {s['loaders']}")
        print()


if __name__ == "__main__":
    main()
