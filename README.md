# vqcc-optimizer

Kaggle run scripts and support code from my work on the chemistry problem
(dfthcsos: a FeMoCo ground-state factorization in DFTHC form) of the Google
Quantum AI Verifiable Quantum Circuit Compilation benchmark.

I developed this code for the Google Quantum AI Verifiable Quantum Circuit
Compilation benchmark on Kaggle.

## What the pipeline does

The chemistry circuit is parameterized by two tensors: U, a set of unit-norm
rotation vectors of length 76, and W, a weight tensor. A factorization is
described by a shape (R, B, C) = (9, 127, C), where C is the number of weight
columns. My kernels drive a multi-stage pipeline over a continuous (U, W)
starting point:

1. Compute a diagonal scaling table (sdiag) on a fixed tree of column pairs.
2. Round the continuous state to a discrete circuit in stages, with a
   Levenberg-Marquardt refit between stages.
3. Polish the rounded state (weight holding, relation repair, word polish).
4. Rebuild an exact relation layout (a set of bit-0 wires and bit-1
   relations over 10 loader columns) and refit.
5. Verify the final table with the competition verifier tools.

Steps 1 to 5 are implemented in a tools package that ships with the
competition environment on Kaggle (modules named chem_factor_lib,
chem_t10_*, chem_own2_lmstage, r48_*, r65_*). That package is not part of
this repository. The kernels in kernels/ are the run scripts I wrote on top
of it: they set up the environment, patch the tools for the machine they
run on, choose the schedules and relation layouts, and call the stages in
order. They need the competition data files (table/all_c.npz,
FeMoCo76o113e.fixed_shifts.npz, continuation .npz files) and the kickmix
native extension, which are also not in this repository, so the kernels
only run inside the Kaggle competition environment.

## The three competition tasks

The benchmark has three tasks: invsqrt, dqi and dfthcsos. The four kernels
I downloaded for this repository all target dfthcsos. They contain no
invsqrt or dqi code; those two names appear in the kernels only as
reference constants inside a scoring helper. I state this plainly because
the file name of the first kernel mentions dqi: its contents are chemistry
code, and I am not going to relabel it.

| kernel file | target shape | relation layout | role |
| --- | --- | --- | --- |
| kernels/cpu_v9_c44_g10_leaf9.py | (9, 127, 44) | REL_G10_LEAF9 | CPU run, 60-stage rounding schedule |
| kernels/cpu_w4v7_c43_g10_wires50.py | (9, 127, 43) | REL_G10_WIRES50 | CPU run, twin of the C=44 kernel |
| kernels/cpu_w5v10_c41_prepolished.py | (9, 127, 41) | REL_G10_WIRES50 | CPU run, starts from the embedded state below, with a StageLM pre-polish |
| kernels/tpu_wave3_chem_rel94.py | (9, 127, 44) and lower | REL94 family | TPU/CPU hybrid run over several candidate shapes in parallel |

The header comments inside the kernel files are my run notes from the
competition. They are a working log, not verified results, and no result
figure from them is repeated in this README.

## What is runnable here

src/vqcc/ holds the parts that run outside Kaggle:

- relations.py: the two relation layouts, copied verbatim from the
  kernels, plus a parser for the layout format.
- penalty.py: d_pen_np, the weight penalty from the TPU kernel. A valid
  rounded state must keep it at 0.
- embedded_state.py: a loader for the continuation state embedded in the
  wave5 kernel as a base85 and lzma encoded .npz. It decodes U and W
  without importing or executing the kernel.

benchmark.py measures those parts and prints the table below.

## Reproduce

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python benchmark.py
```

## Results

Output of benchmark.py, run on the packaged tree (numpy, Python 3):

```
embedded C=41 continuation state (from kernels/cpu_w5v10_c41_prepolished.py)
  U shape                 (9, 127, 76)
  W shape                 (9, 127, 41)
  U row norm min / max    1.000000 / 1.000000
  W nonzero entries       39466 of 46863
  d_pen(W)                0.000000

relation layout REL_G10_LEAF9
  lines                   59
  bit-0 wires             50
  bit-1 relations         9
  loaders                 [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]

relation layout REL_G10_WIRES50
  lines                   50
  bit-0 wires             50
  bit-1 relations         0
  loaders                 [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]
```

Notes on these numbers:

- The U row norms are 1.0 to within 4.2e-08, and d_pen(W) is exactly 0.0,
  which matches the condition the kernels require of a valid parent state.
- I do not publish a before/after gate count or circuit depth table. The
  passes that change those numbers are the external tools described
  above, they were not in the kernel downloads, and I will not estimate
  their output.

## Changes made for publication

The kernels are published as downloaded, with one edit each: the line
`work = "/kaggle/working"` now reads
`work = os.environ.get("VQCC_WORK", "/kaggle/working")`, so the working
directory can be set from the environment. The default is unchanged.
The d_pen_np function and the two relation layout strings were copied
verbatim into src/vqcc/. Everything else in this repository is new
packaging code written for publication.

## Licence

MIT, see LICENSE. Copyright Mohamed SidAhmed.
