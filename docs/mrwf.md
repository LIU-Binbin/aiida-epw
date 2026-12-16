# Wannier subspaces with MRWF

`EpwPrepWorkChain` can hand EPW a subspace of the Wannier functions instead of
the full Wannier manifold, e.g. only the lowest conduction bands for an electron
mobility. The subspace is obtained with the manifold-remixed Wannier functions
(MRWF) method of [Wannier.jl](https://github.com/qiaojunfeng/Wannier.jl)
(`Wannier.Tools.mrwf`), which splits the gauge of a Wannier90 calculation into
isolated groups of bands without a new DFT calculation.

The stage is optional: it runs only when the `mrwf_code` input is given. Without
it the work chain behaves as before.

## What the work chain does

After the Wannier90 step (or with `parent_folder_nscf` and `parent_folder_chk`
of a finished one), the work chain:

1. **Finds the isolated manifolds** (`analyze_mrwf`, calcfunction
   `analyze_mrwf_subspaces`, output `mrwf_plan`). Two consecutive
   Wannier-interpolated bands belong to different manifolds when their
   same-k-point gap is at least `mrwf_gap_threshold` (eV) everywhere. The
   occupied bands are counted from the number of electrons of the NSCF run. The
   manifolds are labelled from the band gap outward: `Val1`, `Val2`, … and
   `Cond1`, `Cond2`, …. With `mrwf_frontier_groups = n`, the first `n`
   manifolds on the `mrwf_target` side form `Val1` or `Cond1`.
2. **Splits the gauge** with an `MrwfCalculation` (`epw.mrwf`): a generated
   Julia driver calls `mrwf(prefix, indices, outdirs)` in the folder of the
   Wannier90 run, which writes one folder per manifold with a rectangular gauge
   `aiida_split.amn`.
3. **Localizes Val1 and Cond1** with two `Wannier90BaseWorkChain`s that start
   from the split gauge. They use the inputs of the `mrwf_wannier90` namespace
   (by default a copy of the Wannier90 inputs of `w90_bands`); `num_bands` and
   `num_wann` are set to the size of the manifold, and the disentanglement and
   projection settings are removed.
4. **Runs the coarse EPW step in the `mrwf_target` subspace** (`cond` gives
   `Cond1`, `val` gives `Val1`). `EpwCalculation` gets `parent_folder_chk` of
   the subspace, `parent_folder_mrwf` (folder with `aiida_split.amn`),
   `parent_folder_mrwf_source` (the original Wannier90 folder, whose `aiida.mmn`
   is staged as `aiida.mrwf_source.mmn`) and `mrwf_exclude_bands`, the bands
   below the subspace (`1..N`). The converter gets `--nbndskip N` and the EPW
   input gets `bands_skipped = 1:N`.

Exit codes: 407 (the `MrwfCalculation` failed), 408 (a Val1/Cond1 Wannier90
run failed), 410 (no subspace of the requested size, e.g. more
`mrwf_frontier_groups` than isolated manifolds).

## Requirements outside this package

- **Julia with a Wannier.jl version that provides `Wannier.Tools.mrwf`**, set up as an AiiDA
  code (`mrwf_code`, plugin `epw.mrwf`) that runs `julia`, and a Julia project
  on that computer (`mrwf_project_path`, passed as `--project`).
- **A chk -> ukk converter that applies the MRWF gauge**, given as
  `epw_base.w90_chk_to_ukk_script`. `EpwBaseWorkChain` runs it before `epw.x`:

  ```
  <script> aiida.chk ./out/aiida.xml aiida.ukk aiida.wannier90.mmn aiida.mmn \
      --mrwf-split-amn aiida_split.amn \
      --mrwf-source-mmn aiida.mrwf_source.mmn \
      --nbndskip N
  ```

  The first five arguments are those of the converter without MRWF. The
  converter must build `aiida.ukk` of the subspace from the rectangular gauge
  and the raw-basis overlaps, and write `aiida.mmn` in the form EPW reads (see
  below). The script is not part of this package.

  `N` is the number of bands below the subspace, which are all occupied. The
  converter must write it to `aiida.ukk` as the number of skipped bands (in
  EPW 6.0 the second number of the first line): EPW subtracts these bands from
  the number of electrons, so that a `Cond1` subspace holds none. With
  `wannierize = .false.` EPW takes the skipped bands from `aiida.ukk` only and
  does not read `bands_skipped`, which just records them in the input.

## Caveats

- **Format of `aiida.mmn`.** EPW reads each overlap matrix element
  list-directed into a `COMPLEX`, which needs the form `(re,im)`. A converter
  that writes `re im` without parentheses makes EPW keep only the real part,
  without any error. This changes the Berry connection, i.e. the velocities
  with `vme = 'wannier'` and the Berry part of the long-range e-ph term, and
  with them the mobility. Check the converter output before relying on the
  results.
- Automatic counting of the occupied bands supports only non-spin-polarized,
  spin-degenerate calculations.
- **The original Wannier90 run must not use `exclude_bands`.** The split gauge
  has one row per band of that run, and the converter is not told which bands
  of the NSCF calculation are missing. The MRWF indices also count the Wannier
  bands of that run, and `mrwf_exclude_bands` (hence `--nbndskip`) takes them
  as QE band indices: with excluded occupied bands EPW would count too many
  electrons. Such inputs are rejected at submission. `aiida-wannier90-workflows`
  excludes semicore states by default, so pass `exclude_semicore=False` to
  `get_builder_from_protocol` for pseudopotentials that have them.
- The tests of this package cover input generation and file staging only; they
  run neither Julia nor Wannier90 nor EPW.
