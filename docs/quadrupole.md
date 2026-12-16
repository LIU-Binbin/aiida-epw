# Dynamical quadrupoles

`QuadrupoleWorkChain` (`epw.quadrupole`) computes the dynamical quadrupole
tensors of an insulator and returns them as the `quadrupole.fmt` file that EPW
reads for the long-range part of the electron-phonon matrix elements
(`quadrupole_file` or `quadrupole_dir` of `EpwCalculation`).

It drives the procedure that Quantum ESPRESSO documents for `lmultipole` of
`ph.x`: a set of `ph.x` runs at small random q-points that write the induced
density and potential, and the `multipole.py` script that prepares these runs
and fits the multipole tensors to their results.

## Requirements

- **`ph.x` with `lmultipole`** (see `INPUT_PH`; present in Quantum ESPRESSO
  7.5). It works only for 3D insulators with fixed occupations.
- **The `multipole.py` script.** It is distributed with Quantum ESPRESSO in
  `test-suite/ph_multipole/` and is not part of `aiida-epw`. Give it as the
  `multipole_script` input: a `RemoteData` with the path of the script on the
  computer of `shell_code`, or the file itself as `SinglefileData`.
- **A `python3` code for `aiida-shell`** (`shell_code`) whose environment has
  what `multipole.py` imports (`numpy`, `scipy`, `spglib`). Scheduler options of
  these jobs go in `shell_options`.

## What the work chain does

1. **SCF** with a `PwBaseWorkChain`, unless `scf_parent_folder` is given.
2. **Symmetry analysis** (`multipole.py -e`): the number of independent tensor
   components sets the number of q-points. Skipped when `nq` is given.
3. **Pre-processing** (`multipole.py -p`): writes one `ph.in.XX` per q-point.
   The work chain reads the q-point and the file names from each of them.
4. **One `PhBaseWorkChain` per q-point**, in parallel, with the `ph_base`
   inputs plus `lmultipole`, `fildrho`, `fildvscf` and the q-point.
5. **Post-processing** (`multipole.py -f`): fits the tensors up to `order` and
   writes `quadrupole.fmt`.

Outputs: `quadrupole_fmt` (`SinglefileData`), `quadrupole_remote` (the folder
that contains the file) and `structure`.

```python
from aiida import orm
from aiida_epw.workflows.quadrupole import QuadrupoleWorkChain

builder = QuadrupoleWorkChain.get_builder_from_protocol(
    codes={"pw": pw_code, "ph": ph_code, "shell": python_code},
    structure=structure,
    multipole_script=orm.RemoteData(
        remote_path="/path/to/q-e/test-suite/ph_multipole/multipole.py",
        computer=python_code.computer,
    ),
)
```

With `scf_parent_folder=...` the SCF step is skipped and `codes["pw"]` is not
needed. `order`, `nq` and `seed` are passed on to `multipole.py`.

## The structure the quadrupoles belong to

`quadrupole.fmt` lists one cartesian tensor per atom. It is therefore valid
only for the cell orientation and the atom order of the SCF run that `ph.x`
used:

- The work chain takes the structure from the SCF. With `scf_parent_folder`
  this is the structure of that SCF run; the `structure` input is then optional
  and is rejected if it is another cell, orientation or atom order.
- The `structure` output is that structure. Use it, and not an input structure
  of some other calculation, to decide whether a `quadrupole.fmt` fits an EPW
  run.
- To use the result for the same crystal in another orientation or primitive
  cell, transform it:

  ```python
  from aiida_epw.tools.quadrupole import rotate_quadrupole_to_structure

  rotated = rotate_quadrupole_to_structure(
      workchain.outputs.quadrupole_fmt, workchain.outputs.structure, epw_structure
  )
  ```

  `find_structure_rotation` finds the rotation and the atom mapping between
  the two structures and raises if they are not the same crystal. As an
  example, the two usual settings of zincblende (anion at `(1/4, 1/4, 1/4)` or
  at `(3/4, 3/4, 3/4)`) differ by an inversion, which flips the sign of the
  quadrupoles.

## Not covered

- The work chain is not yet called by `EpwPrepWorkChain` or
  `MobilityWorkChain`: pass its output to them as `quadrupole_file`.
- Metals and 2D systems (`lmultipole` does not support them).
- The tests check the generated inputs and the bookkeeping between the steps.
  They do not run `ph.x` or `multipole.py`.
