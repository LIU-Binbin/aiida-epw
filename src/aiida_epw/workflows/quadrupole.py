"""Work chain that computes dynamical quadrupoles with ``ph.x`` and ``multipole.py``."""

import copy
import io
import math
import re

import numpy
from aiida import orm
from aiida.common import AttributeDict, LinkType
from aiida.engine import ToContext, WorkChain, append_, if_
from aiida_quantumespresso.common.types import ElectronicType
from aiida_quantumespresso.workflows.ph.base import PhBaseWorkChain
from aiida_quantumespresso.workflows.protocols.utils import ProtocolMixin
from aiida_quantumespresso.workflows.pw.base import PwBaseWorkChain
from aiida_shell import ShellJob

_CELL_TOLERANCE = 1.0e-4  # angstrom
_POSITION_TOLERANCE = 1.0e-4  # crystal coordinates
_DEFAULT_ORDER = 5
# `ph.x` settings that write their own `fildvscf`/`fildrho` and block ours.
_INCOMPATIBLE_PH_SETTINGS = ("PREPARE_FOR_EPW", "PREPARE_FOR_D3")
# Occupations for which `ph.x` stops with "lmultipole does not work with metal".
_METALLIC_OCCUPATIONS = ("smearing", "tetrahedra", "tetrahedra_lin", "tetrahedra_opt")


class MultipolePreprocessing(ShellJob):
    """`ShellJob` that runs ``multipole.py -p``."""


class MultipolePostprocessing(ShellJob):
    """`ShellJob` that runs ``multipole.py -f``."""


class MultipoleAnalysis(ShellJob):
    """`ShellJob` that runs the symmetry analysis of ``multipole.py``."""


def get_scf_structure(scf_parent_folder):
    """Return the structure of the ``pw.x`` run that made ``scf_parent_folder``.

    This is the structure ``ph.x`` works on: the output structure of a
    relaxation, otherwise the input structure. ``None`` if the folder has no
    creator or the creator has no structure.
    """
    creator = scf_parent_folder.creator
    if creator is None:
        return None
    if "output_structure" in creator.outputs:
        return creator.outputs.output_structure
    if "structure" in creator.inputs:
        return creator.inputs.structure
    return None


def structures_match(reference, other):
    """Return whether ``other`` is ``reference`` as far as quadrupoles go.

    ``quadrupole.fmt`` lists cartesian tensors per atom, so the two structures
    must have the same cell (same orientation) and the same atoms in the same
    order. A common shift of all atoms and lattice translations of single
    atoms do not matter.
    """
    if len(reference.sites) != len(other.sites):
        return False
    for site, other_site in zip(reference.sites, other.sites):
        symbol = reference.get_kind(site.kind_name).symbol
        if symbol != other.get_kind(other_site.kind_name).symbol:
            return False

    cell = numpy.asarray(reference.cell, dtype=float)
    other_cell = numpy.asarray(other.cell, dtype=float)
    if numpy.abs(cell - other_cell).max() > _CELL_TOLERANCE:
        return False

    inverse = numpy.linalg.inv(cell)
    positions = numpy.array([site.position for site in reference.sites]) @ inverse
    other_positions = numpy.array([site.position for site in other.sites]) @ inverse
    difference = other_positions - positions
    difference -= difference[0]
    return bool(
        numpy.abs(difference - numpy.rint(difference)).max() < _POSITION_TOLERANCE
    )


def parse_multipole_ph_input(content):
    """Return the q-point and the file names of a ``ph.in.XX`` of ``multipole.py``.

    The file is the ``ph.in`` template with the index filled in, followed by one
    line with the q-point in cartesian coordinates in units of ``2 pi / alat``.

    :returns: dict with ``qpoint`` (list of three floats), ``fildrho`` and
        ``fildvscf``.
    :raises ValueError: if one of them cannot be read.
    """
    namelist, separator, tail = content.partition("\n/")
    if not separator:
        raise ValueError("no end of the `&inputph` namelist")

    result = {}
    for key in ("fildrho", "fildvscf"):
        match = re.search(rf"{key}\s*=\s*['\"]([^'\"]+)['\"]", namelist, re.IGNORECASE)
        if match is None:
            raise ValueError(f"`{key}` is not set")
        result[key] = match.group(1)

    for line in tail.splitlines():
        tokens = line.split()
        if len(tokens) != 3:
            continue
        try:
            result["qpoint"] = [float(token) for token in tokens]
        except ValueError:
            continue
        return result
    raise ValueError("no q-point after the namelist")


def validate_inputs(inputs, _):
    """Validate the inputs of the `QuadrupoleWorkChain`."""
    if "scf_parent_folder" not in inputs:
        if "structure" not in inputs:
            return "Provide `structure` or `scf_parent_folder`."
        if "pw_base" not in inputs or "pw" not in inputs["pw_base"]:
            return "Without `scf_parent_folder` the `pw_base` inputs are required."
        return None

    scf_parent_folder = inputs["scf_parent_folder"]
    scf_structure = get_scf_structure(scf_parent_folder)
    if scf_structure is None:
        if "structure" not in inputs:
            return (
                "`scf_parent_folder` does not record the structure of its SCF "
                "run: provide `structure`."
            )
        return None

    if "structure" in inputs and not structures_match(
        scf_structure, inputs["structure"]
    ):
        return (
            f"`structure` <{inputs['structure'].pk}> differs from the structure "
            f"<{scf_structure.pk}> of `scf_parent_folder`. `ph.x` runs on the "
            "structure of the SCF, and so the quadrupoles belong to it: leave "
            "`structure` out, or pass the SCF structure. To use the result for "
            "another orientation of the crystal, transform it with "
            "`aiida_epw.tools.quadrupole.rotate_quadrupole_to_structure`."
        )

    creator = scf_parent_folder.creator
    if "parameters" in creator.inputs:
        system = creator.inputs.parameters.get_dict().get("SYSTEM", {})
        if system.get("occupations", "fixed") in _METALLIC_OCCUPATIONS:
            return (
                "The SCF of `scf_parent_folder` used "
                f"`occupations = '{system['occupations']}'`: `ph.x` with "
                "`lmultipole` works only with fixed occupations."
            )
    return None


class QuadrupoleWorkChain(ProtocolMixin, WorkChain):
    """Work chain to compute the dynamical quadrupoles of an insulator.

    1. Optional SCF (`PwBaseWorkChain`), unless ``scf_parent_folder`` is given.
    2. Symmetry analysis with ``multipole.py`` to find the number of q-points,
       unless ``nq`` is given.
    3. Pre-processing with ``multipole.py -p``: writes one ``ph.in.XX`` per
       q-point.
    4. One `PhBaseWorkChain` per q-point with ``lmultipole``.
    5. Post-processing with ``multipole.py -f``: fits ``quadrupole.fmt``.

    The quadrupoles belong to the structure of the SCF run. With
    ``scf_parent_folder`` this is the structure of that SCF, which is also
    returned as the ``structure`` output; a ``structure`` input is optional then
    and must be the same crystal in the same orientation.
    """

    @classmethod
    def define(cls, spec):
        """Define the process specification."""
        super().define(spec)

        spec.expose_inputs(
            PhBaseWorkChain,
            namespace="ph_base",
            exclude=(
                "clean_workdir",
                "ph.parent_folder",
                "qpoints",
                "qpoints_distance",
            ),
            namespace_options={
                "help": (
                    "Inputs for the `PhBaseWorkChain` of every q-point. The "
                    "work chain adds `lmultipole`, `fildrho`, `fildvscf` and the "
                    "q-point; everything else (`INPUTPH` parameters, options, "
                    "`max_iterations`, ...) is used as given."
                )
            },
        )
        spec.expose_inputs(
            PwBaseWorkChain,
            namespace="pw_base",
            exclude=(
                "clean_workdir",
                "pw.structure",
            ),
            namespace_options={
                "help": (
                    "Inputs for the `PwBaseWorkChain` of the SCF. Required "
                    "without `scf_parent_folder`."
                ),
                "required": False,
                "populate_defaults": False,
            },
        )
        spec.input(
            "structure",
            valid_type=orm.StructureData,
            required=False,
            help=(
                "The structure. Required without `scf_parent_folder`. With "
                "`scf_parent_folder` the structure of that SCF is used; if "
                "given, this input has to match it."
            ),
        )
        spec.input(
            "scf_parent_folder",
            valid_type=orm.RemoteData,
            required=False,
            help="Folder of a finished SCF. Without it an SCF is run first.",
        )
        spec.input(
            "scf_protocol",
            valid_type=orm.Str,
            default=lambda: orm.Str("stringent"),
            help=(
                "Protocol that `get_builder_from_protocol` used for the "
                "`pw_base` inputs. Informative only."
            ),
        )
        spec.input(
            "multipole_script",
            valid_type=(orm.RemoteData, orm.SinglefileData),
            help=(
                "The `multipole.py` script: a `RemoteData` with the path of the "
                "script on the computer of `shell_code`, or the file itself."
            ),
        )
        spec.input(
            "shell_code",
            valid_type=orm.AbstractCode,
            help="Code that runs `python3` for `multipole.py` (aiida-shell).",
        )
        spec.input(
            "shell_options",
            valid_type=orm.Dict,
            required=False,
            help=(
                "`metadata.options` for the `multipole.py` jobs, e.g. resources, "
                "queue or account."
            ),
        )
        spec.input(
            "order",
            valid_type=orm.Int,
            default=lambda: orm.Int(_DEFAULT_ORDER),
            help="Highest order of the multipole expansion (`--order`).",
        )
        spec.input(
            "nq",
            valid_type=orm.Int,
            required=False,
            help=(
                "Number of q-points. By default it follows from the number of "
                "free tensor components found by the symmetry analysis."
            ),
        )
        spec.input(
            "seed",
            valid_type=orm.Int,
            required=False,
            help="Seed of the random q-points (`--seed`).",
        )
        spec.input(
            "clean_workdir",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            help=(
                "If `True`, clean the work directories of the `ph.x` runs and of "
                "the analysis and pre-processing jobs when the work chain ends. "
                "The SCF folder and the post-processing folder "
                "(`quadrupole_remote`) are kept."
            ),
        )
        spec.inputs.validator = validate_inputs

        spec.outline(
            cls.setup,
            if_(cls.should_run_scf)(
                cls.run_scf,
                cls.inspect_scf,
            ),
            if_(cls.should_run_analysis)(
                cls.run_symmetry_analysis,
                cls.inspect_symmetry_analysis,
            ),
            cls.run_preprocessing,
            cls.inspect_preprocessing,
            cls.run_phonons,
            cls.inspect_phonons,
            cls.run_postprocessing,
            cls.inspect_postprocessing,
            cls.results,
        )

        spec.output("quadrupole_fmt", valid_type=orm.SinglefileData)
        spec.output(
            "quadrupole_remote",
            valid_type=orm.RemoteData,
            help="Remote folder that contains `quadrupole.fmt`.",
        )
        spec.output(
            "structure",
            valid_type=orm.StructureData,
            help="The structure of the SCF run, which the quadrupoles belong to.",
        )

        spec.exit_code(
            300, "ERROR_PHONON_FAILED", message="One of the ph.x calculations failed."
        )
        spec.exit_code(
            301,
            "ERROR_NO_INPUT_FILES",
            message="Preprocessing did not generate any ph.in.XX files.",
        )
        spec.exit_code(302, "ERROR_SCF_FAILED", message="The SCF calculation failed.")
        spec.exit_code(
            303,
            "ERROR_PREPROCESSING_FAILED",
            message="The preprocessing step failed.",
        )
        spec.exit_code(
            304,
            "ERROR_ANALYSIS_PARSING_FAILED",
            message="Failed to parse the multipole symmetry-analysis output.",
        )
        spec.exit_code(
            305,
            "ERROR_ANALYSIS_FAILED",
            message="The multipole symmetry analysis failed.",
        )
        spec.exit_code(
            306,
            "ERROR_INVALID_PH_INPUT",
            message="A ph.in.XX file of the preprocessing could not be read.",
        )
        spec.exit_code(
            307,
            "ERROR_MISSING_PHONON_OUTPUT",
            message="A ph.x calculation did not return its drho/drhodv files.",
        )
        spec.exit_code(
            308,
            "ERROR_POSTPROCESSING_FAILED",
            message="The postprocessing step failed or wrote no quadrupole.fmt.",
        )

    @classmethod
    def get_protocol_filepath(cls):
        """Return ``pathlib.Path`` to the ``.yaml`` file that defines the protocols."""
        from importlib_resources import files

        from aiida_epw.workflows import protocols

        return files(protocols) / "quadrupole.yaml"

    @classmethod
    def get_builder_from_protocol(
        cls,
        codes,
        structure,
        multipole_script,
        scf_parent_folder=None,
        protocol=None,
        scf_protocol="stringent",
        overrides=None,
        order=None,
        nq=None,
        seed=None,
        **kwargs,
    ):
        """Return a builder prepopulated with inputs selected according to the chosen protocol.

        :param codes: dictionary of codes. Required: ``ph``. ``pw`` is needed
            without ``scf_parent_folder``. ``shell`` (the ``python3`` code for
            ``multipole.py``) is set as ``shell_code`` if present.
        :param structure: the structure. May be ``None`` with
            ``scf_parent_folder``: the structure of that SCF is used.
        :param multipole_script: the ``multipole.py`` script.
        :param scf_parent_folder: folder of a finished SCF. Without it an SCF
            is run.
        :param protocol: protocol for the ``ph.x`` calculations.
        :param scf_protocol: protocol for the SCF, if it is run.
        :param overrides: optional dictionary of inputs to override the defaults.
        :param order: highest multipole order (``--order``).
        :param nq: number of q-points; by default from the symmetry analysis.
        :param seed: seed of the random q-points.
        :param kwargs: passed to the builders of `PwBaseWorkChain` and
            `PhBaseWorkChain`, e.g. ``options``.
        """
        overrides = copy.deepcopy(overrides) if overrides else {}
        inputs = cls.get_protocol_inputs(protocol, overrides)

        builder = cls.get_builder()
        builder.multipole_script = multipole_script
        if structure is not None:
            builder.structure = structure
        if "shell" in codes:
            builder.shell_code = codes["shell"]
        if "shell_options" in inputs:
            builder.shell_options = orm.Dict(inputs["shell_options"])

        builder.order = orm.Int(inputs["order"] if order is None else order)
        if nq is not None:
            builder.nq = orm.Int(nq)
        if seed is not None:
            builder.seed = orm.Int(seed)
        builder.clean_workdir = orm.Bool(inputs["clean_workdir"])

        if scf_parent_folder is not None:
            builder.scf_parent_folder = scf_parent_folder
            # No SCF is run: drop the namespace so its empty ports are not
            # validated.
            builder.pop("pw_base", None)
        else:
            if "pw" not in codes:
                raise ValueError(
                    "'pw' code is required when scf_parent_folder is not provided."
                )
            if structure is None:
                raise ValueError(
                    "`structure` is required when scf_parent_folder is not provided."
                )
            builder.scf_protocol = orm.Str(scf_protocol)
            pw_base = PwBaseWorkChain.get_builder_from_protocol(
                code=codes["pw"],
                structure=structure,
                protocol=scf_protocol,
                overrides=inputs.get("pw_base", None),
                # `lmultipole` works only with fixed occupations.
                electronic_type=ElectronicType.INSULATOR,
                **kwargs,
            )
            pw_base.pop("clean_workdir", None)
            pw_base.pw.pop("structure", None)
            builder.pw_base = pw_base

        ph_base = PhBaseWorkChain.get_builder_from_protocol(
            codes["ph"],
            None,
            protocol,
            overrides=inputs.get("ph_base", None),
            **kwargs,
        )
        ph_base.pop("clean_workdir", None)
        ph_base.pop("qpoints_distance", None)
        ph_base.pop("qpoints_force_parity", None)
        builder.ph_base = ph_base

        return builder

    def setup(self):
        """Set the structure, the lattice parameter and the script location."""
        structure = None
        if "scf_parent_folder" in self.inputs:
            structure = get_scf_structure(self.inputs.scf_parent_folder)
            if structure is None:
                self.report(
                    "`scf_parent_folder` does not record its structure: trusting "
                    "the `structure` input."
                )
        if structure is None:
            structure = self.inputs.structure
        self.ctx.structure = structure

        # QE takes alat = |a1| for `ibrav = 0`. `multipole.py` writes the
        # q-points in units of 2 pi / alat, so it has to get the same number.
        self.ctx.alat = float(numpy.linalg.norm(structure.cell[0]))
        self.ctx.alat_str = f"{self.ctx.alat:.10f}A"
        self.ctx.order = self.inputs.order.value

        # Header of the ph.x inputs. `multipole.py` replaces `{}` by the index
        # of the q-point and appends the q-point.
        ph_in_template = (
            "&inputph\n"
            "outdir='./out/',\n"
            "prefix='aiida',\n"
            "lmultipole = .true.\n"
            "fildrho = 'drho.dat.{}'\n"
            "fildvscf = 'drhodv.dat.{}'\n"
            "/\n"
        )
        self.ctx.ph_in_template = orm.SinglefileData(
            io.BytesIO(ph_in_template.encode("utf-8")), filename="ph.in"
        )

        script = self.inputs.multipole_script
        if isinstance(script, orm.SinglefileData):
            self.ctx.multipole_filename = script.filename
            self.ctx.multipole_file_dir = script.filename
        else:
            self.ctx.multipole_filename = None
            self.ctx.multipole_file_dir = script.get_remote_path()

    def get_scf_remote_folder(self):
        """Return the SCF folder: the input, or the one of the SCF that was run."""
        if "scf_parent_folder" in self.inputs:
            return self.inputs.scf_parent_folder
        return self.ctx.scf_remote_folder

    def should_run_scf(self):
        """Run the SCF only if ``scf_parent_folder`` is not provided."""
        return "scf_parent_folder" not in self.inputs

    def run_scf(self):
        """Run the SCF with the `PwBaseWorkChain`."""
        inputs = AttributeDict(
            self.exposed_inputs(PwBaseWorkChain, namespace="pw_base")
        )
        inputs.pw.structure = self.inputs.structure
        inputs.metadata.call_link_label = "scf"

        workchain_node = self.submit(PwBaseWorkChain, **inputs)
        self.report(f"launching PwBaseWorkChain<{workchain_node.pk}> for the SCF")

        return ToContext(workchain_scf=workchain_node)

    def inspect_scf(self):
        """Verify that the SCF finished successfully and keep its folder."""
        workchain = self.ctx.workchain_scf

        if not workchain.is_finished_ok:
            self.report(
                f"PwBaseWorkChain<{workchain.pk}> failed with exit status {workchain.exit_status}"
            )
            return self.exit_codes.ERROR_SCF_FAILED

        self.ctx.scf_remote_folder = workchain.outputs.remote_folder
        # A relaxation would change the structure the quadrupoles belong to.
        scf_structure = get_scf_structure(self.ctx.scf_remote_folder)
        if scf_structure is not None:
            self.ctx.structure = scf_structure

    def _get_scf_input_nodes(self):
        """Return ``(nodes, filenames, prepend_text)`` that provide ``scf.in``.

        ``multipole.py`` only reads the cell and the atoms from ``scf.in``. The
        input file of the SCF is in the AiiDA repository, so it is passed as a
        file. Only if it is not available, the SCF folder is copied instead.
        """
        if "scf_input" not in self.ctx:
            creator = self.get_scf_remote_folder().creator
            filename = None
            if creator is not None:
                filename = creator.base.attributes.get("input_filename", "aiida.in")
                if filename not in creator.base.repository.list_object_names():
                    filename = None
            if filename is None:
                self.ctx.scf_input = None
            else:
                content = creator.base.repository.get_object_content(
                    filename, mode="rb"
                )
                self.ctx.scf_input = orm.SinglefileData(
                    io.BytesIO(content), filename="scf.in"
                ).store()

        if self.ctx.scf_input is None:
            return (
                {"scf_data": self.get_scf_remote_folder()},
                {},
                "cp aiida.in scf.in\n",
            )
        return {"scf_in": self.ctx.scf_input}, {"scf_in": "scf.in"}, ""

    def _get_shell_inputs(self, label, arguments, output_filename, scf_input=True):
        """Return the inputs of a `ShellJob` that runs ``multipole.py``."""
        options = (
            self.inputs.shell_options.get_dict()
            if "shell_options" in self.inputs
            else {}
        )
        options["output_filename"] = output_filename
        nodes, filenames = {}, {}

        if scf_input:
            nodes, filenames, prepend_text = self._get_scf_input_nodes()
            if prepend_text:
                options["prepend_text"] = options.get("prepend_text", "") + prepend_text

        if self.ctx.multipole_filename:
            nodes["multipole_script_node"] = self.inputs.multipole_script
            filenames["multipole_script_node"] = self.ctx.multipole_filename

        return {
            "code": self.inputs.shell_code,
            "arguments": orm.List(
                [
                    self.ctx.multipole_file_dir,
                    *arguments,
                    "--order",
                    str(self.ctx.order),
                    "--alat",
                    self.ctx.alat_str,
                ]
            ),
            "nodes": nodes,
            "filenames": filenames,
            "metadata": {"label": label, "options": options},
        }

    def should_run_analysis(self):
        """Run the symmetry analysis only if ``nq`` is not given."""
        return "nq" not in self.inputs

    def run_symmetry_analysis(self):
        """Run ``multipole.py -e`` to count the free tensor components."""
        inputs = self._get_shell_inputs("MultipoleAnalysis", ["-e"], "analysis.out")
        inputs["metadata"]["call_link_label"] = "multipole_analysis"

        future = self.submit(MultipoleAnalysis, **inputs)
        self.report(f"launching the multipole symmetry analysis<{future.pk}>")
        return ToContext(analysis=future)

    def inspect_symmetry_analysis(self):
        """Read the number of free components and set the number of q-points."""
        analysis = self.ctx.analysis
        if not analysis.is_finished_ok or "analysis_out" not in analysis.outputs:
            self.report(f"the symmetry analysis<{analysis.pk}> failed")
            return self.exit_codes.ERROR_ANALYSIS_FAILED

        content = analysis.outputs.analysis_out.get_content()
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")
        match = re.search(r"Total number of free components:\s+(\d+)", content)
        if match is None:
            self.report(
                "Could not find 'Total number of free components' in the "
                "analysis output."
            )
            return self.exit_codes.ERROR_ANALYSIS_PARSING_FAILED

        free_components = int(match.group(1))
        number_atoms = len(self.ctx.structure.sites)
        self.ctx.nq = max(1, math.ceil(free_components / (2.0 * number_atoms)))
        self.report(
            f"{free_components} free components, {number_atoms} atoms: "
            f"{self.ctx.nq} q-points"
        )

    def run_preprocessing(self):
        """Run ``multipole.py -e -p`` to write the ``ph.in.XX`` files."""
        number_qpoints = self.inputs.nq.value if "nq" in self.inputs else self.ctx.nq

        inputs = self._get_shell_inputs(
            "MultipolePreprocessing",
            ["-e", "-p", "--ir_q", "--nq", str(number_qpoints)]
            + (
                ["--seed", str(self.inputs.seed.value)] if "seed" in self.inputs else []
            ),
            "preprocessing.out",
        )
        inputs["nodes"]["ph_in"] = self.ctx.ph_in_template
        inputs["filenames"]["ph_in"] = "ph.in"
        inputs["outputs"] = orm.List(["ph.in.*"])
        inputs["metadata"]["call_link_label"] = "multipole_preprocessing"

        future = self.submit(MultipolePreprocessing, **inputs)
        self.report(f"launching the multipole pre-processing<{future.pk}>")
        return ToContext(preproc=future)

    def inspect_preprocessing(self):
        """Read the q-points from the generated ``ph.in.XX`` files."""
        preproc = self.ctx.preproc
        if not preproc.is_finished_ok:
            self.report(f"the pre-processing<{preproc.pk}> failed")
            return self.exit_codes.ERROR_PREPROCESSING_FAILED

        names = [name for name in preproc.outputs if re.fullmatch(r"ph_in_\d+", name)]
        if not names:
            self.report("the pre-processing wrote no ph.in.XX file")
            return self.exit_codes.ERROR_NO_INPUT_FILES

        phonons = []
        for name in sorted(names, key=lambda name: int(name.rsplit("_", 1)[1])):
            content = preproc.outputs[name].get_content()
            if isinstance(content, bytes):
                content = content.decode("utf-8", errors="replace")
            try:
                phonon = parse_multipole_ph_input(content)
            except ValueError as exception:
                self.report(f"cannot read `{name}`: {exception}")
                return self.exit_codes.ERROR_INVALID_PH_INPUT
            phonon["suffix"] = name.rsplit("_", 1)[1]
            phonons.append(phonon)

        self.ctx.phonons = phonons
        self.report(f"{len(phonons)} q-points from the pre-processing")

    def _get_ph_inputs(self, phonon):
        """Return the `PhBaseWorkChain` inputs for one q-point of ``multipole.py``."""
        inputs = AttributeDict(
            self.exposed_inputs(PhBaseWorkChain, namespace="ph_base")
        )

        parameters = inputs.ph.parameters.get_dict()
        parameters.setdefault("INPUTPH", {}).update(
            {
                "lmultipole": True,
                "fildrho": phonon["fildrho"],
                "fildvscf": phonon["fildvscf"],
            }
        )
        inputs.ph.parameters = orm.Dict(parameters)

        if "settings" in inputs.ph:
            settings = inputs.ph.settings.get_dict()
            dropped = [key for key in _INCOMPATIBLE_PH_SETTINGS if key in settings]
            if dropped:
                for key in dropped:
                    settings.pop(key)
                inputs.ph.settings = orm.Dict(settings)

        # The q-point of `multipole.py` is cartesian in units of 2 pi / alat.
        qpoints = orm.KpointsData()
        qpoints.set_cell_from_structure(self.ctx.structure)
        qpoints.set_kpoints(
            [[2.0 * numpy.pi / self.ctx.alat * value for value in phonon["qpoint"]]],
            cartesian=True,
        )
        inputs.qpoints = qpoints
        inputs.ph.parent_folder = self.get_scf_remote_folder()

        metadata = copy.deepcopy(dict(inputs.ph.get("metadata", {})))
        options = metadata.setdefault("options", {})
        options["additional_retrieve_list"] = [
            *options.get("additional_retrieve_list", []),
            phonon["fildrho"],
            phonon["fildvscf"],
        ]
        inputs.ph.metadata = metadata
        inputs.metadata = {
            **inputs.get("metadata", {}),
            "call_link_label": f"ph_{phonon['suffix']}",
        }
        return inputs

    def run_phonons(self):
        """Run one `PhBaseWorkChain` with ``lmultipole`` per q-point."""
        for phonon in self.ctx.phonons:
            inputs = self._get_ph_inputs(phonon)
            future = self.submit(PhBaseWorkChain, **inputs)
            self.report(
                f"launching PhBaseWorkChain<{future.pk}> for q-point {phonon['suffix']}"
            )
            self.to_context(ph_calculations=append_(future))

    def inspect_phonons(self):
        """Verify that every ``ph.x`` run finished and returned its files."""
        for phonon, workchain in zip(self.ctx.phonons, self.ctx.ph_calculations):
            if not workchain.is_finished_ok:
                self.report(
                    f"PhBaseWorkChain<{workchain.pk}> (q-point {phonon['suffix']}) "
                    f"failed with exit status {workchain.exit_status}"
                )
                return self.exit_codes.ERROR_PHONON_FAILED

            retrieved = workchain.outputs.retrieved.base.repository.list_object_names()
            for filename in (phonon["fildrho"], phonon["fildvscf"]):
                if filename not in retrieved:
                    self.report(
                        f"PhBaseWorkChain<{workchain.pk}> did not return `{filename}`"
                    )
                    return self.exit_codes.ERROR_MISSING_PHONON_OUTPUT

    def run_postprocessing(self):
        """Run ``multipole.py -f`` on the files of all ``ph.x`` runs."""
        inputs = self._get_shell_inputs(
            "MultipolePostprocessing", ["-f"], "postprocessing.out", scf_input=False
        )
        # The pre-processing folder has scf.in, the q-points and the symmetry data.
        inputs["nodes"]["preproc_data"] = self.ctx.preproc.outputs.remote_folder

        for phonon, workchain in zip(self.ctx.phonons, self.ctx.ph_calculations):
            repository = workchain.outputs.retrieved.base.repository
            for prefix, filename in (
                ("drho", phonon["fildrho"]),
                ("drhodv", phonon["fildvscf"]),
            ):
                key = f"{prefix}_{phonon['suffix']}"
                inputs["nodes"][key] = orm.SinglefileData(
                    io.BytesIO(repository.get_object_content(filename, mode="rb")),
                    filename=filename,
                )
                inputs["filenames"][key] = filename

        inputs["outputs"] = orm.List(["quadrupole.fmt"])
        inputs["metadata"]["call_link_label"] = "multipole_postprocessing"

        future = self.submit(MultipolePostprocessing, **inputs)
        self.report(f"launching the multipole post-processing<{future.pk}>")
        return ToContext(postproc=future)

    def inspect_postprocessing(self):
        """Verify that the post-processing wrote ``quadrupole.fmt``."""
        postproc = self.ctx.postproc
        if not postproc.is_finished_ok or "quadrupole_fmt" not in postproc.outputs:
            self.report(
                f"the post-processing<{postproc.pk}> failed or wrote no "
                f"quadrupole.fmt; outputs: {sorted(postproc.outputs)}"
            )
            return self.exit_codes.ERROR_POSTPROCESSING_FAILED

    def results(self):
        """Attach ``quadrupole.fmt``, its folder and the structure it belongs to."""
        outputs = self.ctx.postproc.outputs
        self.out("quadrupole_fmt", outputs.quadrupole_fmt)
        self.out("quadrupole_remote", outputs.remote_folder)
        self.out("structure", self.ctx.structure)
        self.report(
            f"quadrupole.fmt<{outputs.quadrupole_fmt.pk}> for "
            f"StructureData<{self.ctx.structure.pk}>"
        )

    def on_terminated(self):
        """Clean the work directories of the intermediate steps, if requested."""
        super().on_terminated()

        if not self.inputs.clean_workdir.value:
            return

        cleaned = []
        for called in self.node.called:
            label = (
                called.base.links.get_incoming(
                    link_type=(LinkType.CALL_CALC, LinkType.CALL_WORK)
                )
                .one()
                .link_label
            )
            if not (
                label.startswith("ph_")
                or label in ("multipole_analysis", "multipole_preprocessing")
            ):
                continue
            calculations = [called, *called.called_descendants]
            for calculation in calculations:
                if not isinstance(calculation, orm.CalcJobNode):
                    continue
                try:
                    calculation.outputs.remote_folder._clean()  # noqa: SLF001
                    cleaned.append(calculation.pk)
                except (OSError, KeyError, AttributeError):
                    pass

        if cleaned:
            self.report(
                f"cleaned remote folders of calculations: {' '.join(map(str, cleaned))}"
            )
