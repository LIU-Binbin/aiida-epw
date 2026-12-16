"""Tests for the `QuadrupoleWorkChain`."""

import io
from types import SimpleNamespace

import numpy
import pytest
from aiida import orm
from aiida.common import LinkType
from aiida.common.folders import SandboxFolder
from aiida.engine.utils import instantiate_process
from aiida.manage import get_manager

from aiida_epw.workflows.quadrupole import (
    QuadrupoleWorkChain,
    parse_multipole_ph_input,
    structures_match,
    validate_inputs,
)

ALAT = 3.84  # angstrom, |a1| of the fcc cell below
PH_INPUT = """&inputph
outdir='./out/',
prefix='aiida',
lmultipole = .true.
fildrho = 'drho.dat.{0}'
fildvscf = 'drhodv.dat.{0}'
/
  -0.00964631   -0.00001875    0.00263599
"""


def _zincblende(anion=(0.25, 0.25, 0.25), symbols=("Ga", "N"), shift=(0.0, 0.0, 0.0)):
    """Return a zincblende cell with ``|a1| = ALAT`` and the anion at ``anion``."""
    half = ALAT / numpy.sqrt(2.0)
    cell = numpy.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    structure = orm.StructureData(cell=cell.tolist())
    for symbol, crystal in zip(symbols, ((0.0, 0.0, 0.0), anion)):
        position = (numpy.array(crystal) + numpy.array(shift)) @ cell
        structure.append_atom(position=position.tolist(), symbols=symbol)
    return structure


@pytest.fixture
def generate_scf_folder(aiida_localhost):
    """Return a function that makes the remote folder of a finished ``pw.x`` run."""

    def _generate(structure, occupations="fixed", with_creator=True):
        remote = orm.RemoteData(computer=aiida_localhost, remote_path="/scratch/scf")
        if not with_creator:
            return remote.store()

        creator = orm.CalcJobNode(
            computer=aiida_localhost,
            process_type="aiida.calculations:quantumespresso.pw",
        )
        creator.set_option("resources", {"num_machines": 1})
        creator.set_option("input_filename", "aiida.in")
        creator.base.links.add_incoming(
            structure.store(), LinkType.INPUT_CALC, "structure"
        )
        creator.base.links.add_incoming(
            orm.Dict({"SYSTEM": {"occupations": occupations}}).store(),
            LinkType.INPUT_CALC,
            "parameters",
        )
        creator.base.repository.put_object_from_filelike(
            io.BytesIO(b"&CONTROL\n/\nCELL_PARAMETERS angstrom\n"), "aiida.in"
        )
        creator.store()
        remote.base.links.add_incoming(creator, LinkType.CREATE, "remote_folder")
        return remote.store()

    return _generate


@pytest.fixture
def generate_inputs(aiida_localhost, aiida_code_installed, generate_scf_folder):
    """Return a function that makes `QuadrupoleWorkChain` inputs with an SCF folder."""

    def _generate(scf_structure=None, **overrides):
        scf_structure = scf_structure or _zincblende()
        inputs = {
            "scf_parent_folder": generate_scf_folder(scf_structure),
            "multipole_script": orm.RemoteData(
                computer=aiida_localhost, remote_path="/opt/multipole.py"
            ),
            "shell_code": aiida_code_installed(
                default_calc_job_plugin="core.shell",
                filepath_executable="/usr/bin/python3",
                label="python3",
            ),
            "nq": orm.Int(2),
            "seed": orm.Int(11),
            "ph_base": {
                "max_iterations": orm.Int(3),
                "ph": {
                    "code": aiida_code_installed(
                        default_calc_job_plugin="quantumespresso.ph",
                        filepath_executable="/bin/true",
                        label="ph",
                    ),
                    "parameters": orm.Dict(
                        {
                            "INPUTPH": {
                                "tr2_ph": 1.0e-18,
                                "alpha_mix(1)": 0.4,
                                "nmix_ph": 8,
                            }
                        }
                    ),
                    "settings": orm.Dict(
                        {"PREPARE_FOR_EPW": True, "CMDLINE": ["-nk", "4"]}
                    ),
                    "metadata": {
                        "options": {
                            "resources": {"num_machines": 1},
                            "max_wallclock_seconds": 3600,
                        }
                    },
                },
            },
        }
        inputs.update(overrides)
        return inputs

    return _generate


@pytest.fixture
def generate_workchain(generate_inputs):
    """Return a function that instantiates the work chain and captures submissions."""

    def _generate(**kwargs):
        runner = get_manager().get_runner()
        process = instantiate_process(
            runner, QuadrupoleWorkChain, **generate_inputs(**kwargs)
        )
        process.submitted = []

        def submit(process_class, **inputs):
            process.submitted.append((process_class, inputs))
            return orm.WorkChainNode().store()

        process.submit = submit
        return process

    return _generate


def _outputs(**nodes):
    """Return a stand-in for the outputs of a process node."""

    class Outputs(dict):
        __getattr__ = dict.__getitem__

    return Outputs(nodes)


def _preprocessing(suffixes):
    """Return a finished pre-processing job with one ``ph.in.XX`` per suffix."""
    return SimpleNamespace(
        pk=1,
        is_finished_ok=True,
        outputs=_outputs(
            ph_in=orm.SinglefileData(io.BytesIO(b"template")),
            remote_folder="preproc-folder",
            **{
                f"ph_in_{suffix}": orm.SinglefileData(
                    io.BytesIO(PH_INPUT.format(suffix).encode())
                )
                for suffix in suffixes
            },
        ),
    )


def test_parse_multipole_ph_input():
    """The q-point and the file names are read from a generated ``ph.in.XX``."""
    result = parse_multipole_ph_input(PH_INPUT.format("07"))

    assert result == {
        "fildrho": "drho.dat.07",
        "fildvscf": "drhodv.dat.07",
        "qpoint": [-0.00964631, -0.00001875, 0.00263599],
    }


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("&inputph\nfildrho = 'a'\nfildvscf = 'b'\n", "end of the"),
        ("&inputph\nfildvscf = 'b'\n/\n0 0 0\n", "fildrho"),
        ("&inputph\nfildrho = 'a'\nfildvscf = 'b'\n/\n", "no q-point"),
    ],
)
def test_parse_multipole_ph_input_invalid(content, match):
    """An unexpected ``ph.in.XX`` raises instead of running a wrong q-point."""
    with pytest.raises(ValueError, match=match):
        parse_multipole_ph_input(content)


def test_structures_match(aiida_profile):
    """Only the same crystal in the same orientation and atom order matches."""
    reference = _zincblende()

    assert structures_match(reference, _zincblende())
    # A common shift, or one atom moved by a lattice vector, changes nothing.
    assert structures_match(reference, _zincblende(shift=(0.1, 0.2, 0.3)))
    assert structures_match(reference, _zincblende(anion=(1.25, 0.25, -0.75)))
    # The other zincblende setting is the crystal rotated by 90 degrees: Q -> -Q.
    assert not structures_match(reference, _zincblende(anion=(0.75, 0.75, -0.25)))
    # Another atom order changes the rows of quadrupole.fmt.
    assert not structures_match(reference, _zincblende(symbols=("N", "Ga")))


def test_validate_inputs_rejects_other_orientation(generate_inputs):
    """A `structure` that is not the one of the SCF is an error, not a label."""
    inputs = generate_inputs(structure=_zincblende(anion=(0.75, 0.75, -0.25)))

    message = validate_inputs(inputs, None)

    assert "differs from the structure" in message
    assert "rotate_quadrupole_to_structure" in message


def test_validate_inputs_accepts_matching_or_missing_structure(generate_inputs):
    """With an SCF folder the `structure` input is optional."""
    assert validate_inputs(generate_inputs(), None) is None
    assert validate_inputs(generate_inputs(structure=_zincblende()), None) is None


def test_validate_inputs_requires_structure_source(
    generate_inputs, generate_scf_folder
):
    """Some input has to define the structure and the SCF."""
    inputs = generate_inputs()
    inputs["scf_parent_folder"] = generate_scf_folder(None, with_creator=False)
    assert "provide `structure`" in validate_inputs(inputs, None)

    inputs["structure"] = _zincblende()
    assert validate_inputs(inputs, None) is None

    inputs.pop("scf_parent_folder")
    assert "`pw_base` inputs are required" in validate_inputs(inputs, None)

    inputs.pop("structure")
    assert "Provide `structure` or `scf_parent_folder`" in validate_inputs(inputs, None)


def test_validate_inputs_rejects_metallic_scf(generate_inputs, generate_scf_folder):
    """`lmultipole` does not work with smearing: fail before submitting."""
    inputs = generate_inputs()
    inputs["scf_parent_folder"] = generate_scf_folder(
        _zincblende(), occupations="smearing"
    )

    assert "fixed occupations" in validate_inputs(inputs, None)


def test_setup_uses_scf_structure(generate_workchain):
    """The structure and alat come from the SCF, whatever node `structure` is."""
    scf_structure = _zincblende()
    process = generate_workchain(
        scf_structure=scf_structure, structure=_zincblende(shift=(0.1, 0.0, 0.0))
    )

    process.setup()

    assert process.ctx.structure.uuid == scf_structure.uuid
    assert process.ctx.alat == pytest.approx(ALAT)
    assert process.ctx.alat_str == f"{ALAT:.10f}A"
    assert process.ctx.order == 5


def test_preprocessing_gets_scf_input_file(generate_workchain):
    """`multipole.py` gets `scf.in` as a file: the SCF folder is not copied."""
    process = generate_workchain(order=orm.Int(6))
    process.setup()

    process.run_preprocessing()

    _, inputs = process.submitted[0]
    assert inputs["arguments"].get_list() == [
        "/opt/multipole.py",
        "-e",
        "-p",
        "--ir_q",
        "--nq",
        "2",
        "--seed",
        "11",
        "--order",
        "6",
        "--alat",
        f"{ALAT:.10f}A",
    ]
    assert set(inputs["nodes"]) == {"scf_in", "ph_in"}
    assert inputs["filenames"] == {"scf_in": "scf.in", "ph_in": "ph.in"}
    assert inputs["nodes"]["scf_in"].get_content().startswith("&CONTROL")
    assert "prepend_text" not in inputs["metadata"]["options"]
    assert inputs["outputs"].get_list() == ["ph.in.*"]


def test_preprocessing_copies_folder_without_stored_input(
    generate_workchain, generate_scf_folder
):
    """Without a recorded SCF input file the folder is copied as before."""
    process = generate_workchain(
        scf_parent_folder=generate_scf_folder(None, with_creator=False),
        structure=_zincblende(),
        shell_options=orm.Dict({"account": "project"}),
    )
    process.setup()

    process.run_preprocessing()

    _, inputs = process.submitted[0]
    assert isinstance(inputs["nodes"]["scf_data"], orm.RemoteData)
    assert inputs["metadata"]["options"]["prepend_text"] == "cp aiida.in scf.in\n"
    assert inputs["metadata"]["options"]["account"] == "project"


def test_analysis_sets_number_of_qpoints(generate_workchain):
    """The number of q-points follows from the free tensor components."""
    process = generate_workchain()
    process.setup()
    process.ctx.analysis = SimpleNamespace(
        pk=1,
        is_finished_ok=True,
        outputs=_outputs(
            analysis_out=orm.SinglefileData(
                io.BytesIO(b"- Total number of free components: 9\n")
            )
        ),
    )

    assert process.inspect_symmetry_analysis() is None
    # ceil(9 / (2 * 2 atoms))
    assert process.ctx.nq == 3

    process.ctx.analysis.outputs["analysis_out"] = orm.SinglefileData(
        io.BytesIO(b"nothing useful\n")
    )
    exit_code = process.inspect_symmetry_analysis()
    assert exit_code == QuadrupoleWorkChain.exit_codes.ERROR_ANALYSIS_PARSING_FAILED


def test_inspect_preprocessing_orders_qpoints(generate_workchain):
    """The q-points are sorted by their index, also beyond 99."""
    process = generate_workchain()
    process.setup()
    process.ctx.preproc = _preprocessing(["100", "02", "01"])

    assert process.inspect_preprocessing() is None

    assert [phonon["suffix"] for phonon in process.ctx.phonons] == ["01", "02", "100"]
    assert process.ctx.phonons[2]["fildrho"] == "drho.dat.100"


def test_inspect_preprocessing_failures(generate_workchain):
    """A failed or empty pre-processing stops the work chain."""
    process = generate_workchain()
    process.setup()
    exit_codes = QuadrupoleWorkChain.exit_codes

    process.ctx.preproc = _preprocessing([])
    assert process.inspect_preprocessing() == exit_codes.ERROR_NO_INPUT_FILES

    process.ctx.preproc.is_finished_ok = False
    assert process.inspect_preprocessing() == exit_codes.ERROR_PREPROCESSING_FAILED

    process.ctx.preproc = _preprocessing(["01"])
    process.ctx.preproc.outputs["ph_in_01"] = orm.SinglefileData(io.BytesIO(b"x"))
    assert process.inspect_preprocessing() == exit_codes.ERROR_INVALID_PH_INPUT


def test_phonon_inputs_are_real_ph_inputs(generate_workchain):
    """`ph.x` gets the q-point and the user's parameters as actual inputs."""
    from aiida_quantumespresso.calculations.ph import PhCalculation
    from aiida_quantumespresso.workflows.ph.base import PhBaseWorkChain

    process = generate_workchain()
    process.setup()
    process.ctx.preproc = _preprocessing(["01", "02"])
    process.inspect_preprocessing()

    process.run_phonons()

    assert [entry[0] for entry in process.submitted] == [PhBaseWorkChain] * 2
    assert len(process.ctx.ph_calculations) == 2
    inputs = process.submitted[1][1]

    assert inputs["metadata"]["call_link_label"] == "ph_02"
    assert inputs["max_iterations"].value == 3
    assert inputs["ph"]["parent_folder"].uuid == process.inputs.scf_parent_folder.uuid
    assert inputs["ph"]["parameters"].get_dict() == {
        "INPUTPH": {
            "tr2_ph": 1.0e-18,
            "alpha_mix(1)": 0.4,
            "nmix_ph": 8,
            "lmultipole": True,
            "fildrho": "drho.dat.02",
            "fildvscf": "drhodv.dat.02",
        }
    }
    # `PREPARE_FOR_EPW` would make ph.x write its own `fildvscf`.
    assert inputs["ph"]["settings"].get_dict() == {"CMDLINE": ["-nk", "4"]}
    options = inputs["ph"]["metadata"]["options"]
    assert options["additional_retrieve_list"] == ["drho.dat.02", "drhodv.dat.02"]
    assert options["max_wallclock_seconds"] == 3600
    # No prepend text: the input file is the one AiiDA writes and stores.
    assert not options.get("prepend_text")

    # What `PhCalculation` writes: the same q-point, in units of 2 pi / alat.
    runner = get_manager().get_runner()
    calculation = instantiate_process(
        runner, PhCalculation, qpoints=inputs["qpoints"], **inputs["ph"]
    )
    with SandboxFolder() as folder:
        calculation.prepare_for_submission(folder)
        content = folder.get_content_list() and (
            open(folder.get_abs_path("aiida.in")).read()
        )

    assert "lmultipole = .true." in content
    assert "fildrho = 'drho.dat.02'" in content
    assert "fildvscf = 'drhodv.dat.02'" in content
    assert "nmix_ph = 8" in content
    assert "ldisp = .false." in content
    qpoint = [float(value) for value in content.strip().splitlines()[-1].split()]
    assert qpoint == pytest.approx([-0.00964631, -0.00001875, 0.00263599], abs=1e-10)


def _phonon_workchain(files, finished_ok=True):
    """Return a finished `PhBaseWorkChain` stand-in that retrieved ``files``."""
    retrieved = orm.FolderData()
    for filename, content in files.items():
        retrieved.base.repository.put_object_from_filelike(
            io.BytesIO(content), filename
        )
    return SimpleNamespace(
        pk=2,
        is_finished_ok=finished_ok,
        exit_status=0 if finished_ok else 300,
        outputs=_outputs(retrieved=retrieved),
    )


def test_inspect_phonons(generate_workchain):
    """Every q-point has to finish and to return both files."""
    process = generate_workchain()
    process.setup()
    process.ctx.preproc = _preprocessing(["01"])
    process.inspect_preprocessing()
    exit_codes = QuadrupoleWorkChain.exit_codes
    files = {"drho.dat.01": b"rho", "drhodv.dat.01": b"rhodv"}

    process.ctx.ph_calculations = [_phonon_workchain(files)]
    assert process.inspect_phonons() is None

    process.ctx.ph_calculations = [_phonon_workchain({"drho.dat.01": b"rho"})]
    assert process.inspect_phonons() == exit_codes.ERROR_MISSING_PHONON_OUTPUT

    process.ctx.ph_calculations = [_phonon_workchain(files, finished_ok=False)]
    assert process.inspect_phonons() == exit_codes.ERROR_PHONON_FAILED


def test_postprocessing_collects_files_by_qpoint(generate_workchain):
    """Each file keeps the name of its own q-point."""
    process = generate_workchain()
    process.setup()
    process.ctx.preproc = _preprocessing(["02", "01"])
    process.inspect_preprocessing()
    process.ctx.ph_calculations = [
        _phonon_workchain(
            {
                f"drho.dat.{suffix}": f"rho {suffix}".encode(),
                f"drhodv.dat.{suffix}": f"rhodv {suffix}".encode(),
            }
        )
        for suffix in ("01", "02")
    ]

    process.run_postprocessing()

    _, inputs = process.submitted[0]
    assert inputs["arguments"].get_list() == [
        "/opt/multipole.py",
        "-f",
        "--order",
        "5",
        "--alat",
        f"{ALAT:.10f}A",
    ]
    assert inputs["nodes"]["preproc_data"] == "preproc-folder"
    assert "scf_in" not in inputs["nodes"]
    assert inputs["filenames"] == {
        "drho_01": "drho.dat.01",
        "drhodv_01": "drhodv.dat.01",
        "drho_02": "drho.dat.02",
        "drhodv_02": "drhodv.dat.02",
    }
    assert inputs["nodes"]["drhodv_02"].get_content() == "rhodv 02"
    assert inputs["outputs"].get_list() == ["quadrupole.fmt"]


def test_results_return_the_scf_structure(generate_workchain, aiida_localhost):
    """The structure the quadrupoles belong to is an output."""
    scf_structure = _zincblende()
    process = generate_workchain(scf_structure=scf_structure)
    process.setup()
    quadrupole = orm.SinglefileData(io.BytesIO(b"Q"), filename="quadrupole.fmt")
    folder = orm.RemoteData(computer=aiida_localhost, remote_path="/scratch/post")
    process.ctx.postproc = SimpleNamespace(
        pk=3,
        is_finished_ok=True,
        outputs=_outputs(
            quadrupole_fmt=quadrupole.store(), remote_folder=folder.store()
        ),
    )

    assert process.inspect_postprocessing() is None
    process.results()
    process.update_outputs()

    assert process.node.outputs.structure.uuid == scf_structure.uuid
    assert process.node.outputs.quadrupole_fmt.uuid == quadrupole.uuid

    process.ctx.postproc.outputs.pop("quadrupole_fmt")
    exit_code = process.inspect_postprocessing()
    assert exit_code == QuadrupoleWorkChain.exit_codes.ERROR_POSTPROCESSING_FAILED


def test_builder_from_protocol_with_scf_folder(generate_inputs, aiida_code_installed):
    """The protocol builder needs no structure when the SCF folder is given."""
    inputs = generate_inputs()

    builder = QuadrupoleWorkChain.get_builder_from_protocol(
        codes={"ph": inputs["ph_base"]["ph"]["code"], "shell": inputs["shell_code"]},
        structure=None,
        multipole_script=inputs["multipole_script"],
        scf_parent_folder=inputs["scf_parent_folder"],
        nq=4,
        seed=3,
        overrides={"ph_base": {"ph": {"parameters": {"INPUTPH": {"nmix_ph": 8}}}}},
    )

    assert "structure" not in builder
    assert builder.shell_code.uuid == inputs["shell_code"].uuid
    assert builder.order.value == 5
    assert (builder.nq.value, builder.seed.value) == (4, 3)
    assert builder.clean_workdir.value is False
    parameters = builder.ph_base.ph.parameters.get_dict()["INPUTPH"]
    assert parameters["tr2_ph"] == 1.0e-18
    assert parameters["nmix_ph"] == 8
    assert "settings" not in builder.ph_base.ph or (
        "PREPARE_FOR_EPW" not in builder.ph_base.ph.settings.get_dict()
    )
    assert validate_inputs(builder._inputs(prune=True), None) is None
