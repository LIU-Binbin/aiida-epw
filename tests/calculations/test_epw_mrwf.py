"""Tests for the MRWF inputs of `EpwCalculation` and `EpwBaseWorkChain`."""

import pytest

from aiida import orm
from aiida.common import LinkType
from aiida.plugins.entry_point import format_entry_point_string


def _mesh(mesh):
    kpoints = orm.KpointsData()
    kpoints.set_kpoints_mesh(mesh)
    return kpoints


def _remote(computer, path):
    return orm.RemoteData(remote_path=path, computer=computer)


@pytest.fixture
def generate_inputs_mrwf(fixture_code, fixture_localhost):
    """Return `EpwCalculation` inputs of a coarse run in an MRWF subspace."""

    def _generate(**overrides):
        inputs = {
            "code": fixture_code("epw.epw"),
            "parameters": orm.Dict({"INPUTEPW": {}}),
            "kpoints": _mesh([2, 2, 2]),
            "qpoints": _mesh([2, 2, 2]),
            "kfpoints": _mesh([1, 1, 1]),
            "qfpoints": _mesh([1, 1, 1]),
            "parent_folder_chk": _remote(fixture_localhost, "/remote/cond1_w90"),
            "parent_folder_mrwf": _remote(fixture_localhost, "/remote/mrwf/Cond1"),
            "parent_folder_mrwf_source": _remote(fixture_localhost, "/remote/w90"),
            "mrwf_exclude_bands": orm.List([1, 2, 3, 4]),
            "metadata": {
                "options": {
                    "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
                    "max_wallclock_seconds": 1800,
                }
            },
        }
        inputs.update(overrides)
        return inputs

    return _generate


def test_mrwf_gauge_and_source_overlaps_are_staged(
    fixture_sandbox, generate_calc_job, generate_inputs_mrwf
):
    """The split gauge and the raw-basis `mmn` are staged next to the chk."""
    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", generate_inputs_mrwf())

    staged = {
        (source, target)
        for _, source, target in calc_info.remote_copy_list
        + calc_info.remote_symlink_list
    }
    assert ("/remote/mrwf/Cond1/aiida_split.amn", "aiida_split.amn") in staged
    assert ("/remote/w90/aiida.mmn", "aiida.mrwf_source.mmn") in staged
    assert ("/remote/cond1_w90/aiida.chk", "aiida.chk") in staged


@pytest.mark.parametrize(
    ("remove", "overrides", "match"),
    [
        ("parent_folder_mrwf_source", {}, "provided together"),
        ("parent_folder_chk", {}, "requires the `parent_folder_chk`"),
        ("parent_folder_mrwf", {}, "provided together"),
        ("mrwf_exclude_bands", {}, "requires `mrwf_exclude_bands`"),
        (None, {"mrwf_exclude_bands": [2, 3]}, "leading range"),
    ],
)
def test_mrwf_inputs_are_validated(
    fixture_sandbox,
    generate_calc_job,
    generate_inputs_mrwf,
    remove,
    overrides,
    match,
):
    """Incomplete or inconsistent MRWF inputs fail at validation."""
    inputs = generate_inputs_mrwf(
        **{key: orm.List(value) for key, value in overrides.items()}
    )
    if remove is not None:
        inputs.pop(remove)

    with pytest.raises(ValueError, match=match):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_mrwf_exclude_bands_requires_mrwf_folder(
    fixture_sandbox, generate_calc_job, generate_inputs_mrwf
):
    """`mrwf_exclude_bands` is meaningless without an MRWF subspace."""
    inputs = generate_inputs_mrwf()
    inputs.pop("parent_folder_mrwf")
    inputs.pop("parent_folder_mrwf_source")

    with pytest.raises(ValueError, match="requires `parent_folder_mrwf`"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def _chk_parent(computer, parameters):
    """Return the remote folder of a Wannier90 calculation with ``parameters``."""
    creator = orm.CalcJobNode(
        computer=computer,
        process_type=format_entry_point_string(
            "aiida.calculations", "wannier90.wannier90"
        ),
    )
    creator.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    creator.base.links.add_incoming(
        orm.Dict(parameters).store(),
        link_type=LinkType.INPUT_CALC,
        link_label="parameters",
    )
    creator.store()
    remote = _remote(computer, "/remote/cond1_w90")
    remote.base.links.add_incoming(
        creator, link_type=LinkType.CREATE, link_label="remote_folder"
    )
    return remote.store()


def _base_inputs(fixture_code, fixture_localhost, generate_structure, **overrides):
    inputs = {
        "code": fixture_code("epw.epw"),
        "structure": generate_structure(),
        "parameters": orm.Dict({"INPUTEPW": {}}),
        "kpoints": _mesh([2, 2, 2]),
        "qpoints": _mesh([2, 2, 2]),
        "qfpoints_distance": orm.Float(0.5),
        "kfpoints_factor": orm.Int(1),
        "options": orm.Dict({"resources": {"num_machines": 1}}),
        "parent_folder_chk": _chk_parent(fixture_localhost, {"num_wann": 4}),
        "parent_folder_mrwf": _remote(fixture_localhost, "/remote/mrwf/Cond1"),
        "parent_folder_mrwf_source": _remote(fixture_localhost, "/remote/w90"),
        "mrwf_exclude_bands": orm.List([1, 2, 3, 4]),
        "w90_chk_to_ukk_script": _remote(fixture_localhost, "/opt/chk2ukk.jl"),
    }
    inputs.update(overrides)
    return inputs


def test_base_converts_chk_in_mrwf_gauge(
    generate_workchain, fixture_code, fixture_localhost, generate_structure
):
    """The converter gets the MRWF options and EPW skips the bands below."""
    process = generate_workchain(
        "epw.base",
        _base_inputs(fixture_code, fixture_localhost, generate_structure),
    )

    process.setup()

    prepend_text = process.ctx.inputs.metadata["options"]["prepend_text"]
    assert prepend_text.strip().startswith("/opt/chk2ukk.jl aiida.chk")
    assert prepend_text.endswith(
        " --mrwf-split-amn aiida_split.amn"
        " --mrwf-source-mmn aiida.mrwf_source.mmn --nbndskip 4"
    )
    inputepw = process.ctx.inputs.parameters.get_dict()["INPUTEPW"]
    assert inputepw["bands_skipped"] == "exclude_bands = 1:4"
    assert inputepw["nbndsub"] == 4


def test_base_subspace_from_first_band_skips_nothing(
    generate_workchain, fixture_code, fixture_localhost, generate_structure
):
    """An empty `mrwf_exclude_bands` is the explicit way to skip no band."""
    process = generate_workchain(
        "epw.base",
        _base_inputs(
            fixture_code,
            fixture_localhost,
            generate_structure,
            mrwf_exclude_bands=orm.List([]),
        ),
    )

    process.setup()

    prepend_text = process.ctx.inputs.metadata["options"]["prepend_text"]
    assert prepend_text.endswith(" --nbndskip 0")
    inputepw = process.ctx.inputs.parameters.get_dict()["INPUTEPW"]
    assert "bands_skipped" not in inputepw


def test_base_requires_bands_below_mrwf_subspace(
    generate_workchain, fixture_code, fixture_localhost, generate_structure
):
    """Leaving out `mrwf_exclude_bands` must not fall back to `--nbndskip 0`."""
    inputs = _base_inputs(fixture_code, fixture_localhost, generate_structure)
    inputs.pop("mrwf_exclude_bands")

    with pytest.raises(ValueError, match="requires `mrwf_exclude_bands`"):
        generate_workchain("epw.base", inputs)


def test_base_requires_converter_for_mrwf(
    generate_workchain, fixture_code, fixture_localhost, generate_structure
):
    """Without the chk -> ukk converter the MRWF gauge would be ignored."""
    inputs = _base_inputs(fixture_code, fixture_localhost, generate_structure)
    inputs.pop("w90_chk_to_ukk_script")

    with pytest.raises(ValueError, match="requires `w90_chk_to_ukk_script`"):
        generate_workchain("epw.base", inputs)
