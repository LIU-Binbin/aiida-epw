"""Tests for `RestartType.EPBREAD`: a coarse EPW run that reuses `.epb` files."""

from pathlib import Path

import pytest

from aiida import orm
from aiida.common import LinkType
from aiida.plugins.entry_point import format_entry_point_string

from aiida_epw.calculations.epw import EpwCalculation
from aiida_epw.common import RestartType


def _mesh(mesh):
    kpoints = orm.KpointsData()
    kpoints.set_kpoints_mesh(mesh)
    return kpoints


def _create_parent(computer, entry_point, remote_path, inputs):
    """Return the stored `remote_folder` of a calculation node with ``inputs``."""
    creator = orm.CalcJobNode(
        computer=computer,
        process_type=format_entry_point_string("aiida.calculations", entry_point),
    )
    creator.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    for label, node in inputs.items():
        creator.base.links.add_incoming(
            node.store(), link_type=LinkType.INPUT_CALC, link_label=label
        )
    creator.store()
    remote = orm.RemoteData(remote_path=remote_path, computer=computer)
    remote.base.links.add_incoming(
        creator, link_type=LinkType.CREATE, link_label="remote_folder"
    )
    return remote.store()


@pytest.fixture
def generate_epb_source(fixture_localhost):
    """Return the remote folder of a coarse `EpwCalculation` that wrote `.epb` files."""

    def _generate(inputepw=None, kmesh=(2, 2, 2), qmesh=(2, 2, 2), **inputs):
        source_inputs = {
            "parameters": orm.Dict({"INPUTEPW": inputepw or {"epbwrite": True}}),
            "kpoints": _mesh(kmesh),
            "qpoints": _mesh(qmesh),
            **inputs,
        }
        return _create_parent(
            fixture_localhost, "epw.epw", "/remote/epb", source_inputs
        )

    return _generate


@pytest.fixture
def generate_inputs_epbread(fixture_code, fixture_localhost, generate_epb_source):
    """Return inputs for an `EPBREAD` calculation with NSCF and chk parents."""

    def _generate(parent_folder_epw=None, **overrides):
        inputs = {
            "code": fixture_code("epw.epw"),
            "parameters": orm.Dict({"INPUTEPW": {}}),
            "kpoints": _mesh([2, 2, 2]),
            "qpoints": _mesh([2, 2, 2]),
            "kfpoints": _mesh([1, 1, 1]),
            "qfpoints": _mesh([1, 1, 1]),
            "restart_type": RestartType.EPBREAD,
            "parent_folder_epw": parent_folder_epw or generate_epb_source(),
            "parent_folder_nscf": orm.RemoteData(
                remote_path="/remote/nscf", computer=fixture_localhost
            ),
            "parent_folder_chk": orm.RemoteData(
                remote_path="/remote/w90", computer=fixture_localhost
            ),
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


def test_epbread_parameters(
    fixture_sandbox, generate_calc_job, generate_inputs_epbread
):
    """`EPBREAD` reads the `.epb` files and writes new Wannier-space data."""
    generate_calc_job(fixture_sandbox, "epw.epw", generate_inputs_epbread())

    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    for entry in (
        "epbread = .true.",
        "epbwrite = .false.",
        "epwread = .false.",
        "epwwrite = .true.",
        "elph = .true.",
        "ep_coupling = .true.",
    ):
        assert entry in input_contents


def test_epbread_links_one_epb_file_per_pool(
    fixture_sandbox, generate_calc_job, generate_inputs_epbread, generate_epb_source
):
    """Only `out/aiida.epb<n>` of the parent are staged, one per k pool."""
    parent = generate_epb_source(parallelization=orm.Dict({"npool": 3}))
    inputs = generate_inputs_epbread(
        parent_folder_epw=parent, parallelization=orm.Dict({"npool": 3})
    )

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    from_parent = [
        (source, target)
        for _, source, target in calc_info.remote_copy_list
        + calc_info.remote_symlink_list
        if source.startswith("/remote/epb")
    ]
    assert from_parent == [
        (f"/remote/epb/out/aiida.epb{pool}", f"out/aiida.epb{pool}")
        for pool in (1, 2, 3)
    ]
    # The NSCF `out/` is still copied, and no local `out/` would nest it.
    assert ("/remote/nscf/out", "./out/") in [
        (source, target) for _, source, target in calc_info.remote_copy_list
    ]
    assert not Path(fixture_sandbox.abspath, "out").exists()


@pytest.mark.parametrize(
    ("cmdline", "expected"),
    [([], 1), (["-nk", "4"], 4), (["-npool 2"], 2), (["-npools", "6"], 6)],
)
def test_get_number_of_pools_from_cmdline(cmdline, expected):
    """The k pools are read from the `CMDLINE` aliases as well."""
    inputs = {"settings": orm.Dict({"cmdline": cmdline})}

    assert EpwCalculation.get_number_of_pools(inputs) == expected


@pytest.mark.parametrize(
    ("source_kwargs", "input_kwargs", "match"),
    [
        ({"inputepw": {"epbwrite": False}}, {}, "did not write"),
        ({"kmesh": (4, 4, 4)}, {}, "`kpoints` mesh"),
        ({"qmesh": (1, 1, 1)}, {}, "`qpoints` mesh"),
        (
            {"parallelization": {"npool": 4}},
            {"parallelization": {"npool": 2}},
            "k pools",
        ),
    ],
)
def test_epbread_rejects_incompatible_source(
    fixture_sandbox,
    generate_calc_job,
    generate_inputs_epbread,
    generate_epb_source,
    source_kwargs,
    input_kwargs,
    match,
):
    """The `.epb` source must fit the coarse grids and the k pools."""

    def to_nodes(kwargs):
        return {
            key: orm.Dict(value) if key == "parallelization" else value
            for key, value in kwargs.items()
        }

    inputs = generate_inputs_epbread(
        parent_folder_epw=generate_epb_source(**to_nodes(source_kwargs)),
        **to_nodes(input_kwargs),
    )

    with pytest.raises(ValueError, match=match):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epbread_rejects_other_nscf_parent(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epbread,
    generate_epb_source,
):
    """The Bloch states of the `.epb` files are those of the source's NSCF run."""
    source_nscf = orm.RemoteData(remote_path="/remote/nscf", computer=fixture_localhost)
    inputs = generate_inputs_epbread(
        parent_folder_epw=generate_epb_source(parent_folder_nscf=source_nscf)
    )

    with pytest.raises(ValueError, match="`parent_folder_nscf` differs"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epbread_accepts_source_written_by_restart_type_none(
    fixture_sandbox, generate_calc_job, generate_inputs_epbread, generate_epb_source
):
    """A coarse run with `RestartType.NONE` wrote `.epb` files (`epbwrite`)."""
    from aiida.orm import EnumData

    parent = generate_epb_source(inputepw={}, restart_type=EnumData(RestartType.NONE))
    inputs = generate_inputs_epbread(parent_folder_epw=parent)

    generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epbread_requires_parent_folder_epw(
    fixture_sandbox, generate_calc_job, generate_inputs_epbread
):
    """`EPBREAD` needs the folder that holds the `.epb` files."""
    inputs = generate_inputs_epbread()
    inputs.pop("parent_folder_epw")

    with pytest.raises(ValueError, match="`parent_folder_epw` must be specified"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)
