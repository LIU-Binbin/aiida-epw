"""Tests for `EpwBaseWorkChain.setup` with `RestartType.EPBREAD`."""

import pytest

from aiida import orm
from aiida.common import LinkType
from aiida.plugins.entry_point import format_entry_point_string

from aiida_epw.common import RestartType


def _create_parent(computer, entry_point, remote_path, parameters):
    """Return the stored `remote_folder` of a calculation with ``parameters``."""
    creator = orm.CalcJobNode(
        computer=computer,
        process_type=format_entry_point_string("aiida.calculations", entry_point),
    )
    creator.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    creator.base.links.add_incoming(
        orm.Dict(parameters).store(),
        link_type=LinkType.INPUT_CALC,
        link_label="parameters",
    )
    creator.store()
    remote = orm.RemoteData(remote_path=remote_path, computer=computer)
    remote.base.links.add_incoming(
        creator, link_type=LinkType.CREATE, link_label="remote_folder"
    )
    return remote.store()


@pytest.mark.parametrize(
    ("restart_type", "expected"),
    [
        (RestartType.EPBREAD, {"nbndsub": 4, "use_ws": False}),
        (RestartType.EPWREAD, {"nbndsub": 8, "use_ws": True}),
    ],
)
def test_setup_takes_wannier_settings_from_chk_with_epbread(
    generate_workchain,
    fixture_code,
    fixture_localhost,
    generate_structure,
    restart_type,
    expected,
):
    """With `EPBREAD` the EPW parent provides `.epb` files, not the Wannier model."""
    kpoints = orm.KpointsData()
    kpoints.set_kpoints_mesh([2, 2, 2])
    parent_folder_chk = _create_parent(
        fixture_localhost,
        "wannier90.wannier90",
        "/remote/w90",
        {"num_wann": 4, "exclude_bands": [1, 2, 3, 4]},
    )
    parent_folder_epw = _create_parent(
        fixture_localhost,
        "epw.epw",
        "/remote/epb",
        {"INPUTEPW": {"epbwrite": True, "nbndsub": 8, "use_ws": True}},
    )
    process = generate_workchain(
        "epw.base",
        {
            "code": fixture_code("epw.epw"),
            "structure": generate_structure(),
            "parameters": orm.Dict({"INPUTEPW": {"use_ws": False}}),
            "kpoints": kpoints,
            "qpoints": kpoints,
            "qfpoints_distance": orm.Float(0.5),
            "kfpoints_factor": orm.Int(1),
            "options": orm.Dict({"resources": {"num_machines": 1}}),
            "restart_type": restart_type,
            "parent_folder_chk": parent_folder_chk,
            "parent_folder_epw": parent_folder_epw,
        },
    )

    process.setup()

    inputepw = process.ctx.inputs.parameters.get_dict()["INPUTEPW"]
    assert inputepw["nbndsub"] == expected["nbndsub"]
    assert inputepw["use_ws"] is expected["use_ws"]
    assert inputepw["bands_skipped"] == "exclude_bands = 1:4"


def test_handle_cannot_bracket_ef_switches_epbread_to_epwread():
    """A failed `EPBREAD` run wrote its Wannier data: retry by reading it."""
    from types import SimpleNamespace

    from aiida_epw.workflows.base import EpwBaseWorkChain

    class RestartTypeNode:
        def get_member(self):
            return RestartType.EPBREAD

    messages = []
    workchain = SimpleNamespace(
        exit_codes=EpwBaseWorkChain.exit_codes,
        ctx=SimpleNamespace(
            inputs=SimpleNamespace(
                parameters=orm.Dict({"INPUTEPW": {}}), restart_type=RestartTypeNode()
            )
        ),
        report_error_handled=lambda _calculation, action: messages.append(action),
    )
    calculation = SimpleNamespace(
        outputs=SimpleNamespace(
            output_parameters=orm.Dict({"fermi_energy_coarse": 14.85363}),
            remote_folder=object(),
        )
    )

    report = EpwBaseWorkChain.handle_cannot_bracket_ef.__wrapped__(
        workchain, calculation
    )

    assert report.exit_code.status == 0
    assert workchain.ctx.inputs.restart_type is RestartType.EPWREAD
    assert workchain.ctx.inputs.parent_folder_epw is calculation.outputs.remote_folder
    assert "EPWREAD" in messages[-1]
