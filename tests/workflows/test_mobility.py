"""Tests for the mobility workflow protocol."""


def test_mobility_protocol_omits_plugin_managed_parameters():
    """Mobility protocols leave EPW run/restart flags to ``RestartType``."""
    from aiida_epw.calculations.epw import EpwCalculation
    from aiida_epw.workflows.mobility import MobilityWorkChain

    inputs = MobilityWorkChain.get_protocol_inputs("fast")
    parameters = inputs["epw_mobility"]["parameters"]["INPUTEPW"]
    managed = {
        key
        for namelist, key in EpwCalculation._blocked_keywords
        if namelist == "INPUTEPW"
    }

    assert managed.isdisjoint(parameters)


def _mobility_inputepw():
    """Return the `INPUTEPW` of the fast mobility protocol."""
    from aiida_epw.workflows.mobility import MobilityWorkChain

    inputs = MobilityWorkChain.get_protocol_inputs("fast")
    return dict(inputs["epw_mobility"]["parameters"]["INPUTEPW"])


def _generate_mobility(
    generate_workchain,
    fixture_code,
    fixture_localhost,
    generate_remote_data,
    generate_structure,
    settings=None,
):
    """Return a set-up `MobilityWorkChain` from the fast protocol parameters."""
    from aiida import orm

    kpoints = orm.KpointsData()
    kpoints.set_kpoints_mesh([2, 2, 2])
    epw_mobility = {
        "code": fixture_code("epw.epw"),
        "kpoints": kpoints,
        "qpoints": kpoints,
        "kfpoints_factor": orm.Int(1),
        "qfpoints_distance": orm.Float(0.5),
        "parameters": orm.Dict({"INPUTEPW": _mobility_inputepw()}),
        "options": orm.Dict(
            {"resources": {"num_machines": 1}, "max_wallclock_seconds": 3600}
        ),
    }
    if settings is not None:
        epw_mobility["settings"] = orm.Dict(settings)
    process = generate_workchain(
        "epw.mobility",
        {
            "structure": generate_structure(),
            "parent_folder_epw": generate_remote_data(
                fixture_localhost, "/remote/prep", "epw.epw"
            ),
            "interpolation_distance": orm.Float(0.5),
            "epw_mobility": epw_mobility,
        },
    )
    process.setup()
    return process


def _submitted_inputs(process, monkeypatch):
    """Run `run_conv` and return the inputs it submits."""
    submitted = {}

    def submit(_process_class, **inputs):
        from aiida import orm

        submitted.update(inputs)
        return orm.WorkChainNode().store()

    monkeypatch.setattr(process, "submit", submit)
    process.run_conv()
    return submitted


def test_run_conv_interpolates_with_elph(
    monkeypatch,
    generate_workchain,
    fixture_code,
    fixture_localhost,
    generate_remote_data,
    generate_structure,
):
    """The interpolation runs in `EPWREAD` mode and links the parent files."""
    from aiida_epw.common import RestartType

    process = _generate_mobility(
        generate_workchain,
        fixture_code,
        fixture_localhost,
        generate_remote_data,
        generate_structure,
    )
    inputs = _submitted_inputs(process, monkeypatch)

    assert inputs["restart_type"].get_member() is RestartType.EPWREAD
    settings = inputs["settings"].get_dict()
    assert settings["PARENT_FOLDER_EPW_COPY_LIST"] == []
    assert "out/aiida.epmatwp" in settings["PARENT_FOLDER_EPW_SYMLINK_LIST"]
    assert "quadrupole.fmt" in settings["PARENT_FOLDER_EPW_SYMLINK_LIST"]


def test_run_conv_keeps_user_staging_lists(
    monkeypatch,
    generate_workchain,
    fixture_code,
    fixture_localhost,
    generate_remote_data,
    generate_structure,
):
    """User staging lists in `epw_mobility.settings` are not replaced."""
    user_settings = {"parent_folder_epw_symlink_list": ["out/aiida.epmatwp"]}
    process = _generate_mobility(
        generate_workchain,
        fixture_code,
        fixture_localhost,
        generate_remote_data,
        generate_structure,
        settings=user_settings,
    )
    inputs = _submitted_inputs(process, monkeypatch)

    assert inputs["settings"].get_dict() == user_settings


def test_epwread_mobility_parameters_compute_elph(
    fixture_sandbox,
    fixture_code,
    fixture_localhost,
    generate_calc_job,
    generate_remote_data,
    generate_kpoints_mesh,
):
    """`EPWREAD` keeps the e-ph coupling on, as the transport calculation needs."""
    from pathlib import Path

    from aiida import orm

    from aiida_epw.common import RestartType
    from aiida_epw.tools.staging import get_read_only_parent_epw_staging

    inputepw = {
        key: value for key, value in _mobility_inputepw().items() if value is not None
    }
    copy_files, symlink_files = get_read_only_parent_epw_staging(inputepw)
    inputs = {
        "code": fixture_code("epw.epw"),
        "parameters": orm.Dict({"INPUTEPW": inputepw}),
        "kpoints": generate_kpoints_mesh([2, 2, 2]),
        "qpoints": generate_kpoints_mesh([2, 2, 2]),
        "kfpoints": generate_kpoints_mesh([4, 4, 4]),
        "qfpoints": generate_kpoints_mesh([4, 4, 4]),
        "restart_type": RestartType.EPWREAD,
        "parent_folder_epw": generate_remote_data(fixture_localhost, "/remote/prep"),
        "settings": orm.Dict(
            {
                "PARENT_FOLDER_EPW_COPY_LIST": copy_files,
                "PARENT_FOLDER_EPW_SYMLINK_LIST": symlink_files,
            }
        ),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
                "max_wallclock_seconds": 1800,
            }
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)
    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()

    for entry in (
        "epwread = .true.",
        "epwwrite = .false.",
        "elph = .true.",
        "ep_coupling = .true.",
        "scattering = .true.",
    ):
        assert entry in input_contents
    assert calc_info.remote_copy_list == []
    assert [target for _, _, target in calc_info.remote_symlink_list] == symlink_files
