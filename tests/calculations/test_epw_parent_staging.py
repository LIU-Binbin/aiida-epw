"""Tests for the explicit ``parent_folder_epw`` staging lists of `EpwCalculation`."""

from pathlib import Path

import pytest

from aiida import orm
from aiida.common import exceptions

from aiida_epw.common import RestartType


@pytest.fixture
def generate_inputs_epw_restart(fixture_code, fixture_localhost, generate_remote_data):
    """Return inputs for an `EpwCalculation` that restarts from an EPW parent."""

    def _generate_inputs(settings=None, parameters=None, **overrides):
        kpoints = orm.KpointsData()
        kpoints.set_kpoints_mesh([1, 1, 1])
        inputs = {
            "code": fixture_code("epw.epw"),
            "parameters": orm.Dict(parameters or {"INPUTEPW": {}}),
            "kpoints": kpoints,
            "qpoints": kpoints,
            "kfpoints": kpoints,
            "qfpoints": kpoints,
            "restart_type": RestartType.EPWREAD,
            "parent_folder_epw": generate_remote_data(
                fixture_localhost, "/remote/parent"
            ),
            "metadata": {
                "options": {
                    "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
                    "max_wallclock_seconds": 1800,
                }
            },
        }
        if settings is not None:
            inputs["settings"] = orm.Dict(settings)
        inputs.update(overrides)
        return inputs

    return _generate_inputs


def _targets(entries):
    """Return the destination paths of a `CalcInfo` copy or symlink list."""
    return [destination for _, _, destination in entries]


def test_explicit_staging_is_exact(
    fixture_sandbox, generate_calc_job, generate_inputs_epw_restart
):
    """Only the requested parent files are copied or linked."""
    inputs = generate_inputs_epw_restart(
        settings={
            "PARENT_FOLDER_EPW_COPY_LIST": ["restart.fmt"],
            "PARENT_FOLDER_EPW_SYMLINK_LIST": ["aiida.ukk", "out/aiida.epmatwp"],
        }
    )
    parent = inputs["parent_folder_epw"]
    source = Path(parent.get_remote_path())

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert calc_info.remote_copy_list == [
        (parent.computer.uuid, (source / "restart.fmt").as_posix(), "restart.fmt")
    ]
    assert calc_info.remote_symlink_list == [
        (parent.computer.uuid, (source / "aiida.ukk").as_posix(), "aiida.ukk"),
        (
            parent.computer.uuid,
            (source / "out/aiida.epmatwp").as_posix(),
            "out/aiida.epmatwp",
        ),
    ]


def test_explicit_staging_links_no_directory(
    fixture_sandbox, generate_calc_job, generate_inputs_epw_restart
):
    """A read-only interpolation links files and stages neither `out/` nor `save/`."""
    symlink_files = [
        "aiida.ukk",
        "crystal.fmt",
        "epwdata.fmt",
        "dmedata.fmt",
        "vmedata.fmt",
        "quadrupole.fmt",
        "out/aiida.epmatwp",
    ]
    inputs = generate_inputs_epw_restart(
        settings={
            "PARENT_FOLDER_EPW_COPY_LIST": [],
            "PARENT_FOLDER_EPW_SYMLINK_LIST": symlink_files,
        }
    )

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert calc_info.remote_copy_list == []
    assert _targets(calc_info.remote_symlink_list) == symlink_files
    assert not Path(fixture_sandbox.abspath, "out").exists()


def test_explicit_staging_does_not_add_restart_file(
    fixture_sandbox, generate_calc_job, generate_inputs_epw_restart
):
    """An explicit list is not extended with `restart.fmt` when `restart` is set."""
    inputs = generate_inputs_epw_restart(
        settings={"PARENT_FOLDER_EPW_SYMLINK_LIST": ["out/aiida.epmatwp"]},
        parameters={"INPUTEPW": {"restart": True}},
    )

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert calc_info.remote_copy_list == []
    assert _targets(calc_info.remote_symlink_list) == ["out/aiida.epmatwp"]


def test_settings_keys_are_case_insensitive(
    fixture_sandbox, generate_calc_job, generate_inputs_epw_restart
):
    """Lower-case settings keys are accepted like the other `settings` keys."""
    inputs = generate_inputs_epw_restart(
        settings={"parent_folder_epw_symlink_list": ["aiida.ukk"]}
    )

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert _targets(calc_info.remote_symlink_list) == ["aiida.ukk"]


def test_default_staging_is_unchanged(
    fixture_sandbox, generate_calc_job, generate_inputs_epw_restart
):
    """Without the staging lists the default restart bundle is staged."""
    inputs = generate_inputs_epw_restart()

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert {"aiida.ukk", "crystal.fmt", "save", "selecq.fmt"} <= set(
        _targets(calc_info.remote_copy_list)
    )
    assert "out/aiida.epmatwp" in _targets(calc_info.remote_symlink_list)


@pytest.mark.parametrize(
    ("copy_files", "symlink_files", "match"),
    [
        (["/absolute"], [], "unsafe path"),
        (["../parent"], [], "unsafe path"),
        (["."], [], "unsafe path"),
        ([""], [], "unsafe path"),
        (["aiida.ukk", "aiida.ukk"], [], "duplicate paths"),
        (["aiida.ukk"], ["aiida.ukk"], "overlap"),
        ("aiida.ukk", [], "list of relative file paths"),
    ],
)
def test_invalid_staging_lists_are_rejected(
    generate_calc_job,
    fixture_sandbox,
    generate_inputs_epw_restart,
    copy_files,
    symlink_files,
    match,
):
    """Unsafe or ambiguous staging lists fail at input validation."""
    inputs = generate_inputs_epw_restart(
        settings={
            "PARENT_FOLDER_EPW_COPY_LIST": copy_files,
            "PARENT_FOLDER_EPW_SYMLINK_LIST": symlink_files,
        }
    )

    with pytest.raises(ValueError, match=match):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_staging_lists_require_parent_folder_epw(
    fixture_sandbox, generate_calc_job, generate_inputs_epw_restart
):
    """The staging lists are rejected when there is no EPW parent to stage from."""
    inputs = generate_inputs_epw_restart(
        settings={"PARENT_FOLDER_EPW_SYMLINK_LIST": ["aiida.ukk"]}
    )
    inputs.pop("parent_folder_epw")
    inputs.pop("restart_type")

    with pytest.raises(ValueError, match="require `parent_folder_epw`"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_pop_parent_folder_epw_staging_returns_none_without_lists():
    """Settings without the staging lists select the default staging."""
    from aiida_epw.calculations.epw import pop_parent_folder_epw_staging

    settings = {"CMDLINE": ["-nk", "2"]}

    assert pop_parent_folder_epw_staging(settings) is None
    assert settings == {"CMDLINE": ["-nk", "2"]}


def test_pop_parent_folder_epw_staging_raises_input_validation_error():
    """The helper raises the AiiDA input validation exception."""
    from aiida_epw.calculations.epw import pop_parent_folder_epw_staging

    with pytest.raises(exceptions.InputValidationError, match="unsafe path"):
        pop_parent_folder_epw_staging({"PARENT_FOLDER_EPW_COPY_LIST": ["../x"]})
