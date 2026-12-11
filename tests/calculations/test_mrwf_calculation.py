"""Tests for the Wannier.jl MRWF CalcJob."""

from pathlib import Path

from aiida import orm
from aiida.common.folders import SandboxFolder
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager

from aiida_epw.calculations.mrwf import MrwfCalculation
from aiida_epw.parsers.mrwf import MrwfParser


def test_mrwf_generates_expected_driver(aiida_localhost):
    """The generated driver passes contiguous groups to Wannier.jl."""
    code = orm.InstalledCode(
        computer=aiida_localhost,
        filepath_executable="/bin/true",
        default_calc_job_plugin="epw.mrwf",
    ).store()
    parent = orm.RemoteData(
        computer=aiida_localhost,
        remote_path="/remote/wannier",
    )
    process = instantiate_process(
        get_manager().get_runner(),
        MrwfCalculation,
        code=code,
        parent_folder=parent,
        groups=orm.List(
            list=[
                {"label": "val1", "directory": "Val1", "indices": [1, 2]},
                {"label": "cond1", "directory": "Cond1", "indices": [3, 4]},
            ]
        ),
        project_path=orm.Str("/opt/wannier"),
    )

    with SandboxFolder() as folder:
        calc_info = process.prepare_for_submission(folder)
        script = (Path(folder.abspath) / "mrwf.jl").read_text()

    assert "indices = [collect(1:2), collect(3:4)]" in script
    assert 'outdirs = ["Val1", "Cond1"]' in script
    assert "mrwf(prefix, indices, outdirs)" in script
    assert [item[2] for item in calc_info.remote_symlink_list] == [
        "aiida.amn",
        "aiida.bvec",
        "aiida.chk",
        "aiida.eig",
        "aiida.mmn",
        "aiida.win",
    ]


def test_parser_requires_actual_mrwf_filenames():
    """The split gauge uses an underscore, not a dotted suffix."""
    assert "aiida_split.amn" in MrwfParser._REQUIRED_FILENAMES
    assert "aiida.split.amn" not in MrwfParser._REQUIRED_FILENAMES
    assert "aiida.bvec" not in MrwfParser._REQUIRED_FILENAMES
