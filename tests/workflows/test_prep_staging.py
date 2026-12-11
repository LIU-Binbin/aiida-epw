"""Tests for the parent staging of the ``EpwPrepWorkChain`` bands step."""

from types import SimpleNamespace

import pytest
from aiida import orm


class Namespace(dict):
    """Small attribute-access dict for lightweight workflow tests."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


@pytest.mark.parametrize(
    ("lpolar", "has_quadrupole"),
    [(False, False), (True, True)],
)
def test_bands_step_links_only_read_only_files(aiida_profile, lpolar, has_quadrupole):
    """The bands step links the coarse files and copies no folder of the parent."""
    from aiida_epw.workflows.prep import EpwPrepWorkChain

    captured = {}
    exposed = Namespace(
        parameters=orm.Dict({"INPUTEPW": {"band_plot": True, "lpolar": lpolar}}),
        settings=orm.Dict({"CMDLINE": ["-npool", "2"]}),
        metadata=Namespace(),
    )
    parent_folder = SimpleNamespace(creator=None)
    workchain = SimpleNamespace(
        ctx=Namespace(
            kpoints_nscf="KPOINTS",
            qpoints="QPOINTS",
            workchain_epw=SimpleNamespace(
                outputs=SimpleNamespace(remote_folder=parent_folder)
            ),
        ),
        exit_codes=SimpleNamespace(ERROR_SUB_PROCESS_FAILED_EPW_BANDS="ERROR"),
        report=lambda _message: None,
    )
    workchain.exposed_inputs = lambda *_args, **_kwargs: exposed
    workchain._get_w90_workchain_for_bands = lambda: SimpleNamespace(
        inputs=Namespace(bands_kpoints=object())
    )

    def submit(_process_class, **inputs):
        captured.update(inputs)
        return SimpleNamespace(pk=123)

    workchain.submit = submit

    EpwPrepWorkChain.run_epw_bands(workchain)

    settings = captured["settings"].get_dict()
    symlink_files = settings["PARENT_FOLDER_EPW_SYMLINK_LIST"]
    assert settings["CMDLINE"] == ["-npool", "2"]
    assert settings["PARENT_FOLDER_EPW_COPY_LIST"] == []
    assert "out/aiida.epmatwp" in symlink_files
    assert not {"out", "save", "selecq.fmt"} & set(symlink_files)
    assert ("quadrupole.fmt" in symlink_files) is has_quadrupole
    assert captured["parent_folder_epw"] is parent_folder
