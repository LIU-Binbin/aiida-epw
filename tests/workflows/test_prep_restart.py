"""Tests for the restart paths of ``EpwPrepWorkChain`` (reused parent folders)."""

from types import SimpleNamespace

import numpy as np
from aiida import orm


def _process(label, pk, remote_folder_creator=None, called=()):
    """Return a process-node stand-in, optionally with a `remote_folder` output."""
    links = []
    if remote_folder_creator is not None:
        links.append(
            SimpleNamespace(
                link_label="remote_folder",
                node=SimpleNamespace(
                    pk=pk + 1000,
                    creator=SimpleNamespace(process_type=remote_folder_creator),
                ),
            )
        )
    return SimpleNamespace(
        process_label=label,
        pk=pk,
        called=list(called),
        base=SimpleNamespace(links=SimpleNamespace(get_outgoing=lambda: links)),
    )


def test_phonon_remote_folder_is_the_ph_calculation_folder():
    """The q2r/matdyn folders of the interpolation branch are skipped."""
    from aiida_epw.workflows.prep import EpwPrepWorkChain

    q2r = _process("Q2rBaseWorkChain", 3, "aiida.calculations:quantumespresso.q2r")
    matdyn = _process(
        "MatdynBaseWorkChain", 4, "aiida.calculations:quantumespresso.matdyn"
    )
    interpolate = _process("PhInterpolateWorkChain", 2, called=[q2r, matdyn])
    ph_base = _process("PhBaseWorkChain", 6, "aiida.calculations:quantumespresso.ph")
    dynamical_matrix = _process("DynamicalMatrixWorkChain", 5, called=[ph_base])
    # The interpolation branch comes first: the order of `called` is not fixed.
    phonon_bands = _process(
        "PhononBandsWorkChain", 1, called=[interpolate, dynamical_matrix]
    )
    workchain = SimpleNamespace(report=lambda _message: None)

    folder = EpwPrepWorkChain._get_phonon_remote_folder(workchain, phonon_bands)

    assert folder.pk == 1006


class _Inputs(SimpleNamespace):
    """Process inputs stand-in that supports ``in``."""

    def __contains__(self, key):
        return key in self.__dict__


def test_bands_step_finds_wannier90_workchain_from_parent_chk():
    """With reused parents, the W90 work chain is the one that wrote the chk."""
    from aiida_epw.workflows.prep import EpwPrepWorkChain

    optimize = SimpleNamespace(process_label="Wannier90OptimizeWorkChain", caller=None)
    base = SimpleNamespace(process_label="Wannier90BaseWorkChain", caller=optimize)
    calculation = SimpleNamespace(process_label="Wannier90Calculation", caller=base)
    workchain = SimpleNamespace(
        ctx={},
        inputs=_Inputs(parent_folder_chk=SimpleNamespace(creator=calculation)),
    )

    assert EpwPrepWorkChain._get_w90_workchain_for_bands(workchain) is optimize


def test_band_edges_from_prep_reference_bands(monkeypatch, aiida_profile):
    """Without a Wannier90 run, the band edges come from the reference bands."""
    from aiida_epw.tools import band_analysis

    monkeypatch.setattr(band_analysis, "_find_w90_workchain", lambda _node: None)
    monkeypatch.setattr(band_analysis, "_get_epw_coarse_bands", lambda _node: None)

    reference_bands = orm.BandsData()
    reference_bands.set_kpoints([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    reference_bands.set_bands(
        np.array([[-1.0, 1.5, 3.0], [-0.5, 1.0, 2.5]]),
        occupations=np.array([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
    )
    prep = SimpleNamespace(
        pk=1,
        inputs=SimpleNamespace(
            w90_bands=SimpleNamespace(optimize_reference_bands=reference_bands)
        ),
    )

    result = band_analysis.extract_band_edges_from_epw_prep(prep)

    assert result["method"] == "occupation_from_prep_reference_bands"
    assert result["vbm"] == -0.5
    assert result["cbm"] == 1.0
