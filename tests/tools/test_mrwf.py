"""Tests for MRWF band analysis and input preparation."""

from types import SimpleNamespace

import numpy as np
import pytest
from aiida import orm

from aiida_epw.calculations.mrwf import validate_groups
from aiida_epw.tools.mrwf import build_mrwf_plan


class Namespace(dict):
    """Attribute-access dictionary for lightweight workflow tests."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


def test_build_mrwf_plan_labels_frontier_groups_first():
    """Internal VB/CB gaps should produce ValN..Val1 and Cond1..CondN."""
    bands = np.array(
        [
            [-5.0, -5.0, -1.0, -1.0, 2.0, 2.0, 5.0, 5.0],
            [-4.0, -4.0, -0.5, -0.5, 2.5, 2.5, 5.5, 5.5],
        ]
    )

    plan = build_mrwf_plan(bands, fermi_energy=1.0, gap_threshold=0.1)

    assert plan["num_valence"] == 4
    assert plan["gap_boundaries"] == [2, 4, 6]
    assert [group["label"] for group in plan["groups"]] == [
        "val2",
        "val1",
        "cond1",
        "cond2",
    ]
    assert [group["indices"] for group in plan["groups"]] == [
        [1, 2],
        [3, 4],
        [5, 6],
        [7, 8],
    ]


def test_build_mrwf_plan_merges_manifolds_from_the_gap_outward():
    """The detected manifolds next to the gap form Val1/Cond1 on request."""
    bands = np.array(
        [
            [-5.0, -5.0, -1.0, -1.0, 2.0, 2.0, 5.0, 5.0, 9.0],
            [-4.0, -4.0, -0.5, -0.5, 2.5, 2.5, 5.5, 5.5, 9.5],
        ]
    )

    plan = build_mrwf_plan(
        bands,
        fermi_energy=1.0,
        gap_threshold=0.1,
        conduction_groups=2,
        valence_groups=2,
    )

    assert [(group["label"], group["indices"]) for group in plan["groups"]] == [
        ("val1", [1, 2, 3, 4]),
        ("cond1", [5, 6, 7, 8]),
        ("cond2", [9]),
    ]
    assert plan["detected_groups"] == {
        "valence": [[3, 4], [1, 2]],
        "conduction": [[5, 6], [7, 8], [9]],
    }
    assert plan["merged_groups"] == {"valence": 2, "conduction": 2}
    assert plan["gap_boundaries"] == [2, 4, 6, 8]
    with pytest.raises(ValueError, match="3 isolated conduction"):
        build_mrwf_plan(bands, fermi_energy=1.0, gap_threshold=0.1, conduction_groups=4)


def test_build_mrwf_plan_accepts_direct_gap_with_overlapping_energy_ranges():
    """Different-k energy overlap does not prevent manifold separation."""
    bands = np.array([[-1.0, 0.1], [0.5, 1.0]])

    plan = build_mrwf_plan(
        bands,
        fermi_energy=0.0,
        gap_threshold=0.1,
        num_valence=1,
    )

    assert plan["gap_boundaries"] == [1]
    assert plan["gap_sizes"] == [pytest.approx(0.5)]
    assert plan["gap_metric"] == "minimum_direct_gap"


def test_build_mrwf_plan_splits_cond10_from_cond11_13_regression():
    """Node 424454 has a direct 10/11 gap despite energy-range overlap."""
    bands = np.array(
        [
            [-5, -3, -3, -3, -3, -3, 4, 4, 4, 17.5, 17.75, 17.75, 17.75],
            [-4, -2.5, -2.5, -2.5, -2.5, -2.5, 5, 5, 5, 14.1, 17.44, 17.44, 17.44],
        ]
    )

    plan = build_mrwf_plan(
        bands,
        fermi_energy=10.7,
        gap_threshold=0.01,
        num_valence=9,
    )

    assert max(bands[:, 9]) > min(bands[:, 10])
    assert plan["gap_boundaries"] == [1, 6, 9, 10]
    assert [group["indices"] for group in plan["groups"][-2:]] == [
        [10],
        [11, 12, 13],
    ]


def test_build_mrwf_plan_uses_filling_with_fixed_occupation_fermi():
    """Electron filling fixes the frontier while gaps come from Wannier bands."""
    band_values = np.array(
        [
            -5.9042046,
            0.95892868,
            3.7934553,
            4.8104905,
            10.857095,
            16.435751,
            16.803128,
            16.803128,
        ]
    )
    bands = np.tile(band_values, (4, 1))
    bands[:, 3] = [4.8, 7.0, 8.0, 9.5111707]
    bands[:, 4] = [10.857095, 12.0, 14.0, 17.0]

    plan = build_mrwf_plan(
        bands,
        fermi_energy=9.5108322216699,
        gap_threshold=0.01,
        num_valence=4,
    )

    assert plan["num_valence"] == 4
    assert plan["frontier_source"] == "electron_count"
    assert plan["vbm"] == pytest.approx(9.5111707)
    assert plan["cbm"] == pytest.approx(10.857095)
    assert plan["frontier_energy"] == pytest.approx(10.18413285)
    assert plan["frontier_gap"] == pytest.approx(1.3459243)


def test_build_mrwf_plan_requires_gap_at_filling_boundary():
    """An electron-count boundary must still be isolated in Wannier bands."""
    bands = np.array([[-1.0, 0.5], [1.0, 0.0]])

    with pytest.raises(ValueError, match="occupied-band boundary"):
        build_mrwf_plan(
            bands,
            fermi_energy=0.0,
            gap_threshold=0.1,
            num_valence=1,
        )


def test_validate_groups_requires_complete_partition():
    groups = [
        {"label": "val1", "directory": "Val1", "indices": [1, 2]},
        {"label": "cond1", "directory": "Cond1", "indices": [4, 5]},
    ]

    assert "partition" in validate_groups(groups)


def test_frontier_wannier90_uses_reduced_subgroup(aiida_profile):
    """The MLWF run uses all reduced bands and keeps QE exclusions out of its win."""
    from aiida_epw.workflows.prep import EpwPrepWorkChain

    template = Namespace(
        wannier90=Namespace(
            parameters=orm.Dict(
                dict={
                    "num_bands": 40,
                    "num_wann": 18,
                    "exclude_bands": [1, 2, 3, 4],
                    "auto_projections": True,
                    "dis_num_iter": 4000,
                }
            ),
            projections=orm.List(list=["Si:sp3"]),
        ),
        shift_energy_windows=orm.Bool(True),
        auto_energy_windows=orm.Bool(True),
    )
    split_folder = object()
    bands_kpoints = object()
    source_kpoints = object()
    source_folder = SimpleNamespace(
        creator=SimpleNamespace(
            inputs=SimpleNamespace(
                kpoints=source_kpoints,
                parameters=orm.Dict(dict={"mp_grid": [8, 8, 8]}),
            )
        )
    )
    structure = orm.StructureData(cell=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    workchain = SimpleNamespace(
        inputs=SimpleNamespace(
            structure=structure,
            w90_bands=SimpleNamespace(bands_kpoints=bands_kpoints),
        ),
        ctx=Namespace(
            mrwf_plan=orm.Dict(
                dict={
                    "fermi_energy": 6.2,
                    "frontier_energy": 6.8,
                    "groups": [
                        {
                            "label": "val1",
                            "directory": "Val1",
                            "indices": [1, 2, 3, 4],
                        },
                        {
                            "label": "cond1",
                            "directory": "Cond1",
                            "indices": list(range(5, 19)),
                        },
                    ],
                }
            ),
            calculation_mrwf=SimpleNamespace(
                outputs=SimpleNamespace(
                    remote_folders={"val1": object(), "cond1": split_folder}
                )
            ),
        ),
        exposed_inputs=lambda *_args, **_kwargs: template,
        _get_w90_chk_folder_for_mrwf=lambda: source_folder,
    )

    inputs = EpwPrepWorkChain._prepare_frontier_wannier90_inputs(workchain, "cond1")
    parameters = inputs.wannier90.parameters.get_dict()

    assert parameters["num_bands"] == 14
    assert parameters["num_wann"] == 14
    assert parameters["mp_grid"] == [8, 8, 8]
    assert "exclude_bands" not in parameters
    assert "auto_projections" not in parameters
    assert "dis_num_iter" not in parameters
    assert "projections" not in inputs.wannier90
    assert inputs.wannier90.structure is structure
    assert inputs.wannier90.kpoints is source_kpoints
    assert inputs.wannier90.bands_kpoints is bands_kpoints
    assert inputs.wannier90.remote_input_folder is split_folder
    assert inputs.settings["remote_symlink_files"] == ["aiida_split.amn"]
