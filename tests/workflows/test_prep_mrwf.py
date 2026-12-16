"""Tests for the optional MRWF stage of ``EpwPrepWorkChain``."""

from types import SimpleNamespace

import numpy as np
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


class TestMrwfFrontierWannier90Inputs:
    """Tests for the isolated Val1/Cond1 Wannier90 runs after MRWF."""

    def test_frontier_run_writes_bvec(self):
        """EPW links aiida.bvec from the Cond1 folder, so wannier90.x must write it."""
        from aiida_epw.workflows.prep import EpwPrepWorkChain

        template = {
            "wannier90": Namespace(
                parameters=orm.Dict(
                    dict={"num_wann": 8, "auto_projections": True, "dis_froz_max": 2.0}
                ),
                projections="PROJECTIONS",
            ),
            "shift_energy_windows": orm.Bool(True),
        }
        source = SimpleNamespace(
            creator=SimpleNamespace(
                inputs=SimpleNamespace(
                    kpoints="KPOINTS", parameters={"mp_grid": [6] * 3}
                )
            )
        )
        workchain = SimpleNamespace(
            exposed_inputs=lambda *args, **kwargs: template,
            inputs=SimpleNamespace(
                structure="STRUCTURE",
                w90_bands=SimpleNamespace(bands_kpoints="BANDS_KPOINTS"),
            ),
            ctx=Namespace(
                mrwf_plan={
                    "groups": [{"label": "cond1", "indices": [5]}],
                    "frontier_energy": 10.85,
                },
                calculation_mrwf=SimpleNamespace(
                    outputs=SimpleNamespace(remote_folders={"cond1": "COND1"})
                ),
            ),
            _get_w90_chk_folder_for_mrwf=lambda: source,
        )

        inputs = EpwPrepWorkChain._prepare_frontier_wannier90_inputs(workchain, "cond1")
        parameters = inputs.wannier90.parameters.get_dict()

        assert parameters["write_bvec"] is True
        assert parameters["num_wann"] == parameters["num_bands"] == 1
        assert "dis_froz_max" not in parameters
        assert inputs.wannier90.remote_input_folder == "COND1"


class TestMrwfAnalysis:
    """Tests for the frontier subspace built from the detected MRWF manifolds."""

    @staticmethod
    def _workchain(frontier_groups):
        bands = orm.BandsData()
        bands.set_kpoints(np.zeros((2, 3)))
        # Detected with a 0.1 eV gap: Val 1:2 | 3:4, Cond 5:6 | 7:8 | 9.
        bands.set_bands(
            np.array(
                [
                    [-5.0, -5.0, -1.0, -1.0, 2.0, 2.0, 5.0, 5.0, 9.0],
                    [-4.0, -4.0, -0.5, -0.5, 2.5, 2.5, 5.5, 5.5, 9.5],
                ]
            )
        )
        bands.store()
        nscf = SimpleNamespace(
            creator=SimpleNamespace(
                outputs=SimpleNamespace(
                    output_parameters=orm.Dict(dict={"fermi_energy": 1.0})
                )
            )
        )
        reports = []
        workchain = SimpleNamespace(
            ctx=Namespace(),
            inputs=SimpleNamespace(
                parent_folder_nscf=nscf,
                mrwf_gap_threshold=orm.Float(0.1),
                mrwf_target=orm.Str("cond"),
                mrwf_frontier_groups=orm.Int(frontier_groups),
            ),
            exit_codes=SimpleNamespace(ERROR_MRWF_ANALYSIS="ERROR_MRWF_ANALYSIS"),
            _get_w90_bands_for_mrwf=lambda: bands,
            _get_mrwf_num_valence=lambda: 4,
            out=lambda name, value: None,
            report=reports.append,
        )
        return workchain, reports

    def test_frontier_groups_merge_conduction_manifolds(self, aiida_profile):
        """Two conduction manifolds next to the gap form Cond1 for EPW."""
        from aiida_epw.workflows.prep import EpwPrepWorkChain

        workchain, _ = self._workchain(frontier_groups=2)

        assert EpwPrepWorkChain.analyze_mrwf(workchain) is None
        plan = workchain.ctx.mrwf_plan.get_dict()
        assert [(group["label"], group["indices"]) for group in plan["groups"]] == [
            ("val2", [1, 2]),
            ("val1", [3, 4]),
            ("cond1", [5, 6, 7, 8]),
            ("cond2", [9]),
        ]
        assert plan["merged_groups"] == {"valence": 1, "conduction": 2}

    def test_too_many_frontier_groups_end_with_exit_code(self, aiida_profile):
        """Asking for more manifolds than detected stops before any calcfunction."""
        from aiida_epw.workflows.prep import EpwPrepWorkChain

        workchain, reports = self._workchain(frontier_groups=4)

        assert EpwPrepWorkChain.analyze_mrwf(workchain) == "ERROR_MRWF_ANALYSIS"
        assert "mrwf_plan" not in workchain.ctx
        assert "3 isolated conduction" in reports[0]


def test_epw_inputs_select_frontier_subspace(aiida_profile):
    """The coarse EPW run uses the Cond1 Wannier90 folder and the split gauge."""
    from aiida_epw.workflows.prep import EpwPrepWorkChain

    source_folder = object()
    cond1_folder = object()
    cond1_split = object()
    reports = []
    workchain = SimpleNamespace(
        inputs=SimpleNamespace(mrwf_target=orm.Str("cond")),
        ctx=Namespace(
            mrwf_plan=orm.Dict(
                {
                    "groups": [
                        {"label": "val1", "indices": [1, 2, 3, 4]},
                        {"label": "cond1", "indices": [5, 6, 7, 8]},
                    ]
                }
            ),
            workchain_mrwf_cond1=SimpleNamespace(
                outputs=SimpleNamespace(remote_folder=cond1_folder)
            ),
            calculation_mrwf=SimpleNamespace(
                outputs=SimpleNamespace(remote_folders={"cond1": cond1_split})
            ),
        ),
        _get_w90_chk_folder_for_mrwf=lambda: source_folder,
        report=reports.append,
    )
    inputs = Namespace(parent_folder_chk=object())

    EpwPrepWorkChain._set_mrwf_epw_inputs(workchain, inputs)

    assert inputs.parent_folder_chk is cond1_folder
    assert inputs.parent_folder_mrwf is cond1_split
    assert inputs.parent_folder_mrwf_source is source_folder
    assert inputs.mrwf_exclude_bands.get_list() == [1, 2, 3, 4]


def _prep_inputs(fixture_code, generate_structure, **kwargs):
    """Return a dict of minimal top-level `EpwPrepWorkChain` inputs to validate."""
    inputs = {
        "structure": generate_structure(),
        "mrwf_code": fixture_code("epw.mrwf"),
        "mrwf_project_path": orm.Str("/opt/wannier"),
        "mrwf_wannier90": {},
        "epw_base": {"w90_chk_to_ukk_script": orm.RemoteData()},
    }
    inputs.update(kwargs)
    return inputs


@pytest.mark.parametrize(
    ("remove", "match"),
    [
        ("mrwf_project_path", "mrwf_project_path"),
        ("mrwf_wannier90", "mrwf_wannier90"),
        ("epw_base", "w90_chk_to_ukk_script"),
    ],
)
def test_validate_mrwf_inputs(fixture_code, generate_structure, remove, match):
    """MRWF needs the Julia project, the frontier template and the converter."""
    from aiida_epw.workflows.prep import validate_mrwf_inputs

    inputs = _prep_inputs(fixture_code, generate_structure)
    assert validate_mrwf_inputs(inputs) is None

    inputs.pop(remove)
    assert match in validate_mrwf_inputs(inputs)


def _w90_parameters(**parameters):
    """Return the nested inputs of a Wannier90 calculation with ``parameters``."""
    return {"wannier90": {"wannier90": {"parameters": orm.Dict(parameters)}}}


def test_validate_mrwf_inputs_rejects_excluded_bands(fixture_code, generate_structure):
    """The split gauge needs every QE band, so `exclude_bands` cannot be used."""
    from aiida_epw.workflows.prep import validate_mrwf_inputs

    inputs = _prep_inputs(
        fixture_code, generate_structure, w90_bands=_w90_parameters(num_wann=13)
    )
    assert validate_mrwf_inputs(inputs) is None

    inputs["w90_bands"] = _w90_parameters(num_wann=8, exclude_bands=[1, 2, 3, 4, 5])
    message = validate_mrwf_inputs(inputs)
    assert "without `exclude_bands`" in message
    assert "5 bands" in message


def test_validate_mrwf_inputs_checks_reused_wannier90_run(
    fixture_code, generate_structure
):
    """With the Wannier90 step skipped, the creator of the chk folder counts."""
    from aiida_epw.workflows.prep import validate_mrwf_inputs

    def chk_folder(**parameters):
        creator = SimpleNamespace(
            inputs=SimpleNamespace(parameters=orm.Dict(parameters))
        )
        return SimpleNamespace(creator=creator)

    inputs = _prep_inputs(
        fixture_code,
        generate_structure,
        # Not run when both parent folders are given, hence not checked.
        w90_bands=_w90_parameters(exclude_bands=[1]),
        parent_folder_nscf=orm.RemoteData(),
        parent_folder_chk=chk_folder(num_wann=8),
    )
    assert validate_mrwf_inputs(inputs) is None

    inputs["parent_folder_chk"] = chk_folder(num_wann=8, exclude_bands=[1, 2])
    assert "without `exclude_bands`" in validate_mrwf_inputs(inputs)

    # A folder without provenance cannot be checked here.
    inputs["parent_folder_chk"] = SimpleNamespace(creator=None)
    assert validate_mrwf_inputs(inputs) is None


def test_validate_mrwf_inputs_without_mrwf_code():
    """Without `mrwf_code` the MRWF inputs are not checked."""
    from aiida_epw.workflows.prep import validate_mrwf_inputs

    assert validate_mrwf_inputs({}) is None


def test_set_mrwf_builder_inputs_uses_wannier90_template(fixture_code):
    """The frontier runs start from the Wannier90 inputs of the full Wannier run."""
    from aiida_epw.workflows.prep import EpwPrepWorkChain

    builder = EpwPrepWorkChain.get_builder()
    parameters = orm.Dict({"num_wann": 8})
    kpoints = orm.KpointsData()
    kpoints.set_kpoints_mesh([2, 2, 2])
    builder.w90_bands.wannier90.wannier90.code = fixture_code("wannier90.wannier90")
    builder.w90_bands.wannier90.wannier90.parameters = parameters
    builder.w90_bands.wannier90.wannier90.kpoints = kpoints
    structure = orm.StructureData(cell=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    EpwPrepWorkChain._set_mrwf_builder_inputs(
        builder,
        fixture_code("epw.mrwf"),
        structure,
        {
            "mrwf_project_path": "/opt/wannier",
            "mrwf_target": "val",
            "mrwf_frontier_groups": 2,
            "mrwf_options": {"max_wallclock_seconds": 600},
        },
    )

    assert builder.mrwf_project_path.value == "/opt/wannier"
    assert builder.mrwf_target.value == "val"
    assert builder.mrwf_frontier_groups.value == 2
    assert builder.mrwf_options.get_dict() == {"max_wallclock_seconds": 600}
    assert builder.mrwf_wannier90.wannier90.parameters is parameters
    assert builder.mrwf_wannier90.wannier90.structure is structure


def test_set_mrwf_builder_inputs_requires_project_path(fixture_code):
    """The Julia project of Wannier.jl has no default."""
    from aiida_epw.workflows.prep import EpwPrepWorkChain

    with pytest.raises(ValueError, match="mrwf_project_path"):
        EpwPrepWorkChain._set_mrwf_builder_inputs(
            EpwPrepWorkChain.get_builder(), fixture_code("epw.mrwf"), None, {}
        )
