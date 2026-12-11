"""Utilities for finding isolated Wannier subspaces for MRWF."""

from __future__ import annotations

import numpy as np

from aiida import orm
from aiida.engine import calcfunction


def build_mrwf_plan(
    bands: np.ndarray,
    fermi_energy: float,
    gap_threshold: float = 0.01,
    num_valence: int | None = None,
    conduction_groups: int = 1,
    valence_groups: int = 1,
) -> dict:
    """Return contiguous isolated valence/conduction subspaces.

    A boundary is isolated when the minimum same-k-point energy difference
    between bands ``n + 1`` and ``n`` is at least ``gap_threshold``.  Energy
    ranges may overlap at different k-points: MRWF requires the two band
    manifolds not to touch or cross at the same k-point.

    The ``conduction_groups`` (``valence_groups``) isolated manifolds next to
    the band gap form Cond1 (Val1): with Cond1 = 5:5 and Cond2 = 6:8 detected,
    ``conduction_groups=2`` gives Cond1 = 5:8. ``detected_groups`` lists the
    manifolds found before this merge, ordered from the band gap outward.
    """
    bands = np.asarray(bands, dtype=float)
    if bands.ndim != 2 or bands.shape[1] < 2:
        raise ValueError("MRWF analysis requires a 2D array with at least two bands")
    if not np.isfinite(bands).all():
        raise ValueError("MRWF bands contain non-finite values")
    if gap_threshold <= 0:
        raise ValueError("gap_threshold must be positive")

    band_min = np.min(bands, axis=0)
    band_max = np.max(bands, axis=0)
    gap_sizes = np.min(bands[:, 1:] - bands[:, :-1], axis=0)
    gap_boundaries = [
        index + 1 for index, gap in enumerate(gap_sizes) if gap >= gap_threshold
    ]

    if num_valence is None:
        frontier_candidates = [
            boundary
            for boundary in gap_boundaries
            if band_max[boundary - 1] <= fermi_energy < band_min[boundary]
        ]
        if len(frontier_candidates) != 1:
            raise ValueError(
                "Could not identify exactly one valence/conduction gap around "
                f"the Fermi energy ({fermi_energy:.6f} eV)"
            )
        num_valence = frontier_candidates[0]
        frontier_source = "fermi_energy"
    else:
        num_valence = int(num_valence)
        if not 0 < num_valence < bands.shape[1]:
            raise ValueError(
                f"num_valence={num_valence} is incompatible with "
                f"num_wann={bands.shape[1]}"
            )
        if num_valence not in gap_boundaries:
            raise ValueError(
                f"The occupied-band boundary after band {num_valence} is not a "
                f"direct Wannier-band gap of at least {gap_threshold:.6f} eV"
            )
        frontier_source = "electron_count"

    vbm = float(band_max[num_valence - 1])
    cbm = float(band_min[num_valence])
    frontier_energy = (vbm + cbm) / 2.0

    boundaries = [0, *gap_boundaries, bands.shape[1]]
    ranges = [(start + 1, stop) for start, stop in zip(boundaries[:-1], boundaries[1:])]
    valence_ranges = [item for item in ranges if item[1] <= num_valence]
    conduction_ranges = [item for item in ranges if item[0] > num_valence]
    detected_groups = {
        "valence": [
            list(range(start, stop + 1)) for start, stop in reversed(valence_ranges)
        ],
        "conduction": [
            list(range(start, stop + 1)) for start, stop in conduction_ranges
        ],
    }
    merged_groups = {
        "valence": int(valence_groups),
        "conduction": int(conduction_groups),
    }
    for kind, number in merged_groups.items():
        available = len(detected_groups[kind])
        if not 1 <= number <= available:
            raise ValueError(
                f"{kind}_groups={number}, but {available} isolated {kind} "
                f"manifold(s) were found with gap_threshold={gap_threshold:.6f} eV"
            )
    number = merged_groups["conduction"]
    conduction_ranges = [
        (conduction_ranges[0][0], conduction_ranges[number - 1][1]),
        *conduction_ranges[number:],
    ]
    number = merged_groups["valence"]
    valence_ranges = [
        *valence_ranges[: len(valence_ranges) - number],
        (valence_ranges[-number][0], valence_ranges[-1][1]),
    ]

    groups = []
    num_valence_groups = len(valence_ranges)
    for position, (start, stop) in enumerate(valence_ranges):
        number = num_valence_groups - position
        groups.append(
            {
                "label": f"val{number}",
                "directory": f"Val{number}",
                "indices": list(range(start, stop + 1)),
                "kind": "valence",
            }
        )
    for position, (start, stop) in enumerate(conduction_ranges, start=1):
        groups.append(
            {
                "label": f"cond{position}",
                "directory": f"Cond{position}",
                "indices": list(range(start, stop + 1)),
                "kind": "conduction",
            }
        )

    return {
        "fermi_energy": float(fermi_energy),
        "gap_threshold": float(gap_threshold),
        "num_wann": int(bands.shape[1]),
        "num_valence": int(num_valence),
        "frontier_source": frontier_source,
        "vbm": vbm,
        "cbm": cbm,
        "frontier_energy": frontier_energy,
        "frontier_gap": cbm - vbm,
        "gap_metric": "minimum_direct_gap",
        "gap_boundaries": gap_boundaries,
        "gap_sizes": [float(gap_sizes[index - 1]) for index in gap_boundaries],
        "groups": groups,
        "detected_groups": detected_groups,
        "merged_groups": merged_groups,
        "frontier_valence": "val1",
        "frontier_conduction": "cond1",
    }


@calcfunction
def analyze_mrwf_subspaces(
    bands: orm.BandsData,
    fermi_energy: orm.Float,
    gap_threshold: orm.Float,
    num_valence: orm.Int,
    conduction_groups: orm.Int | None = None,
    valence_groups: orm.Int | None = None,
) -> orm.Dict:
    """Analyze Wannier bands and return the provenance-tracked MRWF plan."""
    plan = build_mrwf_plan(
        bands.get_bands(),
        fermi_energy.value,
        gap_threshold.value,
        num_valence.value,
        conduction_groups=1 if conduction_groups is None else conduction_groups.value,
        valence_groups=1 if valence_groups is None else valence_groups.value,
    )
    plan.update(
        {
            "bands_source": "wannier90_interpolated_bands",
            "bands_uuid": str(bands.uuid),
            "bands_pk": bands.pk,
            "bands_shape": list(bands.get_bands().shape),
        }
    )
    return orm.Dict(dict=plan)
