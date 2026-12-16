"""Tests for the quadrupole.fmt structure-consistency helpers."""

import numpy
import pytest

from aiida import orm

from aiida_epw.tools.quadrupole import (
    find_structure_rotation,
    format_quadrupole_fmt,
    get_quadrupole_structure,
    parse_quadrupole_fmt,
    rotate_quadrupole_tensor,
    rotate_quadrupole_to_structure,
)

_HALF = 2.2477366103753
_CELL = [[0.0, _HALF, _HALF], [_HALF, 0.0, _HALF], [_HALF, _HALF, 0.0]]


def _zincblende(anion_crystal):
    """Return a GaN zincblende cell with the anion at ``anion_crystal``."""
    structure = orm.StructureData(cell=_CELL)
    structure.append_atom(position=(0.0, 0.0, 0.0), symbols="Ga")
    structure.append_atom(
        position=tuple(numpy.asarray(anion_crystal) @ numpy.asarray(_CELL)),
        symbols="N",
    )
    return structure


def _td_quadrupole():
    """Return Q[atom, a, b, c] = q_atom |epsilon_abc| of a Td site."""
    tensor = numpy.zeros((2, 3, 3, 3))
    for atom, value in enumerate((4.84, 0.19)):
        for a, b, c in ((0, 1, 2), (1, 0, 2), (2, 0, 1)):
            tensor[atom, a, b, c] = tensor[atom, a, c, b] = value
    return tensor


def test_quadrupole_fmt_round_trip():
    """Formatting and parsing keep every symmetric component."""
    tensor = _td_quadrupole()
    content = format_quadrupole_fmt(tensor)

    assert content.splitlines()[0].split() == [
        "atom",
        "dir",
        "Qxx",
        "Qyy",
        "Qzz",
        "Qyz",
        "Qxz",
        "Qxy",
    ]
    numpy.testing.assert_allclose(parse_quadrupole_fmt(content), tensor)


def test_find_structure_rotation_identity():
    """The same crystal in the same orientation needs no rotation."""
    operation = find_structure_rotation(
        _zincblende([0.25, 0.25, 0.25]), _zincblende([0.25, 0.25, 0.25])
    )

    assert operation["is_identity"] is True
    assert operation["atom_mapping"] == [0, 1]


def _other_fcc_basis(scale=1.0):
    """Return the zincblende cell of ``_zincblende`` in the (-a,0,a) basis."""
    half = _HALF * scale
    structure = orm.StructureData(
        cell=[[-half, 0.0, half], [0.0, half, half], [-half, half, 0.0]]
    )
    structure.append_atom(position=(0.0, 0.0, 0.0), symbols="Ga")
    structure.append_atom(position=(half / 2,) * 3, symbols="N")
    return structure


def test_find_structure_rotation_other_primitive_basis():
    """Another primitive basis of the same lattice is the same crystal."""
    operation = find_structure_rotation(
        _other_fcc_basis(1.0003), _zincblende([0.25, 0.25, 0.25])
    )

    assert operation["is_identity"] is True
    assert operation["atom_mapping"] == [0, 1]


def test_find_structure_rotation_rejects_other_lattice_parameter():
    """A lattice differing by more than ``cell_tolerance`` is rejected."""
    with pytest.raises(ValueError, match="different cells"):
        find_structure_rotation(_other_fcc_basis(1.01), _zincblende([0.25, 0.25, 0.25]))


def test_zincblende_settings_flip_the_quadrupole_sign():
    """The anion at (3/4,3/4,-1/4) is the other zincblende orientation."""
    source = _zincblende([0.75, 0.75, -0.25])
    target = _zincblende([0.25, 0.25, 0.25])

    operation = find_structure_rotation(source, target)
    rotated = rotate_quadrupole_tensor(
        _td_quadrupole(), operation["rotation"], operation["atom_mapping"]
    )

    assert operation["is_identity"] is False
    numpy.testing.assert_allclose(rotated, -_td_quadrupole(), atol=1e-12)


def test_find_structure_rotation_rejects_other_species():
    """Different chemistry is never mapped."""
    other = orm.StructureData(cell=_CELL)
    other.append_atom(position=(0.0, 0.0, 0.0), symbols="Al")
    other.append_atom(
        position=tuple(numpy.asarray([0.25] * 3) @ numpy.asarray(_CELL)),
        symbols="N",
    )

    with pytest.raises(ValueError, match="different species"):
        find_structure_rotation(_zincblende([0.25, 0.25, 0.25]), other)


def test_rotate_quadrupole_to_structure(aiida_profile):
    """The calcfunction writes the rotated file with provenance."""
    import io

    quadrupole = orm.SinglefileData(
        io.BytesIO(format_quadrupole_fmt(_td_quadrupole()).encode()),
        filename="quadrupole.fmt",
    )
    result = rotate_quadrupole_to_structure(
        quadrupole,
        _zincblende([0.75, 0.75, -0.25]),
        _zincblende([0.25, 0.25, 0.25]),
    )

    assert result.filename == "quadrupole.fmt"
    numpy.testing.assert_allclose(
        parse_quadrupole_fmt(result.get_content()), -_td_quadrupole(), atol=1e-12
    )


def test_get_quadrupole_structure_prefers_scf_parent(aiida_profile):
    """ph.x of a restarted QuadrupoleWorkChain runs on the SCF structure."""
    import io

    from aiida.common.links import LinkType

    nominal = _zincblende([0.75, 0.75, -0.25]).store()
    actual = _zincblende([0.25, 0.25, 0.25]).store()

    scf = orm.CalcJobNode()
    scf.base.links.add_incoming(actual, LinkType.INPUT_CALC, "structure")
    scf.store()
    folder = orm.Int(0)
    folder.base.links.add_incoming(scf, LinkType.CREATE, "remote_folder")
    folder.store()

    workchain = orm.WorkflowNode()
    workchain.base.links.add_incoming(nominal, LinkType.INPUT_WORK, "structure")
    workchain.base.links.add_incoming(folder, LinkType.INPUT_WORK, "scf_parent_folder")
    workchain.store()
    quadrupole = orm.SinglefileData(
        io.BytesIO(format_quadrupole_fmt(_td_quadrupole()).encode()),
        filename="quadrupole.fmt",
    ).store()
    quadrupole.base.links.add_incoming(workchain, LinkType.RETURN, "quadrupole_fmt")

    assert get_quadrupole_structure(quadrupole).uuid == actual.uuid


def test_get_quadrupole_structure_prefers_workchain_output(aiida_profile):
    """A QuadrupoleWorkChain says itself which structure its result belongs to."""
    import io

    from aiida.common.links import LinkType

    nominal = _zincblende([0.75, 0.75, -0.25]).store()
    actual = _zincblende([0.25, 0.25, 0.25]).store()

    workchain = orm.WorkChainNode()
    workchain.set_process_label("QuadrupoleWorkChain")
    workchain.base.links.add_incoming(nominal, LinkType.INPUT_WORK, "structure")
    workchain.store()
    actual.base.links.add_incoming(workchain, LinkType.RETURN, "structure")
    quadrupole = orm.SinglefileData(
        io.BytesIO(format_quadrupole_fmt(_td_quadrupole()).encode()),
        filename="quadrupole.fmt",
    ).store()
    quadrupole.base.links.add_incoming(workchain, LinkType.RETURN, "quadrupole_fmt")

    assert get_quadrupole_structure(quadrupole).uuid == actual.uuid
