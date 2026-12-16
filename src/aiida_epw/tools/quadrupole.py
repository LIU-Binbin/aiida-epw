"""Consistency checks for ``quadrupole.fmt`` files and their structures."""

import io

from aiida import orm
from aiida.engine import calcfunction
import numpy
import spglib

_POSITION_TOLERANCE = 1.0e-4
# Voigt-like column order of quadrupole.fmt: Qxx Qyy Qzz Qyz Qxz Qxy.
_COLUMNS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def parse_quadrupole_fmt(content: str) -> numpy.ndarray:
    """Return the quadrupole tensor ``Q[atom, alpha, beta, gamma]``."""
    rows = []
    for line in content.splitlines():
        tokens = line.split()
        if len(tokens) != 8 or not tokens[0].isdigit():
            continue
        rows.append((int(tokens[0]), int(tokens[1]), [float(x) for x in tokens[2:]]))
    if not rows:
        raise ValueError("no quadrupole rows found")
    number_atoms = max(atom for atom, _, _ in rows)
    tensor = numpy.zeros((number_atoms, 3, 3, 3))
    for atom, direction, values in rows:
        for (beta, gamma), value in zip(_COLUMNS, values):
            tensor[atom - 1, direction - 1, beta, gamma] = value
            tensor[atom - 1, direction - 1, gamma, beta] = value
    return tensor


def format_quadrupole_fmt(tensor: numpy.ndarray) -> str:
    """Return ``quadrupole.fmt`` content for ``Q[atom, alpha, beta, gamma]``."""
    header = "  atom   dir" + "".join(
        f"{name:>25s}" for name in ("Qxx", "Qyy", "Qzz", "Qyz", "Qxz", "Qxy")
    )
    lines = [header]
    for atom in range(tensor.shape[0]):
        for direction in range(3):
            values = "".join(
                f"{tensor[atom, direction, beta, gamma]:25.15f}"
                for beta, gamma in _COLUMNS
            )
            lines.append(f"{atom + 1:6d}{direction + 1:7d}{values}")
    return "\n".join(lines) + "\n"


def _crystal(structure: orm.StructureData):
    cell = numpy.asarray(structure.cell, dtype=float)
    positions = numpy.array([site.position for site in structure.sites], dtype=float)
    symbols = [structure.get_kind(site.kind_name).symbol for site in structure.sites]
    return cell, positions @ numpy.linalg.inv(cell), symbols


def _atom_mapping(source, target, rotation, translation):
    """Return target index of every source atom, or ``None`` if they differ."""
    mapping = []
    for position, symbol in zip(source[1], source[2]):
        image = rotation @ position + translation
        match = None
        for index, (other, other_symbol) in enumerate(zip(target[1], target[2])):
            difference = image - other
            if (
                other_symbol == symbol
                and numpy.abs(difference - numpy.rint(difference)).max()
                < _POSITION_TOLERANCE
            ):
                match = index
                break
        if match is None or match in mapping:
            return None
        mapping.append(match)
    return mapping


def find_structure_rotation(
    source_structure: orm.StructureData,
    target_structure: orm.StructureData,
    cell_tolerance: float = 1.0e-3,
) -> dict:
    """Return the lattice rotation that maps ``source`` atoms onto ``target``.

    Both structures must share the lattice: the same cell, or another primitive
    basis of it (integer unimodular change of basis) whose vectors agree within
    ``cell_tolerance`` (relative), e.g. the ``(0,a,a)`` and ``(-a,0,a)`` fcc
    conventions. The identity (plus a translation) is tried first, so ``is_identity`` tells whether the two are the same crystal
    in the same orientation. Otherwise the point operations of the lattice are
    scanned, which covers, e.g., the two zincblende settings with the anion at
    (1/4,1/4,1/4) or at (3/4,3/4,-1/4) (related by a 90 degree rotation).

    :returns: dict with the cartesian ``rotation``, the source-to-target
        ``atom_mapping`` and ``is_identity``.
    :raises ValueError: if the cells differ or no lattice operation maps the
        atoms.
    """
    source = _crystal(source_structure)
    target = _crystal(target_structure)
    if not numpy.allclose(source[0], target[0], atol=1.0e-5):
        # Rows are lattice vectors: target = M @ source with M integer and
        # unimodular when both cells span the same lattice.
        change = target[0] @ numpy.linalg.inv(source[0])
        integer = numpy.rint(change)
        if (
            abs(abs(numpy.linalg.det(integer)) - 1.0) > 1.0e-8
            or numpy.abs(integer @ source[0] - target[0]).max()
            > cell_tolerance * numpy.linalg.norm(target[0], axis=1).max()
        ):
            raise ValueError("the two structures have different cells")
        # Same atoms expressed in the target basis (r = x S = x M^-1 T).
        source = (target[0], source[1] @ numpy.linalg.inv(integer), source[2])
    if sorted(source[2]) != sorted(target[2]):
        raise ValueError("the two structures have different species")

    lattice = spglib.get_symmetry((source[0], [[0.0, 0.0, 0.0]], [1]), symprec=1.0e-5)[
        "rotations"
    ]
    identity = numpy.eye(3, dtype=int)
    operations = [identity] + [
        rotation for rotation in lattice if not numpy.array_equal(rotation, identity)
    ]
    for rotation in operations:
        anchor = rotation @ source[1][0]
        for index, symbol in enumerate(target[2]):
            if symbol != source[2][0]:
                continue
            translation = target[1][index] - anchor
            mapping = _atom_mapping(source, target, rotation, translation)
            if mapping is None:
                continue
            # Crystal coordinates are rows x with r = x @ cell, so a crystal
            # rotation W (x' = W x) is R = cell^T W cell^-T in cartesian form.
            cartesian = source[0].T @ rotation @ numpy.linalg.inv(source[0].T)
            return {
                "rotation": cartesian.tolist(),
                "atom_mapping": mapping,
                "is_identity": bool(numpy.array_equal(rotation, identity)),
            }
    raise ValueError("no lattice operation maps the source atoms onto the target")


def rotate_quadrupole_tensor(tensor, rotation, atom_mapping) -> numpy.ndarray:
    """Return ``Q`` transformed by ``rotation`` with atoms reordered."""
    rotation = numpy.asarray(rotation, dtype=float)
    rotated = numpy.einsum("ai,bj,ck,nijk->nabc", rotation, rotation, rotation, tensor)
    result = numpy.zeros_like(rotated)
    for source_index, target_index in enumerate(atom_mapping):
        result[target_index] = rotated[source_index]
    return result


@calcfunction
def rotate_quadrupole_to_structure(
    quadrupole: orm.SinglefileData,
    source_structure: orm.StructureData,
    target_structure: orm.StructureData,
) -> orm.SinglefileData:
    """Express a ``quadrupole.fmt`` computed on ``source`` for ``target``."""
    operation = find_structure_rotation(source_structure, target_structure)
    tensor = parse_quadrupole_fmt(quadrupole.get_content())
    if tensor.shape[0] != len(operation["atom_mapping"]):
        raise ValueError("quadrupole.fmt and the structure have different atoms")
    rotated = rotate_quadrupole_tensor(
        tensor, operation["rotation"], operation["atom_mapping"]
    )
    content = format_quadrupole_fmt(rotated)
    return orm.SinglefileData(io.BytesIO(content.encode()), filename="quadrupole.fmt")


def get_quadrupole_structure(quadrupole: orm.Node):
    """Return the structure a quadrupole file was computed on, if recorded.

    A ``QuadrupoleWorkChain`` returns the structure of its SCF run as the
    ``structure`` output, which is used if present. Otherwise the provenance is
    followed upwards: the structure of the SCF behind a ``scf_parent_folder``
    input takes precedence over a ``structure`` input, because ``ph.x`` ran on
    the former.
    """
    seen = set()
    stack = [
        link.node
        for link in quadrupole.base.links.get_incoming().all()
        if isinstance(link.node, orm.ProcessNode)
    ]
    while stack:
        process = stack.pop(0)
        if process.pk in seen:
            continue
        seen.add(process.pk)
        if (
            process.process_label == "QuadrupoleWorkChain"
            and "structure" in process.outputs
        ):
            return process.outputs.structure
        if "scf_parent_folder" in process.inputs:
            scf = process.inputs.scf_parent_folder.creator
            if scf is not None and "structure" in scf.inputs:
                return scf.inputs.structure
        if "structure" in process.inputs:
            return process.inputs.structure
        for link in process.base.links.get_incoming().all():
            node = link.node
            if isinstance(node, orm.ProcessNode):
                stack.append(node)
            elif isinstance(node, orm.Data) and node.creator is not None:
                stack.append(node.creator)
        if process.caller is not None:
            stack.append(process.caller)
    return None
