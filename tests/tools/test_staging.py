"""Tests for the staging policies of interpolations from a coarse EPW parent."""

from aiida import orm

from aiida_epw.tools.staging import (
    add_read_only_parent_epw_staging,
    get_read_only_parent_epw_staging,
)


def test_read_only_staging_links_files_only():
    """The coarse Wannier files are linked, and no directory is staged."""
    copy_files, symlink_files = get_read_only_parent_epw_staging({"lpolar": False})

    assert copy_files == []
    assert {"aiida.ukk", "crystal.fmt", "epwdata.fmt", "out/aiida.epmatwp"} <= set(
        symlink_files
    )
    assert not {"out", "save", "restart.fmt", "quadrupole.fmt", "selecq.fmt"} & set(
        symlink_files
    )


def test_read_only_staging_quadrupole():
    """`quadrupole.fmt` follows the coarse calculation unless given as an input."""
    assert "quadrupole.fmt" in get_read_only_parent_epw_staging({"lpolar": True})[1]
    assert (
        "quadrupole.fmt"
        in get_read_only_parent_epw_staging({}, parent_has_quadrupole=True)[1]
    )
    assert (
        "quadrupole.fmt"
        not in get_read_only_parent_epw_staging(
            {"lpolar": True}, parent_has_quadrupole=True, has_own_quadrupole=True
        )[1]
    )


def test_read_only_staging_selecq_only_when_read():
    """`selecq.fmt` is linked only with `selecqread`."""
    assert "selecq.fmt" in get_read_only_parent_epw_staging({"selecqread": True})[1]


def test_add_staging_detects_quadrupole_of_coarse_calculation(fixture_localhost):
    """A quadrupole input of the coarse calculation links `quadrupole.fmt`."""
    from aiida.common import LinkType
    from aiida.plugins.entry_point import format_entry_point_string

    creator = orm.CalcJobNode(
        computer=fixture_localhost,
        process_type=format_entry_point_string("aiida.calculations", "epw.epw"),
    )
    creator.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    quadrupole = orm.SinglefileData.from_string("Q", filename="quadrupole.fmt").store()
    creator.base.links.add_incoming(
        quadrupole, link_type=LinkType.INPUT_CALC, link_label="quadrupole_file"
    )
    creator.store()
    parent = orm.RemoteData(remote_path="/remote/prep", computer=fixture_localhost)
    parent.base.links.add_incoming(
        creator, link_type=LinkType.CREATE, link_label="remote_folder"
    )
    parent.store()

    settings = add_read_only_parent_epw_staging({}, {"lpolar": False}, parent)

    assert "quadrupole.fmt" in settings["PARENT_FOLDER_EPW_SYMLINK_LIST"]


def test_add_staging_keeps_user_lists(fixture_localhost, generate_remote_data):
    """Explicit lists in the settings, in any case, are not replaced."""
    parent = generate_remote_data(fixture_localhost, "/remote/prep")
    settings = {"parent_folder_epw_copy_list": ["restart.fmt"], "CMDLINE": ["-nk", "1"]}

    result = add_read_only_parent_epw_staging(settings, {}, parent)

    assert result == settings
    assert result is not settings
