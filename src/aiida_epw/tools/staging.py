"""Staging policies for EPW calculations that restart from a coarse EPW parent."""

# Files of a coarse EPW calculation that an interpolation (bands, transport)
# reads without modifying them. They are linked, not copied, so that the large
# ``out/aiida.epmatwp`` is never duplicated and the parent ``save/`` and ``out/``
# folders are not staged at all.
READ_ONLY_PARENT_EPW_FILES = (
    "aiida.ukk",
    "crystal.fmt",
    "epwdata.fmt",
    "dmedata.fmt",
    "vmedata.fmt",
    "out/aiida.epmatwp",
)

PARENT_EPW_STAGING_SETTINGS = (
    "PARENT_FOLDER_EPW_COPY_LIST",
    "PARENT_FOLDER_EPW_SYMLINK_LIST",
)

_QUADRUPOLE_INPUTS = ("quadrupole_file", "quadrupole_dir")


def has_parent_epw_staging(settings):
    """Return whether ``settings`` already contain explicit staging lists."""
    return any(key.upper() in PARENT_EPW_STAGING_SETTINGS for key in settings)


def has_quadrupole_input(inputs):
    """Return whether ``inputs`` (a mapping or a process node's inputs) set a quadrupole."""
    return any(name in inputs for name in _QUADRUPOLE_INPUTS)


def get_read_only_parent_epw_staging(
    inputepw, parent_has_quadrupole=False, has_own_quadrupole=False
):
    """Return the ``(copy, symlink)`` lists of an interpolation from a coarse parent.

    ``quadrupole.fmt`` is linked from the parent when the coarse calculation used
    one or ``lpolar`` is set, unless the calculation gets its own quadrupole
    input. EPW switches the quadrupole term on whenever the file is present and
    drops it without warning when it is missing, so the interpolation has to see
    the same file the coarse calculation subtracted. A link to a file the parent
    does not have is ignored by EPW. ``selecq.fmt`` is linked only when it is read
    (``selecqread``).

    :param inputepw: the ``INPUTEPW`` namelist of the interpolation.
    :param parent_has_quadrupole: whether the coarse calculation had a quadrupole.
    :param has_own_quadrupole: whether the interpolation gets a quadrupole input.
    :return: the values of ``PARENT_FOLDER_EPW_COPY_LIST`` and
        ``PARENT_FOLDER_EPW_SYMLINK_LIST``.
    """
    symlink_files = list(READ_ONLY_PARENT_EPW_FILES)
    if (inputepw.get("lpolar", False) or parent_has_quadrupole) and (
        not has_own_quadrupole
    ):
        symlink_files.append("quadrupole.fmt")
    if inputepw.get("selecqread", False):
        symlink_files.append("selecq.fmt")
    return [], symlink_files


def add_read_only_parent_epw_staging(
    settings, inputepw, parent_folder_epw, has_own_quadrupole=False
):
    """Return ``settings`` with the read-only staging lists, unless already set.

    :param settings: the ``settings`` dictionary of the interpolation; not modified.
    :param inputepw: the ``INPUTEPW`` namelist of the interpolation.
    :param parent_folder_epw: the coarse EPW folder; its creator tells whether
        the coarse calculation had a quadrupole input.
    :param has_own_quadrupole: whether the interpolation gets a quadrupole input.
    """
    settings = dict(settings)
    if has_parent_epw_staging(settings):
        return settings

    creator = parent_folder_epw.creator
    copy_files, symlink_files = get_read_only_parent_epw_staging(
        inputepw,
        parent_has_quadrupole=creator is not None
        and has_quadrupole_input(creator.inputs),
        has_own_quadrupole=has_own_quadrupole,
    )
    settings["PARENT_FOLDER_EPW_COPY_LIST"] = copy_files
    settings["PARENT_FOLDER_EPW_SYMLINK_LIST"] = symlink_files
    return settings
