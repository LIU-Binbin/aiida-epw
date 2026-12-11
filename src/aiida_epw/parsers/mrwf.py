"""Parser for the Wannier.jl MRWF calculation."""

from pathlib import Path

from aiida import orm
from aiida.engine import ExitCode
from aiida.parsers import Parser


class MrwfParser(Parser):
    """Expose each MRWF subgroup directory as provenance-linked RemoteData."""

    _REQUIRED_FILENAMES = (
        "aiida.amn",
        "aiida.eig",
        "aiida.mmn",
        "aiida.win",
        "aiida_split.amn",
    )

    def parse(self, **kwargs):
        output_filename = self.node.get_option("output_filename")
        if output_filename not in self.retrieved.list_object_names():
            return self.exit_codes.ERROR_MISSING_OUTPUT_FILES

        root = self.node.outputs.remote_folder
        groups = self.node.inputs.groups.get_list()
        output_groups = []
        for group in groups:
            folder = orm.RemoteData(
                computer=root.computer,
                remote_path=str(Path(root.get_remote_path()) / group["directory"]),
            )
            expected = set(self._REQUIRED_FILENAMES)
            try:
                present = set(folder.listdir())
            except OSError:
                present = set()
            if not expected <= present:
                self.logger.error(
                    "MRWF subgroup %s is missing: %s",
                    group["label"],
                    sorted(expected - present),
                )
                return self.exit_codes.ERROR_MISSING_OUTPUT_FILES
            self.out(f"remote_folders.{group['label']}", folder)
            output_groups.append(group)

        self.out("output_parameters", orm.Dict(dict={"groups": output_groups}))
        return ExitCode(0)
