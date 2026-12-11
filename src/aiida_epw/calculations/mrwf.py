"""CalcJob wrapper for the Wannier.jl MRWF implementation."""

from __future__ import annotations

import io
import re
from pathlib import Path

from aiida import orm
from aiida.common import datastructures
from aiida.engine import CalcJob


def validate_groups(groups):
    """Validate the serialized MRWF group definition."""
    groups = groups.get_list() if isinstance(groups, orm.List) else groups
    if not groups:
        return "At least one MRWF group is required"

    labels = set()
    directories = set()
    all_indices = []
    for group in groups:
        if not isinstance(group, dict):
            return "Each MRWF group must be a dictionary"
        label = group.get("label", "")
        directory = group.get("directory", "")
        indices = group.get("indices", [])
        if not re.fullmatch(r"[a-z][a-z0-9_]*", label):
            return f"Invalid MRWF group label: {label!r}"
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", directory):
            return f"Invalid MRWF output directory: {directory!r}"
        if label in labels or directory in directories:
            return "MRWF group labels and directories must be unique"
        if not indices or any(
            not isinstance(index, int) or index <= 0 for index in indices
        ):
            return f"MRWF group {label!r} has invalid indices"
        if indices != list(range(indices[0], indices[-1] + 1)):
            return f"MRWF group {label!r} must contain contiguous indices"
        labels.add(label)
        directories.add(directory)
        all_indices.extend(indices)

    if sorted(all_indices) != list(range(1, max(all_indices) + 1)):
        return "MRWF groups must partition all Wannier indices exactly once"
    return None


class MrwfCalculation(CalcJob):
    """Run ``Wannier.Tools.mrwf`` with a generated Julia driver."""

    _DEFAULT_INPUT_FILE = "mrwf.jl"
    _DEFAULT_OUTPUT_FILE = "mrwf.out"
    _SEEDNAME = "aiida"
    _PARENT_SUFFIXES = ("amn", "bvec", "chk", "eig", "mmn", "win")

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("parent_folder", valid_type=orm.RemoteData)
        spec.input("groups", valid_type=orm.List, validator=validate_groups)
        spec.input(
            "project_path",
            valid_type=orm.Str,
            help="Remote Julia project containing Wannier.jl.",
        )
        spec.input(
            "metadata.options.input_filename",
            valid_type=str,
            default=cls._DEFAULT_INPUT_FILE,
        )
        spec.input(
            "metadata.options.output_filename",
            valid_type=str,
            default=cls._DEFAULT_OUTPUT_FILE,
        )
        spec.input("metadata.options.withmpi", valid_type=bool, default=False)
        spec.inputs["metadata"]["options"]["resources"].default = {
            "num_machines": 1,
            "num_mpiprocs_per_machine": 1,
        }
        spec.inputs["metadata"]["options"]["parser_name"].default = "epw.mrwf"

        spec.output("output_parameters", valid_type=orm.Dict)
        spec.output_namespace(
            "remote_folders",
            dynamic=True,
            valid_type=orm.RemoteData,
        )
        spec.exit_code(
            300,
            "ERROR_MISSING_OUTPUT_FILES",
            message="MRWF did not produce all required subgroup files.",
        )

    def prepare_for_submission(self, folder):
        groups = self.inputs.groups.get_list()
        indices = ", ".join(
            f"collect({group['indices'][0]}:{group['indices'][-1]})" for group in groups
        )
        directories = ", ".join(f'"{group["directory"]}"' for group in groups)
        script = (
            "using Wannier\n"
            "using Wannier.Tools: mrwf\n\n"
            f'prefix = "{self._SEEDNAME}"\n'
            f"indices = [{indices}]\n"
            f"outdirs = [{directories}]\n"
            "mrwf(prefix, indices, outdirs)\n"
        )
        folder.create_file_from_filelike(
            io.StringIO(script),
            self.metadata.options.input_filename,
            mode="w",
        )

        parent = self.inputs.parent_folder
        parent_path = Path(parent.get_remote_path())
        calcinfo = datastructures.CalcInfo()
        calcinfo.remote_symlink_list = [
            (
                parent.computer.uuid,
                str(parent_path / f"{self._SEEDNAME}.{suffix}"),
                f"{self._SEEDNAME}.{suffix}",
            )
            for suffix in self._PARENT_SUFFIXES
        ]
        calcinfo.retrieve_list = [self.metadata.options.output_filename]

        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = self.inputs.code.uuid
        codeinfo.withmpi = False
        codeinfo.cmdline_params = [
            f"--project={self.inputs.project_path.value}",
            self.metadata.options.input_filename,
        ]
        codeinfo.stdout_name = self.metadata.options.output_filename
        calcinfo.codes_info = [codeinfo]
        return calcinfo
