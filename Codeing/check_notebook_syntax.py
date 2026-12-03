
import ast
import json
import sys
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager  # type: ignore[reportMissingModuleSource]


NOTEBOOKS = [
    "Codeing/AAM, EBCA, FM, KWConv 100.ipynb",
    "Codeing/AAM, EBCA, FM, KWConv 100 - Results and Status.ipynb",
]


def check_notebook(path, transformer):
    errors = []

    try:
        with path.open(encoding="utf-8") as file:
            notebook = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        print(f"ERROR: {path}: {error}")
        return 1

    if not isinstance(notebook, dict):
        print(f"ERROR: {path}: notebook must be a JSON object")
        return 1

    if "cells" not in notebook or not isinstance(notebook["cells"], list):
        print(f"ERROR: {path}: missing or invalid 'cells' field")
        return 1

    for index, cell in enumerate(notebook["cells"]):
        if not isinstance(cell, dict):
            errors.append(f"{path}: cell {index}: invalid cell structure")
            continue

        if cell.get("cell_type") != "code":
            continue

        if "source" not in cell:
            errors.append(f"{path}: cell {index}: missing source field")
            continue

        source = cell["source"]

        if isinstance(source, list):
            if not all(isinstance(line, str) for line in source):
                errors.append(
                    f"{path}: cell {index}: source must contain strings"
                )
                continue
            source = "".join(source)
        elif not isinstance(source, str):
            errors.append(
                f"{path}: cell {index}: source must be a string or list"
            )
            continue

        if not source.strip():
            continue

        try:
            transformed = transformer.transform_cell(source)

            compile(
                transformed,
                f"{path} (cell {index})",
                "exec",
                flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
                dont_inherit=True,
            )
        except SyntaxError as error:
            errors.append(
                f"{path}: cell {index}, "
                f"line {error.lineno}: {error.msg}"
            )

    for error in errors:
        print(f"ERROR: {error}")

    if errors:
        return 1

    print(f"PASS: {path}")
    return 0


def main():
    transformer = TransformerManager()

    notebooks = [Path(arg) for arg in sys.argv[1:]] or [
        Path(notebook) for notebook in NOTEBOOKS
    ]

    failed = False

    for notebook in notebooks:
        if check_notebook(notebook, transformer):
            failed = True

    if failed:
        sys.exit(1)

    print("All notebook syntax checks passed.")


if __name__ == "__main__":
    main()
