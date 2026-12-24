import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "src"


def imported_names(path):
    package = ".".join(path.parent.relative_to(SOURCE).parts)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)


@pytest.mark.parametrize(("directory", "forbidden", "adapter"), [
    ("dataset_manager/domain", ("dataset_manager.application", "dataset_manager.infrastructure", "dataset_manager.ui"), None),
    ("dataset_manager/application", ("dataset_manager.infrastructure", "dataset_manager.ui"), None),
    ("dataset_manager", ("pcb_evaluation",), None),
    ("pcb_evaluation", ("dataset_manager",), SOURCE / "pcb_evaluation" / "project_manager.py"),
    ("labelme_ui", ("pcb_evaluation", "dataset_manager"), None),
])
def test_dependency_boundaries(directory, forbidden, adapter):
    violations = []
    for path in (SOURCE / directory).rglob("*.py"):
        if path == adapter:
            continue
        for name in imported_names(path):
            if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                violations.append(f"{path.relative_to(SOURCE)} imports {name}")
    assert not violations, "\n".join(violations)
