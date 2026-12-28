"""The image carries every one of the app's own files that the app reads when it runs.

Run as a file: python3 tests/test_the_image_carries_every_file.py. Standard library only. The Dockerfile copies files by
name, so a new file that is imported but not copied works everywhere except in the image, where the app cannot start.
"""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = "main_live.py"


def copied_paths(dockerfile: str) -> set[str]:
    """The files and folders of this repository that the Dockerfile copies."""
    paths = set()
    for line in dockerfile.replace("\\\n", " ").splitlines():
        words = [word for word in line.split() if not word.startswith("--")]
        if words[:1] == ["COPY"] and "--from=" not in line:
            paths.update(word.removeprefix("./").rstrip("/") for word in words[1:-1])
    return paths


def own_files_imported_by(file: Path) -> set[Path]:
    """The files of this repository that a file imports, at the top or inside a function."""
    modules = set()
    for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            package = file.relative_to(ROOT).parts[:-node.level] if node.level else ()
            start = ".".join((*package, *filter(None, [node.module])))
            modules.update([start, *(f"{start}.{name.name}" for name in node.names)])
    places = [ROOT / module.replace(".", "/") for module in modules if module]
    found = {path for place in places for path in (place.with_suffix(".py"), place / "__init__.py")}
    return {path for path in found if path.is_file()}


def files_the_app_needs() -> set[str]:
    """Every file of this repository reached from the start file."""
    needed, waiting = set(), [ROOT / START]
    while waiting:
        file = waiting.pop()
        if file not in needed:
            needed.add(file)
            waiting.extend(own_files_imported_by(file))
    return {file.relative_to(ROOT).as_posix() for file in needed}


class TheImage(unittest.TestCase):
    def setUp(self):
        self.dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    def test_the_search_follows_the_imports(self):
        needed = files_the_app_needs()
        for file in (START, "config.py", "models.py"):
            self.assertIn(file, needed)
        self.assertTrue(any(re.match(r"(services|routers|core)/", file) for file in needed), needed)

    def test_every_file_the_app_needs_is_copied(self):
        copied = copied_paths(self.dockerfile)
        left_out = sorted(file for file in files_the_app_needs()
                          if not copied & {".", file, file.split("/")[0]})
        self.assertEqual(left_out, [], "The app cannot start in the image without these. Add them to a COPY line.")


if __name__ == "__main__":
    unittest.main()
