"""Every file in routers/ is loaded by the app, so no old copy of a route waits there to be connected again.

Run as a file: python3 tests/test_every_route_file_is_loaded.py. Standard library only; nothing is imported from the app.
"""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def tree(name):
    return ast.parse((ROOT / name).read_text(encoding="utf-8"))


def imported(name):
    """The modules a file imports by name anywhere in it."""
    found = set()
    for node in ast.walk(tree(name)):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def rotate_routes():
    """Every place that answers an address that rotates pages."""
    for name in ["main_live.py", *(f"routers/{path.name}" for path in sorted((ROOT / "routers").glob("*.py")))]:
        for node in ast.walk(tree(name)):
            for decorator in getattr(node, "decorator_list", []):
                address = decorator.args[0] if isinstance(decorator, ast.Call) and decorator.args else None
                if isinstance(address, ast.Constant) and "/rotate" in str(address.value):
                    yield name


class RouteFiles(unittest.TestCase):
    def test_every_route_file_is_loaded(self):
        loaded = imported("main_live.py")
        files = {f"routers.{path.stem}" for path in (ROOT / "routers").glob("*.py") if path.stem != "__init__"}
        self.assertTrue(files)
        self.assertEqual(sorted(files - loaded), [], "never loaded by main_live.py")

    def test_one_rotate_route_is_left(self):
        self.assertEqual(list(rotate_routes()), ["main_live.py"])

    def test_the_unused_sign_in_client_is_gone(self):
        self.assertFalse((ROOT / "oauth_client.py").exists())


if __name__ == "__main__":
    unittest.main()
