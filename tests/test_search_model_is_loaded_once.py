"""The app keeps one search model per process, however many requests ask for it first and from whichever file.

Run as a file: python3 tests/test_search_model_is_loaded_once.py. A stand-in takes the place of the real model.
"""
import ast
import importlib
import logging
import os
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
NAMES = {"embed_texts", "_embedding_model", "_get_embedding_model"}


class Vector(list):
    def tolist(self):
        return list(self)


def names_of(node):
    """The names a statement of a file gives a value to."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {alias.asname or alias.name for alias in node.names}
    if isinstance(node, ast.Assign):
        return {target.id for target in node.targets if isinstance(target, ast.Name)}
    return {getattr(node, "name", None)}


def main_live_embed_texts():
    """embed_texts as main_live.py has it, without starting the whole app."""
    tree = ast.parse((ROOT / "main_live.py").read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if names_of(node) & NAMES]
    space = {"os": os, "logger": logging.getLogger("test"), "EMBEDDING_MODEL_NAME": "stand-in"}
    exec(compile(tree, "main_live.py", "exec"), space)
    return space["embed_texts"]


class OneSearchModel(unittest.TestCase):
    def setUp(self):
        self.loaded = []
        self.failing = 0
        test = self

        class TextEmbedding:
            def __init__(self, **_):
                time.sleep(0.05)  # long enough for the other threads to arrive
                if test.failing:
                    test.failing -= 1
                    raise OSError("no model file")
                test.loaded.append(self)

            def embed(self, texts):
                return [Vector([float(len(text))]) for text in texts]

        fake = types.ModuleType("fastembed")
        fake.TextEmbedding = TextEmbedding
        settings = types.ModuleType("config")  # the real one refuses to start without the app's secrets
        settings.EMBEDDING_MODEL_NAME = "stand-in"
        self.enterContext(mock.patch.dict(sys.modules, {"fastembed": fake, "config": settings}))
        sys.modules.pop("services.embeddings", None)
        self.embeddings = importlib.import_module("services.embeddings")

    def test_both_files_use_one_model(self):
        from_main = main_live_embed_texts()
        self.assertEqual(from_main(["ab"]), [[2.0]])
        self.assertEqual(self.embeddings.embed_texts(["abc"]), [[3.0]])
        self.assertEqual(len(self.loaded), 1)

    def test_first_requests_at_the_same_time_load_it_once(self):
        found = []
        threads = [threading.Thread(target=lambda: found.append(self.embeddings.embed_texts(["ab"])))
                   for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(found, [[[2.0]]] * 8)
        self.assertEqual(len(self.loaded), 1)

    def test_a_failed_load_is_tried_again(self):
        self.failing = 1
        with self.assertRaises(OSError):
            self.embeddings.embed_texts(["ab"])
        self.assertEqual(self.embeddings.embed_texts(["ab"]), [[2.0]])


if __name__ == "__main__":
    unittest.main()
