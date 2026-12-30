import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
sys.path.insert(0, str(MODEL_DIR))

from components.runtime import (  # noqa: E402
    ModelRuntime,
    compare_architecture_signatures,
    read_checkpoint_document,
    format_architecture_comparison,
)


class CheckpointSaveTests(unittest.TestCase):
    def test_failed_save_preserves_previous_checkpoint_and_allows_retry(self):
        def partial_write(document, stream, *args, **kwargs):
            stream.write(b"partial checkpoint")
            raise OSError("write failed")

        # Only the persistence boundary matters here. Use distinct metadata
        # to distinguish the old and new documents without a compiled model.
        runtime = ModelRuntime.__new__(ModelRuntime)
        runtime.model_result = SimpleNamespace(learning_connections=[])
        runtime._architecture_signature = lambda: {"vocab_dim": 4}

        for operation, failure in (
            ("pickle.dump", partial_write),
            ("os.replace", OSError("replace failed")),
        ):
            with (
                self.subTest(operation=operation),
                tempfile.TemporaryDirectory() as directory,
                redirect_stdout(io.StringIO()),
            ):
                path = Path(directory) / "checkpoint.pkl"
                with patch("components.runtime.resolve_checkpoint_path", return_value=str(path)):
                    runtime.set_compile_fingerprint({"version": 1})
                    runtime.save_checkpoint()
                    original = path.read_bytes()

                    runtime.set_compile_fingerprint({"version": 2})
                    with patch(operation, side_effect=failure), self.assertRaises(OSError):
                        runtime.save_checkpoint()
                    self.assertEqual(path.read_bytes(), original)
                    self.assertEqual(list(path.parent.iterdir()), [path])

                    runtime.save_checkpoint()
                    _, document = read_checkpoint_document()
                    self.assertEqual(document["metadata"]["compile_fingerprint"], {"version": 2})


class CheckpointComparisonTests(unittest.TestCase):
    def test_categorizes_profile_and_structural_mismatches(self):
        saved = {
            "vocab_dim": 256,
            "compile_profile_name": "full",
            "learned_init_mode": "random-function",
        }
        current = {
            "vocab_dim": 128,
            "compile_profile_name": "fast-solver",
            "learned_init_mode": "zero-nosolver",
        }

        comparison = compare_architecture_signatures(saved, current)
        categories = {
            mismatch["field"]: mismatch["category"]
            for mismatch in comparison["mismatches"]
        }
        rendered = format_architecture_comparison(comparison)

        self.assertFalse(comparison["matches"])
        self.assertEqual(categories["vocab_dim"], "structural")
        self.assertEqual(categories["compile_profile_name"], "compile-profile")
        self.assertEqual(categories["learned_init_mode"], "learned-init")
        self.assertIn("saved:   'full'", rendered)

    def test_migrates_legacy_fixed_builder_to_identical_root_context(self):
        saved = {"vocab_dim": 256, "num_learning_connections": 2}
        topology = {
            "architecture_name": "root-context-v1",
            "component_build_order": [
                "tokens",
                "targets",
                "memory",
                "predictor",
                "refiner",
            ],
            "checkpoint_order": ["refiner", "predictor"],
        }
        current = {**saved, "architecture_topology": topology}

        comparison = compare_architecture_signatures(saved, current)
        rendered = format_architecture_comparison(comparison)

        self.assertTrue(comparison["matches"])
        self.assertTrue(comparison["legacy_topology_assumed"])
        self.assertIn("legacy root-context topology migration", rendered)

    def test_rejects_changed_component_build_order(self):
        saved = {
            "architecture_topology": {
                "architecture_name": "root-context-v1",
                "component_build_order": [
                    "tokens",
                    "targets",
                    "memory",
                    "predictor",
                ],
            }
        }
        current = {
            "architecture_topology": {
                "architecture_name": "root-context-v1",
                "component_build_order": [
                    "tokens",
                    "targets",
                    "predictor",
                    "memory",
                ],
            }
        }

        comparison = compare_architecture_signatures(saved, current)

        self.assertFalse(comparison["matches"])
        self.assertEqual(comparison["mismatches"][0]["field"], "architecture_topology")
        self.assertEqual(comparison["mismatches"][0]["category"], "structural")

    def test_categorizes_tokenizer_and_vocabulary_changes(self):
        saved = {
            "tokenizer": {"name": "word-v1", "fingerprint": "old"},
            "vocabulary_fingerprint": "vocab-old",
        }
        current = {
            "tokenizer": {"name": "bpe-v1", "fingerprint": "new"},
            "vocabulary_fingerprint": "vocab-new",
        }

        comparison = compare_architecture_signatures(saved, current)
        categories = {
            mismatch["field"]: mismatch["category"]
            for mismatch in comparison["mismatches"]
        }

        self.assertEqual(categories["tokenizer"], "tokenization")
        self.assertEqual(categories["vocabulary_fingerprint"], "tokenization")

    def test_rejects_composable_topology_without_component_build_order(self):
        saved = {
            "architecture_topology": {
                "architecture_name": "root-context-v1",
            }
        }
        current = {
            "architecture_topology": {
                "architecture_name": "root-context-v1",
                "component_build_order": ["tokens", "targets", "memory", "predictor"],
            }
        }

        comparison = compare_architecture_signatures(saved, current)

        self.assertFalse(comparison["matches"])
        self.assertFalse(comparison["legacy_topology_assumed"])


if __name__ == "__main__":
    unittest.main()
