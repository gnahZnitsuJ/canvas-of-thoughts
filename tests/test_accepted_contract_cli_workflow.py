"""Independent public CLI and workflow-resolution contract tests."""

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
if str(MODEL_DIR.parent) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR.parent))
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from app.args import parse_args, resolve_workflow  # noqa: E402
from launcher.cli import run_model_cli  # noqa: E402
from utils import benchmark_compile  # noqa: E402


BENCHMARKS = (
    "compile-current",
    "compile-components",
    "compile-full",
    "compile-repeat-current",
)


class CliWorkflowContractTests(unittest.TestCase):
    def parse(self, *arguments):
        with patch.object(sys, "argv", ["model/main.py", *arguments]):
            return parse_args()

    def assert_parse_exits_two(self, *arguments):
        with self.assertRaises(SystemExit) as raised:
            with contextlib.redirect_stderr(io.StringIO()):
                self.parse(*arguments)
        self.assertEqual(raised.exception.code, 2)

    def test_benchmarks_reject_conflicting_workflows(self):
        for mode in BENCHMARKS:
            for flag in ("--build-only", "--inspect-checkpoint", "--inspect-decoder-cache"):
                with self.subTest(mode=mode, flag=flag):
                    self.assert_parse_exits_two("--benchmark", mode, flag)

    def test_benchmark_dry_run_reports_plan_without_device_cache_or_build(self):
        for mode in BENCHMARKS:
            with self.subTest(mode=mode), contextlib.ExitStack() as stack:
                for name in (
                    "select_opencl_device", "create_decoder_cache", "compile_case", "component_case"
                ):
                    stack.enter_context(
                        patch.object(benchmark_compile, name, side_effect=AssertionError(name))
                    )
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    status = run_model_cli([
                        "--benchmark", mode, "--dry-run", "--decoder-cache-mode", "refresh"
                    ])
                self.assertEqual(status, 0)
                self.assertIn(mode, output.getvalue())

    def test_benchmark_telemetry_opt_out_still_compiles(self):
        selection = {
            "device": SimpleNamespace(name="device"),
            "platform": SimpleNamespace(name="platform"),
            "platform_index": 0, "device_index": 0, "context": object(),
        }
        for flags, enabled in (([], True), (["--no-telemetry"], False)):
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(benchmark_compile, "select_opencl_device", return_value=selection),
                patch.object(benchmark_compile, "compile_case") as compile_case,
                patch.object(benchmark_compile, "render_compile_benchmark_summary"),
                patch.object(benchmark_compile, "print_compile_benchmark_summary"),
                patch.object(benchmark_compile, "save_telemetry") as write_json,
                patch.object(benchmark_compile, "save_text_artifact") as write_summary,
            ):
                self.assertEqual(run_model_cli(["--benchmark", "compile-current", *flags]), 0)
                compile_case.assert_called_once()
                self.assertEqual((write_json.called, write_summary.called), (enabled, enabled))

    def test_no_stage_flags_resolves_to_train_only(self):
        self.assertEqual(
            resolve_workflow(self.parse()),
            {
                "train": True,
                "eval": False,
                "demo": False,
                "interactive": False,
                "shell": False,
            },
        )

    def test_full_selects_four_stages(self):
        self.assertEqual(
            resolve_workflow(self.parse("--full")),
            {
                "train": True,
                "eval": True,
                "demo": True,
                "interactive": True,
                "shell": False,
            },
        )

    def test_no_flags_suppress_their_full_workflow_stages(self):
        self.assertEqual(
            resolve_workflow(
                self.parse(
                    "--full",
                    "--no-eval",
                    "--no-demo",
                    "--no-interactive",
                )
            ),
            {
                "train": True,
                "eval": False,
                "demo": False,
                "interactive": False,
                "shell": False,
            },
        )

    def test_each_explicit_individual_stage_does_not_imply_other_stages(self):
        stage_flags = {
            "train": "--train",
            "eval": "--eval",
            "demo": "--demo",
            "interactive": "--interactive",
            "shell": "--shell",
        }
        for selected_stage, flag in stage_flags.items():
            with self.subTest(stage=selected_stage):
                expected = {stage: False for stage in stage_flags}
                expected[selected_stage] = True
                self.assertEqual(resolve_workflow(self.parse(flag)), expected)

    def test_incompatible_shell_and_interactive_combinations_exit_two(self):
        invalid_combinations = (
            ("--shell", "--interactive"),
            ("--full", "--shell"),
        )
        for arguments in invalid_combinations:
            with self.subTest(arguments=arguments):
                self.assert_parse_exits_two(*arguments)

    def test_invalid_checkpoint_comparison_combinations_exit_two(self):
        invalid_combinations = (
            ("--compare-current-architecture",),
            ("--compare-current-architecture", "--inspect-checkpoint"),
        )
        for arguments in invalid_combinations:
            with self.subTest(arguments=arguments):
                self.assert_parse_exits_two(*arguments)

    def test_invalid_tokenizer_budgets_and_benchmark_repeats_exit_two(self):
        invalid_values = (
            ("--tokenizer-vocab-size", "0"),
            ("--tokenizer-max-subword-length", "0"),
            ("--benchmark-repeats", "0"),
        )
        for arguments in invalid_values:
            with self.subTest(arguments=arguments):
                self.assert_parse_exits_two(*arguments)


if __name__ == "__main__":
    unittest.main()
