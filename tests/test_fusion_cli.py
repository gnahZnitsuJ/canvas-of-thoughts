import contextlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_fusion


class FusionCliTests(unittest.TestCase):
    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            run_fusion.main(list(args))
        return out.getvalue()

    def write_data(self, directory, rows):
        path = Path(directory) / "data.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return str(path)

    def rows(self):
        return [
            {"id": "one", "split": "train", "prompt": "Mira keeps Mira", "answer": "Mira"},
            {"id": "two", "split": "train", "prompt": "Leo keeps Leo", "answer": "Leo"},
            {"id": "three", "split": "test", "prompt": "Mira passes Leo", "answer": "Leo"},
        ]

    def test_short_text_skips_unsupported_phrase_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = self.rows()
            for row in rows:
                row["prompt"] = row["prompt"].split()[0]
            out = self.run_cli("--data", self.write_data(directory, rows))
            self.assertIn("No training observations for phrase", out)
            self.assertIn("recurrent", out)

    def test_default_reports_split_counts(self):
        output = self.run_cli()
        self.assertRegex(output.lower(), r"8\s+train")
        self.assertRegex(output.lower(), r"4\s+(?:held[- ]out|test)")

    def test_diagnostic_details_replay_four_balanced_cases(self):
        output = self.run_cli("--diagnostic", "--details")
        for case, expected in (("Mira-kept", "Mira"), ("Leo-kept", "Leo"),
                               ("Mira-passed", "Leo"), ("Leo-passed", "Mira")):
            self.assertEqual(len(re.findall(rf"  {case} -> .* \(expected {expected}\)", output)), 4)
        guided = output.split("guided", 1)[1].split("recurrent", 1)[0]
        self.assertIn("4/4", guided)
        self.assertRegex(output, r"parallel\s+[0-3]/4")
        self.assertRegex(output.lower(), r"(?:4|four)\s+training")
        self.assertRegex(output.lower(), r"(?:0|no)\s+held[- ]out")

    def test_data_validation_rejects_invalid_datasets(self):
        cases = []
        for field in ("id", "split", "prompt", "answer"):
            rows = self.rows()
            del rows[0][field]
            cases.append(rows)
        for field in ("id", "split", "prompt", "answer"):
            rows = self.rows()
            rows[0][field] = 123
            cases.append(rows)
        rows = self.rows()
        rows[-1]["id"] = rows[0]["id"]
        cases.append(rows)
        cases.extend([[self.rows()[0]], [self.rows()[-1]]])
        rows = self.rows()
        rows[0]["split"] = "validation"
        cases.append(rows)
        with tempfile.TemporaryDirectory() as directory:
            for rows in cases:
                with self.subTest(rows=rows), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        self.run_cli("--data", self.write_data(directory, rows))
                    self.assertEqual(raised.exception.code, 2)

    def test_custom_prompt_predictions_ignore_test_answers(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = self.rows()
            path = self.write_data(directory, rows)
            first = self.run_cli("--data", path, "--prompt", "Mira passes Leo")
            rows[-1]["answer"] = "Mira"
            self.write_data(directory, rows)
            second = self.run_cli("--data", path, "--prompt", "Mira passes Leo")
        pattern = r"^  Answer (.*?) \| provisional weights.*$"
        predictions = re.findall(pattern, first, re.MULTILINE)
        self.assertEqual(len(predictions), 4)
        self.assertEqual(predictions, re.findall(pattern, second, re.MULTILINE))

    def test_word_memory_does_not_learn_test_vocabulary(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = self.rows()
            rows[-1]["prompt"] = "uniquetesttoken"
            path = self.write_data(directory, rows)
            first = self.run_cli("--data", path, "--word-memory", "presence", "--prompt", "uniquetesttoken")
            rows[-1]["prompt"] = "anotherunseentoken"
            self.write_data(directory, rows)
            second = self.run_cli("--data", path, "--word-memory", "presence", "--prompt", "uniquetesttoken")
        pattern = r"^  Answer (.*?) \| provisional weights.*$"
        self.assertEqual(re.findall(pattern, first, re.MULTILINE), re.findall(pattern, second, re.MULTILINE))


if __name__ == "__main__":
    unittest.main()
