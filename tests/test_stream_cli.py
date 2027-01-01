'''Exercise the public stream runner with local text and PCM fixtures.'''

import io
import struct
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stream_tasks


class StreamCliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.train = Path(directory.name) / "train"
        self.test = Path(directory.name) / "test"

    def run_cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            run_stream_tasks.main(list(args))
        return output.getvalue()

    def assert_invalid(self, *args):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.run_cli(*args)
        self.assertEqual(error.exception.code, 2)

    def test_default_report(self):
        output = self.run_cli()
        self.assertRegex(output, r"bytes \| [1-9]\d* training cuts \| [1-9]\d* test cuts")
        for label in ("next", "endpoint", "path", "recall", "evolving", "frozen", "shuffled"):
            self.assertIn(label, output.lower())
        self.assertIn("[0.5, 0.5]", output)

    def test_text_representations(self):
        for mode in ("filtered", "words", "characters", "learned", "teacher"):
            with self.subTest(mode=mode):
                output = self.run_cli("--representation", mode)
                self.assertRegex(output, rf"{mode} \| [1-9]\d* training cuts \| [1-9]\d* test cuts")

    def test_utf8_cut_counts(self):
        self.train.write_text("éabc" * 3 + "ñ", encoding="utf-8")
        self.test.write_text("éabc" * 2 + "x", encoding="utf-8")
        files = ("--train", str(self.train), "--test", str(self.test))
        # Five-byte windows start at offsets 0, 3, 6, 9, 12 in 17 bytes
        # and at 0, 3, 6 in 11 bytes.
        output = self.run_cli(*files, "--context", "3", "--horizon", "2", "--stride", "3")
        self.assertIn("bytes | 5 training cuts | 3 test cuts", output)

        # Disjoint pairs leave 8 and 5 whole blocks, each window using 5.
        output = self.run_cli(*files, "--representation", "blocks", "--size", "2")
        self.assertIn("blocks | 4 training cuts | 1 test cuts", output)

    def write_wav(self, path, samples, rate):
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, rate, 0, "NONE", ""))
            audio.writeframes(struct.pack(f"<{samples}h", *range(samples)))

    def test_wav_frames_and_sample_rates(self):
        self.write_wav(self.train, 29, 8000)
        self.write_wav(self.test, 19, 8000)
        args = (
            "--representation", "wav", "--size", "3", "--stride", "2",
            "--train", str(self.train), "--test", str(self.test),
        )
        # Nine whole frames allow starts 0, 2, 4. Six allow only 0.
        self.assertIn("wav | 3 training cuts | 1 test cuts", self.run_cli(*args))
        self.write_wav(self.test, 19, 16000)
        self.assert_invalid(*args)

    def test_saved_windows_preserve_alignment_and_do_not_overwrite(self):
        self.train.write_text("ABCD", encoding="utf-8")
        self.test.write_text("ABCDEFG", encoding="utf-8")
        archive = self.train.with_suffix(".npz")
        args = (
            "--train", str(self.train), "--test", str(self.test),
            "--horizon", "2", "--save", str(archive),
        )
        output = self.run_cli(*args)
        self.assertIn("Next labels predicted", output)
        with np.load(archive, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["train_future_labels"], [["BYTE_43", "BYTE_44"]])
            np.testing.assert_array_equal(data["test_cut"], [2, 3, 4, 5])
            self.assertEqual(data["train_inputs"].shape, (1, 2, 2))
            self.assertEqual(data["test_future"].shape, (4, 2, 2))
            np.testing.assert_array_equal(data["test_document"], ["test"] * 4)
        original = archive.read_bytes()
        self.assert_invalid(*args)
        self.assertEqual(archive.read_bytes(), original)

    def test_rejects_shared_file(self):
        self.train.write_text("abcde" * 4, encoding="utf-8")
        self.assert_invalid("--train", str(self.train), "--test", str(self.train))

    def test_rejects_invalid_window_parameters(self):
        for option, value in (("--context", "1"), ("--horizon", "0"), ("--stride", "0")):
            with self.subTest(option=option):
                self.assert_invalid(option, value)

    def test_nengo_probe(self):
        output = self.run_cli("--nengo")
        self.assertIn("Nengo silent probe 60 ticks, 3 windows", output)


if __name__ == "__main__":
    unittest.main()
