"""Independent checks for token vectors and temporal preprocessing."""

import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from streams import encoding


class TokenVectorTests(unittest.TestCase):
    def test_utf8_bytes_wrap_around_unit_circle(self):
        tokens = (f"BYTE_{byte:02X}" for byte in "Aé".encode("utf-8"))
        angles = [math.tau * byte / 256 for byte in (0x41, 0xC3, 0xA9)]
        expected = [[math.cos(a), math.sin(a)] for a in angles]
        np.testing.assert_allclose(encoding.byte_vectors(tokens), expected, atol=1e-12)
        np.testing.assert_allclose(
            encoding.byte_vectors(["BYTE_00", "BYTE_40", "BYTE_80", "BYTE_C0"]),
            [[1, 0], [0, 1], [-1, 0], [0, -1]],
            atol=1e-12,
        )

    def test_invalid_byte_tokens(self):
        for token in ("A", "BYTE_1", "BYTE_100", "BYTE_G0", "BYTE_af"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                encoding.byte_vectors(["BYTE_00", token])

    def test_lookup_preserves_order_and_uses_fallback_key(self):
        table = {"a": [1, -2], "b": [3, 4], "?": [0, 1]}
        tokens = ["b", "missing", "a", "b"]
        with self.assertRaises(KeyError):
            encoding.lookup_vectors(tokens, table)
        np.testing.assert_array_equal(
            encoding.lookup_vectors(tokens, table, unknown="?"),
            [[3, 4], [0, 1], [1, -2], [3, 4]],
        )

    def test_invalid_lookup_vectors(self):
        for vector in ([[1, 2]], [np.nan], [np.inf], []):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                encoding.lookup_vectors(["a"], {"a": vector})
        with self.assertRaises(ValueError):
            encoding.lookup_vectors(["a", "b"], {"a": [1], "b": [1, 2]})
        with self.assertRaises(ValueError):
            encoding.lookup_vectors([], {"a": [1]})
        with self.assertRaises(ValueError):
            encoding.byte_vectors([])


class TemporalTests(unittest.TestCase):
    def test_lowpass_starts_at_zero_and_resets_before_next_block(self):
        values = np.array([[2], [0], [2]])
        np.testing.assert_array_equal(
            encoding.lowpass(values, retention=0.5), [[1], [0.5], [1.25]]
        )
        np.testing.assert_array_equal(
            encoding.lowpass(values, retention=0.5, reset_every=2), [[1], [0.5], [1]]
        )
        np.testing.assert_array_equal(encoding.lowpass(values, retention=0), values)

    def test_pool_complete_blocks_only(self):
        values = np.array([[1], [3], [5], [7], [9]])
        np.testing.assert_array_equal(encoding.pool_blocks(values, 2), [[2], [6]])
        np.testing.assert_array_equal(
            encoding.pool_blocks(values, 2, mode="last"), [[3], [7]]
        )

    def test_invalid_temporal_controls(self):
        values = np.array([[1.0], [3.0]])
        for retention in (-0.1, 1, np.nan, np.inf):
            with self.subTest(retention=retention), self.assertRaises(ValueError):
                encoding.lowpass(values, retention=retention)
        for size in (0, -1, 1.5):
            with self.subTest(reset_every=size), self.assertRaises(ValueError):
                encoding.lowpass(values, retention=0.5, reset_every=size)
            with self.subTest(size=size), self.assertRaises(ValueError):
                encoding.pool_blocks(values, size)
        with self.assertRaises(ValueError):
            encoding.pool_blocks(values, 3)
        with self.assertRaises(ValueError):
            encoding.pool_blocks(values, 2, mode="max")

    def test_temporal_inputs_require_finite_nonempty_matrices(self):
        for values in (np.empty((0, 1)), np.empty((2, 0)), [[np.nan]], [[np.inf]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                encoding.lowpass(values, retention=0.5)
            with self.subTest(values=values), self.assertRaises(ValueError):
                encoding.pool_blocks(values, 1)


class AudioTests(unittest.TestCase):
    def test_complete_mono_frames_and_duration(self):
        frames, duration = encoding.pcm_frames(
            [-1, 0, 0.5, 1, -0.5], sample_rate=8000, frame_size=2
        )
        np.testing.assert_array_equal(frames, [[-1, 0], [0.5, 1]])
        self.assertEqual(duration, 2 / 8000)

    def test_invalid_pcm(self):
        for samples in ([], [1.01], [-1.01], [np.nan], [np.inf], [[0, 1]]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                encoding.pcm_frames(samples, sample_rate=8000, frame_size=1)
        for rate in (0, -1, np.nan, np.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                encoding.pcm_frames([0], sample_rate=rate, frame_size=1)
        for size in (0, -1, 0.5, 2):
            with self.subTest(size=size), self.assertRaises(ValueError):
                encoding.pcm_frames([0], sample_rate=8000, frame_size=size)

    def test_wav_pcm16_signed_scaling_and_header_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mono.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 11025, 0, "NONE", ""))
                wav.writeframes(struct.pack("<4h", -32768, 0, 16384, 32767))
            frames, duration = encoding.read_wav(path, frame_size=2)
            np.testing.assert_array_equal(frames, [[-1, 0], [0.5, 32767 / 32768]])
            self.assertEqual(duration, 2 / 11025)

    def test_wav_rejects_stereo_and_eight_bit_pcm(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.wav"
            for channels, width in ((2, 2), (1, 1)):
                with wave.open(str(path), "wb") as wav:
                    wav.setparams((channels, width, 8000, 0, "NONE", ""))
                    wav.writeframes(bytes(8))
                with self.subTest(channels=channels, width=width), self.assertRaises(ValueError):
                    encoding.read_wav(path, frame_size=2)


if __name__ == "__main__":
    unittest.main()
