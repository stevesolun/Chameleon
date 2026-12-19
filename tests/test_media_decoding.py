"""Local model preprocessing with actual file decoders, independent of weights."""

import importlib.util
import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import wave

import numpy as np

from chameleon.media.decoding import MAX_BYTES, _frame_indices, decode_asset


def wav(values, *, rate=48000, width=2, channels=1):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        output.writeframes(values)
    return buffer.getvalue()


class LocalDecoderTests(unittest.TestCase):
    def test_invalid_inputs(self):
        for kind, raw in (("image", b""), ("text", b"a"), ("audio", b"bad WAV"), ("image", b"bad PNG"),
                          ("video", b"#EXTM3U"), ("audio", b"x" * (MAX_BYTES + 1))):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                decode_asset(kind, raw)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Requires Pillow")
    def test_image_orientation_and_transparency(self):
        from PIL import Image

        source = Image.new("RGBA", (4, 2), (255, 0, 0, 0))
        source.putpixel((0, 0), (0, 255, 0, 255))
        exif = source.getexif()
        exif[274] = 6
        data = io.BytesIO()
        source.save(data, format="PNG", exif=exif)
        image, indices = decode_asset("image", data.getvalue())
        self.assertIsNone(indices)
        self.assertEqual((image.size, image.mode), ((2, 4), "RGB"))
        self.assertEqual(image.getpixel((1, 0)), (0, 255, 0))
        self.assertEqual(image.getpixel((0, 3)), (255, 255, 255))

    def test_pcm_scaling_preserves_relative_gain_and_downmix(self):
        for width, raw in (
            (1, bytes([0, 128, 192])),
            (2, np.array([-32768, 0, 16384], dtype="<i2").tobytes()),
            (4, np.array([-2147483648, 0, 1073741824], dtype="<i4").tobytes()),
        ):
            signal, indices = decode_asset("audio", wav(raw, width=width))
            self.assertIsNone(indices)
            self.assertEqual(signal.dtype, np.float32)
            np.testing.assert_array_equal(signal, [-1, 0, .5])
        raw = np.array([16384, 0, 4096, -4096], dtype="<i2").tobytes()
        samples, _ = decode_asset("audio", wav(raw, channels=2))
        np.testing.assert_array_equal(samples, [.25, 0])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "Requires scipy for resampling")
    def test_resample_full_clip_and_keep_duration(self):
        raw = (np.sin(2 * np.pi * 440 * np.arange(44100) / 44100) * 20000).astype("<i2").tobytes()
        signal, _ = decode_asset("audio", wav(raw, rate=44100))
        self.assertEqual((signal.shape, signal.dtype), ((48000,), np.float32))
        self.assertEqual(np.argmax(np.abs(np.fft.rfft(signal))), 440)
        self.assertLessEqual(np.abs(signal).max(), 1)

    def test_audio_limits_prevent_random_model_cropping(self):
        audio = wav(bytes(960000))
        self.assertEqual(len(decode_asset("audio", audio)[0]), 480000)
        for raw in (audio[:-2], wav(b""), wav(bytes(960002)), wav(bytes(3), width=3), wav(bytes(8), rate=500000)):
            with self.assertRaises(ValueError):
                decode_asset("audio", raw)

    def test_temporal_sampling_uses_timestamps_and_repeats_short_clips(self):
        def indices(times):
            return _frame_indices({
                "format": {"duration": "1.0"}, "streams": [{"width": 40, "height": 20}],
                "frames": [{"best_effort_timestamp_time": t} for t in times],
            })

        self.assertEqual(indices([1]), [0] * 8)
        self.assertEqual(indices([1, 2]), [0] * 4 + [1] * 4)
        self.assertEqual(indices([0, .05, .85, 1]), [0, 1, 1, 1, 2, 2, 2, 3])
        for times in ([], [0, float("nan")], [1, 0], [0, 301], [0] * 50001):
            with self.assertRaises(ValueError):
                indices(times)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg")
    def test_decoded_video_covers_both_ends_with_audio_present(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            frames = np.zeros((3, 48, 64, 3), dtype=np.uint8)
            for index in range(3):
                frames[index, :, :, index] = 255
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x48", "-r", "3",
                "-i", "pipe:0", "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "mpeg4", "-c:a", "aac",
                "-threads", "1", str(path),
            ], input=frames.tobytes(), timeout=15, check=True)
            images, indices = decode_asset("video", path.read_bytes())
        self.assertEqual(indices, [0, 0, 1, 1, 1, 1, 2, 2])
        self.assertEqual(len(images), 8)
        for frame, index in zip(images, indices):
            self.assertEqual(frame.shape, (224, 224, 3))
            self.assertEqual(np.argmax(frame[112, 112]), index)
            self.assertGreater(frame[112, 112, index], 240)
        with self.assertRaises(ValueError):
            decode_asset("video", b"0000ftyp" + bytes(8))
