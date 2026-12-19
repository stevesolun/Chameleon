"""Format checks from local asset transport through real model preprocessing."""

import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from chameleon.media.decoding import MAX_BYTES, decode_asset
from chameleon.media.transforms import transform_asset
from chameleon.models.multimodal import _read_asset


class MediaFormatTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Requires Pillow")
    def test_png_transparency_is_preserved_through_brightness(self):
        from PIL import Image

        red, green = (255, 0, 0), (0, 255, 0)
        palette = Image.new("P", (2, 1))
        palette.putpalette([*red, *green])
        palette.putpixel((1, 0), 1)
        palette.info["transparency"] = 0
        rgb = Image.new("RGB", (2, 1), red)
        rgb.putpixel((1, 0), green)
        rgb.info["transparency"] = red
        rgba = Image.new("RGBA", (2, 1), (*red, 0))
        rgba.putpixel((1, 0), (*green, 255))
        with tempfile.TemporaryDirectory() as directory:
            for original in (rgba, palette, rgb):
                with self.subTest(mode=original.mode):
                    path = Path(directory) / f"{original.mode}.png"
                    original.save(path)
                    before, _ = decode_asset("image", path.read_bytes())
                    self.assertEqual(before.getpixel((0, 0)), (255, 255, 255))
                    self.assertEqual(before.getpixel((1, 0)), green)
                    variant = path.with_suffix(".variant.png")
                    transform_asset(path, variant, "image", "brightness", 1, 42)
                    after, _ = decode_asset("image", variant.read_bytes())
                    self.assertEqual(after.getpixel((0, 0)), (255, 255, 255))
                    self.assertLess(after.getpixel((1, 0))[1], 255)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Requires Pillow")
    def test_hidden_colors_neither_bleed_into_blur_nor_count_as_a_change(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.png"
            variant = Path(directory) / "variant.png"
            source = Image.new("RGBA", (2, 1), (255, 0, 0, 0))
            source.save(path)
            with self.assertRaisesRegex(ValueError, "did not change image pixels"):
                transform_asset(path, variant, "image", "brightness", 1, 42)
            source.putpixel((1, 0), (0, 255, 0, 255))
            source.save(path)
            transform_asset(path, variant, "image", "blur", 1, 42)
            after, _ = decode_asset("image", variant.read_bytes())
            red, green, blue = after.getpixel((0, 0))
            self.assertEqual(red, blue)
            self.assertEqual(green, 255)
            self.assertLess(red, green)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg")
    def test_quicktime_without_ftyp_retains_all_frames_and_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mov"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=32x32:r=8:d=1",
                "-movflags", "+faststart", "-c:v", "mpeg4", "-threads", "1", str(path),
            ], check=True, timeout=15)
            data = path.read_bytes()
            self.assertEqual(_read_asset(path, "video", MAX_BYTES)[1:], (data, "video/quicktime"))
            # Move ftyp behind moov as padding, preserving absolute sample offsets.
            start = int.from_bytes(data[:4], "big")
            end = start + int.from_bytes(data[start:start + 4], "big")
            legacy = data[start:end] + data[:4] + b"free" + data[8:start] + data[end:]
            self.assertEqual(legacy[4:8], b"moov")
            path.write_bytes(legacy)
            _, payload, mime = _read_asset(path, "video", MAX_BYTES)
            self.assertEqual((payload, mime), (legacy, "video/quicktime"))
            self.assertEqual(decode_asset("video", payload)[1], list(range(8)))
            wrong_suffix = path.rename(path.with_suffix(".mp4"))
            with self.assertRaises(ValueError):
                _read_asset(wrong_suffix, "video", MAX_BYTES)

    def test_quicktime_atom_alone_is_not_a_video(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.mov"
            for atom in (b"moov", b"mdat", b"free", b"wide", b"junk"):
                with self.subTest(atom=atom), self.assertRaises(ValueError):
                    path.write_bytes((16).to_bytes(4, "big") + atom + bytes(8))
                    _read_asset(path, "video", MAX_BYTES)
