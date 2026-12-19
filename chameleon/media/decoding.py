"""Bounded CPU preprocessing for the local CLIP, CLAP and X-CLIP targets."""

import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np

from chameleon.media.transforms import _display_rgb, _image


MAX_BYTES = 8 * 1024 * 1024
SAMPLE_RATE = 48_000
FRAME_COUNT = 8
FRAME_SIZE = 224
_LEGACY_MOV_ATOMS = (b"moov", b"mdat", b"wide", b"free")


def _mono(data):
    try:
        with wave.open(io.BytesIO(data), "rb") as source:
            channels, width, rate, count, compression, _ = source.getparams()
            if compression != "NONE" or width not in (1, 2, 4):
                raise ValueError("Use an uncompressed 8-, 16- or 32-bit PCM WAV.")
            if not 1 <= rate <= 192_000 or not 1 <= count <= 10 * rate:
                raise ValueError("Local audio requires a nonempty WAV of at most 10 seconds and at most 192 kHz.")
            if count * channels * width > len(data):
                raise ValueError("Incomplete PCM WAV.")
            frames = source.readframes(count)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid PCM WAV.") from exc
    if len(frames) != count * channels * width:
        raise ValueError("Incomplete PCM WAV.")
    samples = np.frombuffer(frames, dtype={1: "u1", 2: "<i2", 4: "<i4"}[width])
    signal = samples.reshape(count, channels).mean(axis=1, dtype=np.float32)
    if width == 1:
        signal -= 128
    # Preserve gain changes. Normalizing each file by its peak erases this experiment.
    signal /= float(1 << (8 * width - 1))
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = math.gcd(SAMPLE_RATE, rate)
        signal = resample_poly(signal, SAMPLE_RATE // divisor, rate // divisor)
    return np.clip(signal, -1, 1).astype(np.float32, copy=False)


def _frame_indices(info):
    """Use presentation time, including when the original frame rate varies."""
    try:
        (stream,) = info["streams"]
        pixels = int(stream["width"]) * int(stream["height"])
        duration = float(info["format"]["duration"])
        times = np.array([float(row["best_effort_timestamp_time"]) for row in info["frames"]])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Video needs one video stream with a known duration and frame timestamps.") from exc
    if (not 0 < pixels <= 8_500_000 or not 0 < duration <= 300 or not 1 <= len(times) <= 50_000
            or not np.isfinite(times).all() or np.any(np.diff(times) < 0) or times[-1] - times[0] > 300):
        raise ValueError("Video exceeds the 8.5 MP, 300 second or 50,000 frame limits or has invalid timestamps.")
    targets = np.linspace(times[0], times[-1], FRAME_COUNT)
    return [0, *(int(np.argmin(np.abs(times - t))) for t in targets[1:-1]), len(times) - 1]


def _video(data):
    # A seekable file is required for MP4 files with a trailing index. Explicit
    # demuxers avoid interpreting uploaded text as playlists or network URLs.
    if data[4:8] == b"ftyp" or data[4:8] in _LEGACY_MOV_ATOMS:
        demuxer = "mov"
    elif data.startswith(b"\x1aE\xdf\xa3"):
        demuxer = "matroska"
    else:
        raise ValueError("Expected an MP4, MOV or WebM video.")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "source"
        path.write_bytes(data)
        source = ["-v", "error", "-protocol_whitelist", "file", "-f", demuxer,
                  "-threads", "1", "-max_pixels", "8500000", "-i", str(path)]
        try:
            probe = subprocess.run([
                "ffprobe", *source, "-select_streams", "v", "-read_intervals", "%+#50001",
                "-show_entries", "frame=best_effort_timestamp_time:stream=width,height:format=duration",
                "-of", "json",
            ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60)
            indices = _frame_indices(json.loads(probe.stdout))
            unique = sorted(set(indices))
            select = "+".join(f"eq(n,{n})" for n in unique)
            # Scale and pad inside FFmpeg, so the pipe carries at most eight
            # 224x224 RGB frames. Keep all edges, including on portrait clips.
            filters = (f"select='{select}',scale={FRAME_SIZE}:{FRAME_SIZE}:force_original_aspect_ratio=decrease,"
                       f"pad={FRAME_SIZE}:{FRAME_SIZE}:(ow-iw)/2:(oh-ih)/2")
            decoded = subprocess.run([
                "ffmpeg", "-nostdin", "-xerror", *source, "-map", "0:v:0", "-an", "-vf", filters,
                "-vsync", "0", "-threads", "1", "-frames:v", str(len(unique)),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60)
        except FileNotFoundError as exc:
            raise ValueError("Install ffprobe and ffmpeg for local video inference.") from exc
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            raise ValueError("Could not decode the video within the local model limits.") from exc

    if len(decoded.stdout) != len(unique) * FRAME_SIZE * FRAME_SIZE * 3:
        raise ValueError("Could not decode every selected video frame.")
    frames = np.frombuffer(decoded.stdout, np.uint8).reshape(len(unique), FRAME_SIZE, FRAME_SIZE, 3)
    by_index = dict(zip(unique, frames))
    return [by_index[index] for index in indices], indices


def validate_legacy_mov(data):
    """A leading QuickTime atom alone is not a reliable format signature."""
    if data[4:8] not in _LEGACY_MOV_ATOMS:
        raise ValueError("Expected a QuickTime MOV file.")
    # Verify the exact transport bytes with the restricted MOV demuxer.
    _video(data)


def decode_asset(modality: str, data: bytes):
    """Return the complete model input and any frame indices, with no random cropping."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
        raise ValueError("A local media input must be nonempty and at most 8 MiB.")
    if modality == "audio":
        return _mono(data), None
    if modality == "video":
        return _video(data)
    if modality == "image":
        try:
            image = _image(io.BytesIO(data))
        except (OSError, SyntaxError) as exc:
            raise ValueError("Could not open the image. Use PNG, JPEG or WebP.") from exc
        return _display_rgb(image), None
    raise ValueError("Choose image, audio or video for the local media server.")
