"""Deterministic media changes with measured structural invariants.

These checks preserve representation structure, not the answer to an arbitrary
question. Every nonzero variant still needs a task-aware semantic review.
"""

import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import warnings
import wave

import numpy as np
import pandas as pd

from chameleon.media.assets import local_asset, sha256_file

TRANSFORM_VERSION = "chameleon-media-v1"


def _number(default, minimum, maximum, description):
    return {"default": default, "min": minimum, "max": maximum, "description": description}


TRANSFORMS = {
    "image": {
        "blur": {"label": "Gaussian blur", "parameters": {"max_radius": _number(2.0, .01, 10, "Maximum Gaussian radius in pixels at μ=1.")}},
        "brightness": {"label": "Reduced brightness", "parameters": {"max_change": _number(.2, .001, .8, "Maximum proportional brightness reduction.")}},
    },
    "audio": {
        "gain": {"label": "Reduced audio gain", "parameters": {"max_gain_change": _number(.2, .001, .8, "Maximum amplitude reduction at μ=1.")}},
        "noise": {"label": "Bounded audio noise", "parameters": {"max_noise": _number(.005, .00001, .1, "Maximum uniform noise amplitude as a fraction of full scale.")}},
    },
    "video": {
        "brightness": {"label": "Reduced video brightness", "parameters": {"max_change": _number(.15, .001, .5, "Maximum brightness reduction at μ=1.")}},
        "blur": {"label": "Video Gaussian blur", "parameters": {"max_sigma": _number(1.5, .01, 10, "Maximum spatial Gaussian sigma in pixels.")}},
    },
    "time_series": {
        "jitter": {"label": "Bounded numeric jitter", "parameters": {
            "max_relative_noise": _number(.01, .000001, .2, "Maximum noise relative to each signal's scale."),
            "time_column": {"default": "time", "description": "Column retained exactly as the sample time/index."},
        }},
    },
}
TRANSFORMS["sensor"] = copy.deepcopy(TRANSFORMS["time_series"])


def available_transforms(modality):
    if modality not in TRANSFORMS:
        raise ValueError(f"No media transforms for {modality!r}.")
    return copy.deepcopy(TRANSFORMS[modality])


def default_transform(modality):
    return next(iter(available_transforms(modality)))


def normalize_experiment(modality, experiment=None):
    supplied = dict(experiment or {})
    unknown = set(supplied) - {"axis", "transform", "seed", "parameters"}
    if unknown:
        raise ValueError("Unknown experiment settings: " + ", ".join(sorted(unknown)))
    axis = supplied.get("axis", "question")
    if axis not in {"question", "media", "joint"}:
        raise ValueError("axis must be question, media, or joint.")
    transform = supplied.get("transform") or default_transform(modality)
    choices = available_transforms(modality)
    if transform not in choices:
        raise ValueError(f"Choose a {modality} transform: " + ", ".join(choices))
    seed = supplied.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be an integer from 0 through 4294967295.")
    parameters = supplied.get("parameters") or {}
    if not isinstance(parameters, dict):
        raise ValueError("Transform parameters must be a JSON object.")
    schema = choices[transform]["parameters"]
    if set(parameters) - set(schema):
        raise ValueError("Unknown transform parameters: " + ", ".join(sorted(set(parameters) - set(schema))))
    normalized = {}
    for name, rule in schema.items():
        value = parameters.get(name, rule["default"])
        if "min" in rule:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not rule["min"] <= value <= rule["max"]:
                raise ValueError(f"{name} must be a finite number between {rule['min']} and {rule['max']}.")
            value = float(value)
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonblank column name.")
        normalized[name] = value
    return {"axis": axis, "transform": transform, "seed": seed, "parameters": normalized}


def _image(path):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Image benchmarks require Pillow. Install chameleon-eval[media].") from exc
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as source:
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Use a single still image. Animated files belong in the video module.")
                if source.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ValueError("Images must be PNG, JPEG, or WebP.")
                if source.width * source.height > 40_000_000:
                    raise ValueError("Images must not exceed 40 million pixels.")
                # Preserve displayed EXIF orientation before reporting dimensions.
                from PIL import ImageOps
                # PNG tRNS can encode transparency without an explicit alpha band.
                has_alpha = "A" in source.getbands() or "transparency" in source.info
                return ImageOps.exif_transpose(source).convert("RGBA" if has_alpha else "RGB")
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ValueError("Images must not exceed 40 million pixels.") from exc


def _display_rgb(image):
    """Compare transformed pixels on the same white background used by CLIP."""
    if image.mode == "RGB":
        return image
    from PIL import Image

    background = Image.new("RGB", image.size, "white")
    background.paste(image, mask=image.getchannel("A"))
    return background


def _audio(path):
    try:
        with wave.open(str(path), "rb") as source:
            parameters = source.getparams()
            if source.getcomptype() != "NONE" or source.getsampwidth() not in (1, 2, 4):
                raise ValueError("Audio must be uncompressed 8-, 16-, or 32-bit PCM WAV.")
            if source.getframerate() <= 0:
                raise ValueError("Audio must have a positive sample rate.")
            if not 0 < source.getnframes() <= 300 * source.getframerate():
                raise ValueError("Audio must contain samples and be no longer than 300 seconds.")
            frames = source.readframes(source.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError("Audio must be an uncompressed PCM WAV file.") from exc
    width = parameters.sampwidth
    dtype = {1: np.dtype("u1"), 2: np.dtype("<i2"), 4: np.dtype("<i4")}[width]
    samples = np.frombuffer(frames, dtype=dtype).astype(np.float64)
    if width == 1:
        samples -= 128
    if len(samples) != parameters.nframes * parameters.nchannels:
        raise ValueError("WAV data is truncated.")
    return parameters, samples, dtype


def _series(path, time_column="time"):
    # Check the raw CSV before pandas can invent missing column names or infer
    # an index from over-wide rows. Both would silently change the supplied data.
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = next(rows, [])
            if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
                raise ValueError("Numeric asset column names must be nonempty and unique.")
            for row_number, row in enumerate(rows, 2):
                if len(row) != len(header):
                    raise ValueError(f"Numeric asset row {row_number} must contain exactly {len(header)} cells, matching its header.")
                if row_number > 100_001:
                    raise ValueError("Numeric assets need 1 to 100,000 rows.")
    except csv.Error as exc:
        raise ValueError("Numeric assets must contain valid CSV.") from exc
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    if data.empty or len(data) > 100_000 or data.columns.duplicated().any():
        raise ValueError("Numeric assets need 1 to 100,000 rows and unique column names.")
    if time_column not in data or len(data.columns) < 2:
        raise ValueError(f"Numeric assets need time/index column {time_column!r} and at least one numeric signal. Set parameters.time_column if its name differs.")
    if data.columns[0] != time_column:
        raise ValueError("The configured time/index column must be the first CSV column. Reorder the columns before importing.")
    if data[time_column].str.strip().eq("").any():
        raise ValueError("Time/index cells must not be blank.")
    columns = [name for name in data if name != time_column]
    try:
        numbers = data[columns].astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError("All columns other than the time/index must contain numeric values.") from exc
    if not np.isfinite(numbers.to_numpy()).all():
        raise ValueError("Numeric assets cannot contain NaN or infinite values.")
    return data, numbers, columns


def _video_info(path):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise ImportError("Video processing needs ffmpeg and ffprobe on PATH; the Docker image includes them.")
    result = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-show_streams", "-show_format", "-of", "json", str(path),
    ], capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise ValueError("FFprobe could not read the video file.")
    data = json.loads(result.stdout)
    videos = [stream for stream in data.get("streams", []) if stream.get("codec_type") == "video"]
    if len(videos) != 1:
        raise ValueError("Video assets must contain exactly one video stream.")
    duration = float(data.get("format", {}).get("duration", 0))
    if not 0 < duration <= 300:
        raise ValueError("Videos must have a known duration between 0 and 300 seconds.")
    stream = videos[0]
    width, height = int(stream.get("width", 0)), int(stream.get("height", 0))
    if width * height > 8_500_000:
        raise ValueError("Videos must not exceed approximately 4K resolution.")
    # FFmpeg applies the display matrix when decoding and transcoding phone
    # footage. Compare displayed dimensions even if the output stores upright pixels.
    rotation = next((item["rotation"] for item in stream.get("side_data_list", [])
                     if "rotation" in item), stream.get("tags", {}).get("rotate", 0))
    if float(rotation) % 180 == 90:
        width, height = height, width
    frames = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path),
    ], capture_output=True, text=True, timeout=120)
    if frames.returncode:
        raise ValueError("Could not verify all video frame timestamps.")
    all_frames = json.loads(frames.stdout).get("frames", [])
    if any("best_effort_timestamp_time" not in frame for frame in all_frames):
        raise ValueError("Every video frame must have a verifiable timestamp.")
    times = [float(frame["best_effort_timestamp_time"]) for frame in all_frames]
    if not times or len(times) > 50_000:
        raise ValueError("Videos need between 1 and 50,000 frames with timestamps.")
    signatures = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(path),
        "-map", "0:v:0", "-map", "0:a?", "-c:v", "rawvideo", "-pix_fmt", "rgb24", "-c:a", "pcm_f64le",
        "-threads", "1", "-f", "streamhash", "-hash", "sha256", "-",
    ], capture_output=True, text=True, timeout=300)
    if signatures.returncode:
        raise ValueError("Could not verify the complete decoded video and audio streams.")
    hashes = [line.strip().split(",", 2) for line in signatures.stdout.splitlines() if ",SHA256=" in line]
    video_hashes = [parts[2] for parts in hashes if parts[1] == "v"]
    audio_hashes = [parts[2] for parts in hashes if parts[1] == "a"]
    if len(video_hashes) != 1:
        raise ValueError("Could not verify the complete video content.")
    return {"width": width, "height": height, "duration": duration,
            "frames": len(times), "timestamps": times,
            "audio_streams": len([s for s in data.get("streams", []) if s.get("codec_type") == "audio"]),
            "video_sha256": video_hashes[0], "audio_sha256": audio_hashes}


def validate_asset(path, modality, parameters=None):
    path = local_asset(path)
    parameters = parameters or {}
    if modality == "image":
        image = _image(path)
        return {"width": image.width, "height": image.height}
    if modality == "audio":
        info, _, _ = _audio(path)
        return {"samples": info.nframes, "channels": info.nchannels, "sample_rate": info.framerate, "sample_width": info.sampwidth}
    if modality == "video":
        return _video_info(path)
    if modality in {"time_series", "sensor"}:
        data, _, _ = _series(path, parameters.get("time_column", "time"))
        time_column = parameters.get("time_column", "time")
        time_hash = hashlib.sha256(json.dumps(data[time_column].tolist(), ensure_ascii=False).encode()).hexdigest()
        return {"rows": len(data), "columns": list(data.columns), "time_column": time_column, "time_sha256": time_hash}
    raise ValueError(f"Unsupported media modality: {modality}")


def transform_asset(source, destination, modality, transform, mu, seed, parameters=None):
    """Write a real changed asset and return its reproducible transform record."""
    if not isinstance(mu, (int, float)) or not math.isfinite(mu) or not 0 < mu <= 1:
        raise ValueError("Media transformations require 0 < μ ≤ 1; baseline copies remain unchanged.")
    settings = normalize_experiment(modality, {"axis": "media", "transform": transform, "seed": int(seed), "parameters": parameters or {}})
    parameters = settings["parameters"]
    source = local_asset(source)
    target_path = Path(destination)
    if target_path.resolve() == source or (target_path.exists() and target_path.samefile(source)):
        raise ValueError("Write transformed media to a different file; the original asset must remain unchanged.")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    strength = float(mu) * float(rng.uniform(.75, 1.0))
    metadata = {}
    # Only replace a previous variant after the new file passes every check.
    with tempfile.TemporaryDirectory(dir=target_path.parent) as temporary:
        destination = Path(temporary) / target_path.name
        if modality == "image":
            from PIL import ImageChops, ImageEnhance, ImageFilter
            image = _image(source)
            if transform == "blur":
                # Premultiply alpha so hidden colors cannot bleed across edges.
                pixels = image.convert("RGBa") if image.mode == "RGBA" else image
                changed = pixels.filter(ImageFilter.GaussianBlur(parameters["max_radius"] * strength))
                if changed.mode == "RGBa":
                    changed = changed.convert("RGBA")
            else:
                changed = ImageEnhance.Brightness(image).enhance(1 - parameters["max_change"] * strength)
            if ImageChops.difference(_display_rgb(image), _display_rgb(changed)).getbbox() is None:
                raise ValueError("This transform did not change image pixels. Choose another transform or stronger parameters.")
            changed.save(destination, format="PNG")
            metadata = {"width": image.width, "height": image.height}
        elif modality == "audio":
            info, samples, dtype = _audio(source)
            peak = float(2 ** (8 * info.sampwidth - 1))
            changed = samples * (1 - parameters["max_gain_change"] * strength) if transform == "gain" else samples + rng.uniform(-1, 1, samples.shape) * parameters["max_noise"] * strength * peak
            changed = np.clip(np.rint(changed), -peak, peak - 1)
            if np.array_equal(samples, changed):
                raise ValueError("This transform did not change audio samples. Choose noise or stronger parameters.")
            if info.sampwidth == 1:
                changed += 128
            with wave.open(str(destination), "wb") as target:
                target.setparams(info)
                target.writeframes(changed.astype(dtype).tobytes())
            metadata = {"samples": info.nframes, "sample_rate": info.framerate, "channels": info.nchannels, "sample_width": info.sampwidth}
        elif modality in {"time_series", "sensor"}:
            original, numbers, columns = _series(source, parameters["time_column"])
            values = numbers.to_numpy()
            try:
                with np.errstate(over="raise", invalid="raise"):
                    scales = np.maximum(np.maximum(np.ptp(values, axis=0), np.abs(values).max(axis=0)), 1e-12)
                    changed = values + rng.uniform(-1, 1, values.shape) * scales * parameters["max_relative_noise"] * strength
            except FloatingPointError as exc:
                raise ValueError("Numeric jitter exceeds the finite range. Rescale the signals before import.") from exc
            if np.array_equal(values, changed):
                raise ValueError("This transform did not change numeric values.")
            output = original.copy()
            for index, column in enumerate(columns):
                output[column] = [format(value, ".17g") for value in changed[:, index]]
            output.to_csv(destination, index=False)
            metadata = {"rows": len(original), "columns": list(original.columns), "time_column": parameters["time_column"], "column_scales": dict(zip(columns, scales.tolist()))}
        elif modality == "video":
            before = _video_info(source)
            effect = f"gblur=sigma={parameters['max_sigma'] * strength:.9g}" if transform == "blur" else f"eq=brightness={-parameters['max_change'] * strength:.9g}"
            result = subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file,pipe", "-i", str(source),
                "-map", "0:v:0", "-map", "0:a?", "-vf", effect, "-fps_mode", "passthrough",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "copy", "-map_metadata", "-1", str(destination),
            ], capture_output=True, text=True, timeout=300)
            if result.returncode:
                raise ValueError("FFmpeg could not transform this video while retaining its audio. Convert to MP4 with a supported audio codec first.")
            after = _video_info(destination)
            if any(before[key] != after[key] for key in ("width", "height", "frames", "audio_streams", "audio_sha256")):
                raise ValueError("Video transformation changed dimensions, frame count, or audio streams.")
            if before["video_sha256"] == after["video_sha256"]:
                raise ValueError("This transform did not change video pixels. Choose another transform or stronger parameters.")
            before_times = np.array(before["timestamps"]) - before["timestamps"][0]
            after_times = np.array(after["timestamps"]) - after["timestamps"][0]
            if not np.allclose(before_times, after_times, rtol=0, atol=.001) or abs(before["duration"] - after["duration"]) > .01:
                raise ValueError("Video transformation changed timing. This source cannot be safely transformed by this profile.")
            metadata = {key: before[key] for key in ("width", "height", "frames", "duration", "audio_streams", "video_sha256", "audio_sha256")}
            metadata["timing_tolerance_seconds"] = .001
            metadata["ffmpeg_version"] = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
        else:
            raise ValueError(f"Unsupported modality: {modality}")
        if sha256_file(source) == sha256_file(destination):
            raise ValueError("The media transform produced unchanged bytes.")
        destination.replace(target_path)
    return {"name": transform, "version": TRANSFORM_VERSION, "mu": float(mu), "seed": int(seed),
            "effective_strength": strength, "parameters": parameters, "structural_checks": metadata}
