"""Dependency-free definitions shared by the wizard, client and local server."""

from urllib.parse import urlsplit

ENDPOINT = "http://127.0.0.1:8090/v1"
MODELS = {
    "image": "openai/clip-vit-base-patch32",
    "audio": "laion/clap-htsat-unfused",
    "video": "microsoft/xclip-base-patch32",
}
REVISIONS = {
    "image": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    "audio": "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
    "video": "a2e27a78a2b5d802e894b8a1ef14f3a8ce490963",
}
VIDEO_SAMPLING = "Eight frames at uniform time intervals including both endpoints. Visual track only."
PROTOCOL = "chameleon-contrastive-v1"


def local_modality(provider, model, endpoint):
    """Reserve these model IDs for the bundled protocol on loopback only."""
    if provider == "openai-compatible" and urlsplit(endpoint or "").hostname in {"localhost", "127.0.0.1", "::1"}:
        return next((key for key, name in MODELS.items() if name == model), None)
    return None


def settings_for(modality):
    representation = {
        "image": "RGB still",
        "audio": "mono 48 kHz, up to 10 seconds, whole waveform",
        "video": VIDEO_SAMPLING,
    }[modality]
    return (f"{PROTOCOL} / {REVISIONS[modality]} / {representation} / "
            "highest similarity for question + space + choice text, ties use first in order")
