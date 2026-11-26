"""Download the exact model files required by Full-Body Tracker."""

from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import os


POSE_MODEL = "pose_landmarker_full.task"
FAST_POSE_MODEL = "pose_landmarker_lite.task"
FACE_MODEL = "face_landmarker.task"
HAND_MODEL = "hand_landmarker.task"
WRIST_MODEL = "handpose_estimation_mediapipe_2023feb.onnx"


@dataclass(frozen=True)
class ModelAsset:
    name: str
    digest: str
    urls: tuple[str, ...]


MODELS = (
    ModelAsset(
        POSE_MODEL,
        "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
        (
            "https://mediapipe-models.storage.googleapis.com/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        ),
    ),
    ModelAsset(
        FAST_POSE_MODEL,
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
        (
            "https://mediapipe-models.storage.googleapis.com/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        ),
    ),
    ModelAsset(
        FACE_MODEL,
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        (
            "https://mediapipe-models.storage.googleapis.com/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        ),
    ),
    ModelAsset(
        HAND_MODEL,
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        (
            "https://mediapipe-models.storage.googleapis.com/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        ),
    ),
    ModelAsset(
        WRIST_MODEL,
        "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c",
        (
            "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/4b2a0b446e5cf2f11fb6b2c7251091c035d2c1f7/handpose_estimation_mediapipe_2023feb.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx",
        ),
    ),
)


def default_model_directory():
    if os.name == "nt":
        cache = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "full-body-tracker" / "models"


def matches_checksum(path, asset):
    return path.is_file() and sha256(path.read_bytes()).hexdigest() == asset.digest


def download_model(directory, asset):
    target = directory / asset.name
    if matches_checksum(target, asset):
        return

    print(f"Downloading {asset.name}", flush=True)
    last_error = None
    for url in asset.urls:
        temporary = None
        try:
            request = Request(url, headers={"User-Agent": "Full-Body-Tracker"})
            with urlopen(request, timeout=35) as response:
                with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as output:
                    temporary = Path(output.name)
                    copyfileobj(response, output)
            if not matches_checksum(temporary, asset):
                raise ValueError(f"Checksum mismatch for {asset.name}")
            temporary.replace(target)
            return
        except (OSError, HTTPException, ValueError) as error:
            last_error = error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {asset.name}: {last_error}") from last_error


def ensure_models(directory, fast=False):
    directory = directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for asset in MODELS:
        if not (fast and asset.name == POSE_MODEL):
            download_model(directory, asset)
    return directory
