"""Describe one captured frame through a local Ollama vision model."""

import base64
from http.client import HTTPConnection, HTTPException
import json

import cv2

from .parts import SKELETON_VIEW, find_part


VLM_MODEL = "qwen3-vl:2b-instruct"
VLM_PORT = 11434
VISIBLE_REGIONS = (
    "Face", "Left eye", "Right eye", "Left iris", "Right iris", "Nose", "Mouth",
    "Left shoulder", "Right shoulder", "Left elbow", "Right elbow", "Left hand", "Right hand",
    "Left hip", "Right hip", "Left knee", "Right knee", "Left ankle", "Right ankle",
)


def tracked_regions(detection, show_hands=True):
    return tuple(name for name in VISIBLE_REGIONS if find_part(detection, name, show_hands) is not None)


def describe_frame(bgr, regions, pose=None, selected=SKELETON_VIEW, port=VLM_PORT):
    height, width = bgr.shape[:2]
    scale = min(1.0, 640 / max(width, height))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 87])
    if not ok:
        raise RuntimeError("Could not prepare the camera frame.")

    # A fixed loopback host avoids proxies and redirects to another service.
    endpoint = HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        endpoint.request("GET", "/api/tags")
        tags = endpoint.getresponse()
        if tags.status != 200:
            raise RuntimeError(f"Ollama model list returned HTTP {tags.status}.")
        available = json.loads(tags.read()).get("models", [])
        if not any((model.get("name") or model.get("model")) == VLM_MODEL for model in available):
            raise RuntimeError(f"Download the local vision model with: ollama pull {VLM_MODEL}")
        prompt = "Describe the person's posture and where their arms and hands are in one or two short sentences."
        if selected in regions and selected != SKELETON_VIEW:
            prompt += f" Briefly mention whether the {selected.lower()} is visible."
        if pose:
            prompt += f" The tracker suggests this pose: {pose}."
        request = {
            "model": VLM_MODEL, "stream": False,
            "messages": [
                {"role": "system", "content": (
                    "Write a plain-text video caption of at most 35 words. Describe observable posture and visibility. "
                    "Avoid lists and guesses about appearance, identity, emotion, health, or gaze."
                )},
                {"role": "user", "content": prompt, "images": [base64.b64encode(jpeg).decode("ascii")]}
            ],
            "options": {"temperature": 0, "num_predict": 96, "num_ctx": 4096},
        }
        endpoint.request("POST", "/api/chat", body=json.dumps(request).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
        response = endpoint.getresponse()
        payload = json.loads(response.read())
        if response.status != 200 or payload.get("error"):
            raise RuntimeError(f"Ollama could not describe the frame. {payload.get('error', response.reason)}")
        text = payload["message"]["content"]
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("The local model returned an empty description. Try again with a clear view of a person.")
        cleaned = " ".join(text.split())
        if len(cleaned.split()) > 55:
            completed = cleaned[:350].rpartition(".")[0]
            return completed + "." if completed else " ".join(cleaned.split()[:55]) + "…"
        return cleaned
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"Start Ollama on this laptop and run: ollama pull {VLM_MODEL}. {error}") from error
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError("Ollama returned an unreadable vision response. Try again with a new frame.") from error
    finally:
        endpoint.close()
