"""Run the desktop tracker or prepare its model files."""

import argparse
from pathlib import Path

from .models import default_model_directory, ensure_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Default camera number.")
    parser.add_argument("--video", type=Path, help="Open this video at launch.")
    parser.add_argument("--model-dir", type=Path, default=default_model_directory(),
                        help="Directory for the model files.")
    parser.add_argument("--fast", action="store_true", help="Use the lighter body model for higher frame rates.")
    parser.add_argument("--ollama-port", type=int, default=11434, help="Local Ollama port for Describe frame.")
    parser.add_argument("--download-models", action="store_true",
                        help="Prepare the models and exit.")
    args = parser.parse_args()
    if not 1 <= args.ollama_port <= 65535:
        parser.error("--ollama-port must be between 1 and 65535.")
    try:
        model_dir = ensure_models(args.model_dir, fast=args.fast)
    except (OSError, RuntimeError) as error:
        parser.error(str(error))
    if args.download_models:
        print(f"Models ready in {model_dir}")
        return

    from .app import run_window

    run_window(model_dir, args.camera, args.video, fast=args.fast, vlm_port=args.ollama_port)


if __name__ == "__main__":
    main()
