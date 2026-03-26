from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppocr_native import (
    DEFAULT_HF_REPO_ID,
    DEFAULT_HF_REVISION,
    OCRPipeline,
    ensure_preset_assets,
    load_detection_model,
    load_recognition_model,
)

DEFAULT_WEIGHTS_DIR = ROOT / "weights"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run native PyTorch OCR on an input image and return text.")
    parser.add_argument("--image", type=Path, required=True, help="Input image path.")
    parser.add_argument("--preset", choices=["mobile", "server"], default="server", help="Model preset to use.")
    parser.add_argument("--det-weights", type=Path, default=None, help="Optional detection weights override.")
    parser.add_argument("--rec-weights", type=Path, default=None, help="Optional recognition weights override.")
    parser.add_argument("--dict-path", type=Path, default=None, help="Optional dictionary override.")
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR, help="Local weights directory.")
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID, help="Hugging Face repository id for assets.")
    parser.add_argument("--revision", default=DEFAULT_HF_REVISION, help="Repository revision to download from.")
    parser.add_argument("--raw-text", action="store_true", help="Print raw text before post-processing.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output text file.")
    parser.add_argument("--json-output", type=Path, default=None, help="Optional full OCR JSON output path.")
    return parser.parse_args()


def resolve_device() -> str:
    # Prefer the active PyTorch accelerator when available, then fall back safely.
    if hasattr(torch, "accelerator"):
        try:
            accelerator = torch.accelerator.current_accelerator()
            if accelerator is not None:
                return str(accelerator)
        except Exception:
            pass
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def validate_paths(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required file(s):\n" + "\n".join(missing))


def main() -> None:
    args = parse_args()
    assets = ensure_preset_assets(
        weights_dir=args.weights_dir,
        preset=args.preset,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    det_weights = args.det_weights or assets.det_weights
    rec_weights = args.rec_weights or assets.rec_weights
    dict_path = args.dict_path or assets.dict_path
    validate_paths([args.image, det_weights, rec_weights, dict_path])

    device = resolve_device()
    det_model = load_detection_model(det_weights, device=device)
    rec_model = load_recognition_model(rec_weights, device=device)
    pipeline = OCRPipeline(
        det_model,
        rec_model,
        character_dict_path=dict_path,
        device=device,
        rec_dynamic_width=True,
        postprocess_text=not args.raw_text,
    )

    result = pipeline.predict(args.image)
    text = result["raw_full_text"] if args.raw_text else result["full_text"]
    print(text)

    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")

    if args.json_output is not None:
        payload = {key: value for key, value in result.items() if key != "visualization"}
        args.json_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
