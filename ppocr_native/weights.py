from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

DEFAULT_HF_REPO_ID = "johaness14/PP-OCR-PyTorch"
DEFAULT_HF_REVISION = "main"

_SHARED_FILES = (Path("ppocrv5_dict.txt"),)
_PRESET_FILES = {
    "mobile": (
        Path("mobile/PP-OCRv5_mobile_det_native.pth"),
        Path("mobile/PP-OCRv5_mobile_rec_native.pth"),
        Path("mobile/config - mobile_det.json"),
        Path("mobile/config - mobile_rec.json"),
        Path("mobile/inference - mobile_det.yml"),
        Path("mobile/inference - mobile_rec.yml"),
        Path("mobile/preprocessor_config - mobile_det.json"),
        Path("mobile/preprocessor_config - mobile_rec.json"),
    ),
    "server": (
        Path("server/PP-OCRv5_server_det_native.pth"),
        Path("server/PP-OCRv5_server_rec_native.pth"),
        Path("server/config - server_det.json"),
        Path("server/config - server_rec.json"),
        Path("server/inference - server_det.yml"),
        Path("server/inference - server_rec.yml"),
        Path("server/preprocessor_config - server_det.json"),
        Path("server/preprocessor_config - server_rec.json"),
    ),
}
_PRESET_WEIGHT_FILES = {
    "mobile": {
        "det": Path("mobile/PP-OCRv5_mobile_det_native.pth"),
        "rec": Path("mobile/PP-OCRv5_mobile_rec_native.pth"),
    },
    "server": {
        "det": Path("server/PP-OCRv5_server_det_native.pth"),
        "rec": Path("server/PP-OCRv5_server_rec_native.pth"),
    },
}


@dataclass(frozen=True)
class PresetAssetPaths:
    preset: str
    weights_dir: Path
    det_weights: Path
    rec_weights: Path
    dict_path: Path
    files: tuple[Path, ...]


def _validate_preset(preset: str) -> str:
    normalized = preset.lower()
    if normalized not in _PRESET_FILES:
        raise ValueError(f"Unsupported preset: {preset}")
    return normalized


def get_preset_asset_paths(weights_dir: str | Path, preset: str) -> PresetAssetPaths:
    preset = _validate_preset(preset)
    weights_dir = Path(weights_dir)
    files = tuple(weights_dir / rel_path for rel_path in (_SHARED_FILES + _PRESET_FILES[preset]))
    return PresetAssetPaths(
        preset=preset,
        weights_dir=weights_dir,
        det_weights=weights_dir / _PRESET_WEIGHT_FILES[preset]["det"],
        rec_weights=weights_dir / _PRESET_WEIGHT_FILES[preset]["rec"],
        dict_path=weights_dir / _SHARED_FILES[0],
        files=files,
    )


def _build_resolve_url(repo_id: str, revision: str, repo_path: Path) -> str:
    quoted = quote(repo_path.as_posix(), safe="/")
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{quoted}"


def _iter_remote_candidates(relative_path: Path) -> Iterable[Path]:
    # Support both repo layouts: assets at repo root or nested under weights/.
    yield Path("weights") / relative_path
    yield relative_path


def _download_file(local_path: Path, repo_id: str, revision: str, relative_path: Path) -> None:
    last_error: Exception | None = None
    for candidate in _iter_remote_candidates(relative_path):
        request = Request(
            _build_resolve_url(repo_id, revision, candidate),
            headers={"User-Agent": "ppocr-native-pytorch"},
        )
        try:
            with urlopen(request, timeout=60) as response:
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_bytes(response.read())
                return
        except HTTPError as exc:
            last_error = exc
            if exc.code == 404:
                continue
            raise
        except URLError as exc:
            last_error = exc
            raise RuntimeError(f"Failed to download {relative_path} from Hugging Face: {exc}") from exc
    raise FileNotFoundError(
        f"Unable to locate remote asset for {relative_path} in Hugging Face repo {repo_id}@{revision}."
    ) from last_error


def ensure_preset_assets(
    weights_dir: str | Path,
    preset: str,
    repo_id: str = DEFAULT_HF_REPO_ID,
    revision: str = DEFAULT_HF_REVISION,
) -> PresetAssetPaths:
    asset_paths = get_preset_asset_paths(weights_dir=weights_dir, preset=preset)
    asset_paths.weights_dir.mkdir(parents=True, exist_ok=True)
    for local_path in asset_paths.files:
        if local_path.exists():
            continue
        relative_path = local_path.relative_to(asset_paths.weights_dir)
        _download_file(local_path=local_path, repo_id=repo_id, revision=revision, relative_path=relative_path)
    return asset_paths
