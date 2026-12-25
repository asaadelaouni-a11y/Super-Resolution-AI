from __future__ import annotations

import importlib.util
import sys
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import cv2
import numpy as np
from PIL import Image


MODEL_URLS = {
    2: (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.2.1/RealESRGAN_x2plus.pth"
    ),
    4: (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.1.0/RealESRGAN_x4plus.pth"
    ),
}


def _download_model(scale: int) -> Path:
    cache_dir = Path.home() / ".cache" / "genai-image-super-resolution"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / f"RealESRGAN_x{scale}plus.pth"
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=cache_dir, suffix=".download", delete=False) as tmp:
            temporary_path = Path(tmp.name)
            with urllib.request.urlopen(MODEL_URLS[scale], timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    tmp.write(chunk)
        temporary_path.replace(model_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return model_path


def create_upsampler(scale: int, tile: int) -> Any:
    if scale not in MODEL_URLS:
        raise ValueError(f"Facteur d’agrandissement non pris en charge : {scale}")
    if importlib.util.find_spec("realesrgan") is None:
        raise RuntimeError(
            "Real-ESRGAN n’est pas installé. Installez les dépendances du projet "
            "avec « pip install -r requirements.txt »."
        )

    import torch
    import torchvision.transforms.functional as transforms_functional

    # BasicSR 1.4.2 imports this module name, removed by newer torchvision releases.
    sys.modules.setdefault(
        "torchvision.transforms.functional_tensor", transforms_functional
    )

    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    if scale == 2:
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=2,
        )
    else:
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=4,
        )

    return RealESRGANer(
        scale=scale,
        model_path=str(_download_model(scale)),
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=torch.cuda.is_available(),
    )


def enhance_image(image: Image.Image, upsampler: Any) -> Image.Image:
    rgb_image = np.asarray(image.convert("RGB"))
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    enhanced_bgr, _ = upsampler.enhance(bgr_image, outscale=upsampler.scale)
    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(enhanced_rgb)
