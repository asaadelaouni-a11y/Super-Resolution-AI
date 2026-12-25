from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def calculate_metrics(
    reference: np.ndarray, result: np.ndarray
) -> dict[str, float]:
    if reference.shape != result.shape:
        raise ValueError(
            "L’image de référence et le résultat doivent avoir les mêmes dimensions."
        )
    if reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("Les deux images doivent être des images RGB.")

    reference = np.asarray(reference, dtype=np.uint8)
    result = np.asarray(result, dtype=np.uint8)
    return {
        "psnr": (
            float("inf")
            if np.array_equal(reference, result)
            else float(peak_signal_noise_ratio(reference, result, data_range=255))
        ),
        "ssim": float(
            structural_similarity(
                reference, result, data_range=255, channel_axis=-1
            )
        ),
    }
