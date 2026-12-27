"""Optional, CPU-only evidence for visibly separate, upright pairs.

Read the installed YOLOX and DWPose weights only. Failure to detect a joint
does not mean it is missing. This module cannot establish a total limb count.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from math import dist, isfinite

from PIL import Image

from .config import SD_WEBUI_DIR


def upright_chains(people: list, width: int, height: int) -> list | None:
    """Accept two separated groups of hip/knee/ankle chains in COCO order."""
    if len(people) != 2 or any(len(p) != 6 for p in people):
        return None
    for person in people:
        for x, y, score in person:
            if not (0 <= x < width and 0 <= y < height and isfinite(score) and score >= 0.55):
                return None
        for left, right in zip(person[::2], person[1::2]):
            if dist(left[:2], right[:2]) < height * 0.025:
                return None
        for side in (0, 1):
            hip, knee, ankle = person[side::2]
            if min(knee[1] - hip[1], ankle[1] - knee[1]) < height * 0.06:
                return None
    left, right = sorted(people, key=lambda p: p[0][0])
    if max(pt[0] for pt in left) + width * 0.04 >= min(pt[0] for pt in right):
        return None
    return [left, right]


def _infer(rgb, folder: Path) -> list:
    import cv2
    import numpy as np
    import onnxruntime as ort

    def predict(filename, tensor):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        model = ort.InferenceSession(str(folder / filename), sess_options=options, providers=["CPUExecutionProvider"])
        return model.run(None, {model.get_inputs()[0].name: np.ascontiguousarray(tensor, dtype=np.float32)})

    # YOLOX outputs centers as offsets in three stride grids.
    h, w = rgb.shape[:2]
    scale = 640 / max(h, w)
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    frame = np.full((640, 640, 3), 114, dtype=np.uint8)
    frame[:sh, :sw] = cv2.resize(rgb, (sw, sh))
    raw = predict("yolox_l.onnx", frame.transpose(2, 0, 1)[None])[0][0]
    scores = raw[:, 4] * raw[:, 5]
    grid = np.concatenate([np.indices((640 // s, 640 // s))[::-1].reshape(2, -1).T for s in (8, 16, 32)])
    strides = np.repeat([8, 16, 32], [6400, 1600, 400])[:, None] / scale
    sizes = np.exp(raw[:, 2:4]) * strides
    boxes = np.column_stack(((raw[:, :2] + grid) * strides - sizes / 2, sizes))
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.30, 0.45)
    if len(keep) != 2:
        return []

    # Map both people to the DWPose input aspect, then invert the two crops.
    crops, transforms = [], []
    for idx in np.asarray(keep).ravel():
        x, y, bw, bh = boxes[idx]
        ratio = 1.25 * max(bw / 288, bh / 384)
        origin = np.array([x + bw / 2, y + bh / 2]) - np.array([144, 192]) * ratio
        transform = np.array([[ratio, 0, origin[0]], [0, ratio, origin[1]]])
        crops.append(cv2.warpAffine(rgb, transform, (288, 384), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
        transforms.append((origin, ratio))
    normalized = (np.stack(crops) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    sx, sy = predict("dw-ll_ucoco_384.onnx", normalized.transpose(0, 3, 1, 2))
    centers = np.stack([sx.argmax(-1), sy.argmax(-1)], axis=-1) / 2
    confidence = np.minimum(sx.max(-1), sy.max(-1))
    return [
        np.column_stack((centers[i, 11:17] * ratio + origin, confidence[i, 11:17])).round(3).tolist()
        for i, (origin, ratio) in enumerate(transforms)
    ]


def detect_upright_pair(image_bytes: bytes) -> list | None:
    folder = SD_WEBUI_DIR / "models" / "ControlNetPreprocessor" / "openpose"
    if not all((folder / f).is_file() for f in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx")):
        return None
    try:
        import numpy as np
        with Image.open(io.BytesIO(image_bytes)) as im:
            im.thumbnail((1024, 1024))
            rgb = np.asarray(im.convert("RGB"))
            return upright_chains(_infer(rgb, folder), *im.size)
    except ImportError:
        return None
    except Exception:
        # Optional ONNX providers and model versions vary by installation.
        logging.getLogger(__name__).warning("無法取得 DWPose 腿部關節佐證", exc_info=True)
        return None
