"""Deteksi anemia satu citra: pipeline ROI (P1/P2/P2b) lalu classifier MobileNetV3-Small.

Memakai ulang kelas pipeline dari src.pipelines dan arsitektur classifier dari scripts/train_classifier.py,
dengan prapemrosesan yang sama seperti saat pelatihan (ROI letterbox 224, warna asli, normalisasi ImageNet).
Hasil hanya untuk penelitian, bukan alat diagnosis.
"""
import time

import cv2
import numpy as np
import torch

from scripts.train_classifier import MEAN, STD, build_mobilenet
from src.utils import ROOT, get_device, load_config, roi_from_mask

PIPELINES = {
    "p1": ("Pipeline 1 (YOLOv8n + U-Net)", "mobilenetv3_p1_yolo_unet.pt"),
    "p2": ("Pipeline 2 (MediaPipe Face Mesh)", "mobilenetv3_gt.pt"),  # P2 tidak punya classifier sendiri
    "p2b": ("Pipeline 2b (MediaPipe MagicTouch)", "mobilenetv3_p2b_mediapipe_magictouch.pt"),
}


class AnemiaDetector:
    def __init__(self, pipeline: str = "p1", threshold: float = None):
        if pipeline not in PIPELINES:
            raise ValueError(f"pipeline harus salah satu dari {list(PIPELINES)}")
        cfg = load_config()
        self.key, (self.name, clf_file) = pipeline, PIPELINES[pipeline]
        self.threshold = cfg["classifier"]["decision_threshold"] if threshold is None else threshold
        self.size = cfg["classifier"]["input_size"]
        self.note = "classifier ROI mask ahli (P2 tidak punya classifier sendiri)" if pipeline == "p2" else ""

        needed = [ROOT / "models" / clf_file]
        if pipeline == "p1":
            needed += [ROOT / cfg["yolo_detector"]["weights_out"], ROOT / cfg["unet_segmenter"]["weights_out"]]
        else:
            needed += [ROOT / cfg["mediapipe"]["model_asset_path"]]
            if pipeline == "p2b":
                needed.append(ROOT / cfg["mediapipe"]["magic_touch_path"])
        missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError("Model belum ada: " + ", ".join(missing))

        from src.pipelines.roi_pipelines import Pipeline1YoloUNet, Pipeline2bMagicTouch, Pipeline2MediaPipe
        self.device = get_device(cfg["experiment"]["device"])  # GPU di Colab, sama seperti saat pelatihan
        self.pipe = {"p1": lambda: Pipeline1YoloUNet(cfg, self.device), "p2": lambda: Pipeline2MediaPipe(cfg),
                     "p2b": lambda: Pipeline2bMagicTouch(cfg)}[pipeline]()
        self.model = build_mobilenet(pretrained=False)
        self.model.load_state_dict(torch.load(needed[0], map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        mask, info = self.pipe(image_bgr)
        roi = roi_from_mask(image_bgr, mask, self.size) if info["detected"] else None
        out = {"pipeline": self.key, "detected": roi is not None, "mask": mask, "roi": roi,
               "roi_ms": info["latency_ms"], "stage_failed": info.get("stage_failed"),
               "prob_anemia": None, "label": "ROI tidak ditemukan"}
        if roi is not None:
            x = (cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD
            t = torch.from_numpy(x.transpose(2, 0, 1).copy())[None].to(self.device)
            prob = float(torch.softmax(self.model(t), 1)[0, 1])
            out.update(prob_anemia=prob, label="Anemia" if prob >= self.threshold else "Non-anemia")
        out["total_ms"] = (time.perf_counter() - t0) * 1000
        return out


def overlay(image_bgr: np.ndarray, result: dict) -> np.ndarray:
    """Citra dengan kontur ROI dan label hasil di pojok kiri atas."""
    img = image_bgr.copy()
    cnts, _ = cv2.findContours(result["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, (0, 255, 0), max(2, img.shape[1] // 300))
    p = result["prob_anemia"]
    text = result["label"] if p is None else f"{result['label']} ({p:.2f})"
    color = (0, 0, 255) if result["label"] == "Anemia" else (0, 200, 0) if p is not None else (0, 165, 255)
    scale = max(0.6, img.shape[1] / 900)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
    cv2.putText(img, text, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    return img
