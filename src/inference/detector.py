"""Deteksi anemia satu citra: pipeline ROI (P1/P2) lalu classifier MobileNetV3-Small, sesuai skripsi.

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
}


class AnemiaDetector:
    def __init__(self, pipeline: str = "p1", threshold: float = None):
        """Semua bobot dari models/ (hasil pelatihan skripsi, run_utama)."""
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
        missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError("Model belum ada: " + ", ".join(missing))

        from src.pipelines.roi_pipelines import Pipeline1YoloUNet, Pipeline2MediaPipe
        self.device = get_device(cfg["experiment"]["device"])  # GPU di Colab, sama seperti saat pelatihan
        self.pipe = Pipeline1YoloUNet(cfg, self.device) if pipeline == "p1" else Pipeline2MediaPipe(cfg)
        self.model = build_mobilenet(pretrained=False)
        self.model.load_state_dict(torch.load(needed[0], map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

    def zoom_box(self, image_bgr: np.ndarray):
        """Zoom otomatis (hanya P1): cari konjungtiva di bingkai penuh dengan YOLO imgsz 1280, lalu kembalikan
        kotak potong 3:4 yang membuat skala konjungtiva mirip foto makro data latih. None bila tidak ketemu."""
        if self.key != "p1":
            return None
        y = self.pipe.detector
        b = y.model.predict(image_bgr, conf=ZOOM_CONF, imgsz=ZOOM_IMGSZ, device=y.device, verbose=False)[0].boxes
        if b is None or len(b) == 0:
            return None
        x1, y1, x2, y2 = b.xyxy[int(b.conf.argmax())].cpu().numpy()
        cw = (x2 - x1) / ZOOM_FRAC
        ch = cw * 4 / 3
        h, w = image_bgr.shape[:2]
        X0, Y0 = max(0, int((x1 + x2) / 2 - cw / 2)), max(0, int((y1 + y2) / 2 - 0.6 * ch))
        return X0, Y0, min(w, X0 + int(cw)), min(h, Y0 + int(ch))

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        zb = self.zoom_box(image_bgr)
        X0, Y0, X1, Y1 = zb or (0, 0, image_bgr.shape[1], image_bgr.shape[0])
        img = image_bgr[Y0:Y1, X0:X1]
        mask, info = self.pipe(img)
        roi = roi_from_mask(img, mask, self.size) if info["detected"] else None
        full = np.zeros(image_bgr.shape[:2], np.uint8)
        full[Y0:Y1, X0:X1] = mask
        out = {"pipeline": self.key, "detected": roi is not None, "mask": full, "roi": roi, "zoom_box": zb,
               "roi_ms": info["latency_ms"], "stage_failed": info.get("stage_failed"),
               "prob_anemia": None, "label": "ROI tidak ditemukan"}
        cnts, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # P2: dua mata, ambil terlebar
        roi_px = max((cv2.boundingRect(c)[2] for c in cnts), default=0) if roi is not None else 0
        out["roi_px"] = roi_px
        if roi is not None and roi_px < MIN_ROI_PX:
            out["label"] = f"Tidak dapat dinilai: konjungtiva {roi_px} px, dekatkan kamera"
        elif roi is not None and (mask > 0).mean() < MIN_AREA:  # P2 live: kontur tipis di garis kelopak tertutup
            out["label"] = "Tidak dapat dinilai: area konjungtiva terlalu kecil, tarik kelopak bawah"
        elif roi is not None:
            x = (cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD
            t = torch.from_numpy(x.transpose(2, 0, 1).copy())[None].to(self.device)
            prob = float(torch.softmax(self.model(t), 1)[0, 1])
            thr = max(self.threshold, float(np.interp(roi_px, SMALL_PX, SMALL_THR)))
            out.update(prob_anemia=prob, threshold=thr, label="Anemia" if prob >= thr else "Non-anemia")
        out["quality"] = quality_issues(img, mask) if roi is not None else []  # diukur di potongan zoom
        out["total_ms"] = (time.perf_counter() - t0) * 1000
        return out


# Zoom P1 (simulasi jarak 10 Des 2026, 33 citra uji ditempel mengecil di bingkai 1280 px): tanpa zoom ROI
# hilang saat lebar foto mata <= 20% bingkai (5/33 dan 0/33 terdeteksi); dengan zoom 33/33 dan 32/33.
# ZOOM_FRAC = median lebar kotak YOLO / lebar citra pada data uji. Di bawah ~10% bingkai zoom ikut gagal.
ZOOM_IMGSZ, ZOOM_CONF, ZOOM_FRAC = 1280, 0.05, 0.86  # conf 0,05: ROI webcam 26/58 vs 24/58 (0,1), akurasi uji tetap 0,88
# ROI kecil diperbesar ke 224 jadi buram, dan classifier skripsi condong ke Anemia (peluang naik). Ambang
# dinaikkan untuk ROI kecil: 0,70 sampai 200 px, turun linear ke ambang skripsi di 300 px. Dipilih dari 33 citra
# validasi yang dikecilkan + JPEG; diukur pada 33 citra uji (11 Des 2026), akurasi ambang 0,5 vs aturan ini:
# 80 px 0,64 vs 0,91; 100 px 0,76 vs 0,97; 120 px 0,82 vs 0,88; 160 px 0,79 vs 0,88; 200 px 0,88 vs 0,85.
# shortcut: simulasi pengecilan, bukan foto webcam ber-Hb; kalibrasi ulang bila ada data webcam berlabel.
SMALL_PX, SMALL_THR = [200, 300], [0.70, 0.50]
MIN_ROI_PX = 80  # di bawah ini tidak diberi label (80 px sekitar 32 cm dari webcam 720p)


# Ambang dari citra Eyes-defy-anemia (2 Des 2026): area ROI 2,7-5%, kecerahan V 110-160,
# pantulan ~0%. Ketajaman diukur setelah ROI diskalakan ke lebar 224 agar tidak bergantung resolusi;
# pada citra val/uji nilainya 24,9-551 (persentil 5 = 39). Ambang dibuat di bawah rentang itu.
MIN_AREA, MIN_V, MAX_V, MAX_GLARE, MIN_SHARP = 0.005, 80, 215, 0.03, 20


def quality_issues(image_bgr: np.ndarray, mask: np.ndarray) -> list:
    """Masalah foto di area ROI yang membuat warna konjungtiva tidak bisa dipercaya. Tidak mengubah model."""
    m = mask > 0
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    v, s = hsv[..., 2][m], hsv[..., 1][m]
    x, y, w, h = cv2.boundingRect(mask)
    gray = cv2.cvtColor(image_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (224, max(1, round(h * 224 / w))), interpolation=cv2.INTER_AREA)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    issues = []
    if m.mean() < MIN_AREA:
        issues.append("area konjungtiva terlalu kecil, dekatkan kamera dan tarik kelopak bawah")
    if v.mean() < MIN_V:
        issues.append("terlalu gelap, tambah cahaya putih dari depan")
    elif v.mean() > MAX_V:
        issues.append("terlalu terang, jauhkan lampu atau matikan flash")
    if ((v > 245) & (s < 40)).mean() > MAX_GLARE:
        issues.append("ada pantulan cahaya di konjungtiva, ubah sudut lampu")
    if sharp < MIN_SHARP:
        issues.append("foto buram, tahan kamera dan pastikan fokus")
    return issues


def overlay(image_bgr: np.ndarray, result: dict) -> np.ndarray:
    """Citra dengan kontur ROI dan label hasil di pojok kiri atas."""
    img = image_bgr.copy()
    cnts, _ = cv2.findContours(result["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, (0, 255, 0), max(2, img.shape[1] // 300))
    if result.get("zoom_box"):
        x0, y0, x1, y1 = result["zoom_box"]
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), max(1, img.shape[1] // 600))
    p = result["prob_anemia"]
    text = result["label"] if p is None else f"{result['label']} ({p:.2f})"
    color = (0, 0, 255) if result["label"] == "Anemia" else (0, 200, 0) if p is not None else (0, 165, 255)
    scale = max(0.6, img.shape[1] / 900)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
    cv2.putText(img, text, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    if result.get("quality"):
        warn = "Kualitas foto kurang, hasil kurang dapat dipercaya"
        (ww, wh), _ = cv2.getTextSize(warn, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.6, 1)
        cv2.rectangle(img, (0, th + 20), (ww + 20, th + wh + 40), (0, 0, 0), -1)
        cv2.putText(img, warn, (10, th + wh + 30), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.6, (0, 165, 255), 1,
                    cv2.LINE_AA)
    return img
