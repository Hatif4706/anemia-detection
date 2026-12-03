"""Augmentasi ala webcam untuk model program deteksi (config: augmentation.webcam).

Foto dataset adalah foto makro smartphone 12 MP dengan cahaya terkontrol, sedangkan webcam laptop
menghasilkan foto beresolusi rendah, sedikit buram, ber-noise, terkompresi, dengan white balance dan
saturasi yang berbeda. Fungsi ini meniru penurunan kualitas tersebut tanpa mengubah ukuran citra,
sehingga label kotak YOLO dan mask U-Net tetap sejajar. Tidak dipakai pada alur skripsi (webcam: false).
"""
import cv2
import numpy as np


def webcam_enabled(cfg) -> bool:
    return bool((cfg.get("augmentation") or {}).get("webcam", False))


def webcam_degrade(img: np.ndarray, rng: np.random.Generator, long_side=(320, 900), color: float = 1.0) -> np.ndarray:
    """img BGR uint8 -> BGR uint8 berukuran sama.

    long_side: rentang sisi terpanjang (piksel) saat citra diperkecil, meniru resolusi webcam.
    color: kekuatan geseran warna (1.0 penuh untuk YOLO/U-Net; lebih kecil untuk classifier
           karena warna konjungtiva adalah sinyal kepucatan yang harus tetap terbaca).
    """
    h, w = img.shape[:2]
    s = min(1.0, rng.uniform(*long_side) / max(h, w))
    out = img
    if s < 1.0:
        small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.5))
    f = out.astype(np.float32)
    f *= 1 + color * rng.uniform(-0.12, 0.12, 3)  # white balance per kanal B, G, R
    gray = f.mean(2, keepdims=True)
    f = gray + (f - gray) * (1 + color * rng.uniform(-0.4, 0.1))  # webcam cenderung kurang saturasi
    f = (f - 128) * rng.uniform(0.85, 1.15) + 128 + rng.uniform(-20, 20)  # kontras dan kecerahan
    f += rng.normal(0, rng.uniform(0, 6), f.shape)  # noise sensor
    out = np.clip(f, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 91))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


if __name__ == "__main__":  # self-check: ukuran, tipe, dan reprodusibilitas
    rng = np.random.default_rng(0)
    img = (np.random.default_rng(1).random((400, 300, 3)) * 255).astype(np.uint8)
    a = webcam_degrade(img, np.random.default_rng(5))
    b = webcam_degrade(img, np.random.default_rng(5))
    assert a.shape == img.shape and a.dtype == np.uint8 and np.array_equal(a, b)
    assert webcam_degrade(img, rng, long_side=(50, 60), color=0.3).shape == img.shape
    assert not webcam_enabled({}) and webcam_enabled({"augmentation": {"webcam": True}})
    print("webcam_aug ok")
