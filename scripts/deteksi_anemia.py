"""Program deteksi anemia mandiri lewat terminal (menu interaktif).

    python scripts/deteksi_anemia.py                     # lokal (butuh .venv dan bobot di models/)
    %run scripts/deteksi_anemia.py --out <folder Drive>  # di Google Colab (notebooks/deteksi_colab.ipynb)

Menu: [1] kamera, [2] file foto, [3] folder, [4] riwayat, [5] pengaturan, [0] keluar.
Hasil (citra beranotasi + riwayat.csv) disimpan di --out (bawaan hasil_deteksi/). Hanya untuk penelitian,
bukan diagnosis. Di Colab, kamera diambil lewat browser dan gambar ditampilkan di bawah sel.
"""
import argparse
import csv
import json
import sys
from base64 import b64decode
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.inference.detector import PIPELINES, AnemiaDetector, overlay  # noqa: E402
from src.utils import read_image, write_image  # noqa: E402

IN_COLAB = "google.colab" in sys.modules
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=str(ROOT / "hasil_deteksi"), help="folder hasil (di Colab: folder Google Drive)")
OUT = Path(_ap.parse_known_args()[0].out)
SETTINGS = OUT / "pengaturan.json"
HISTORY = OUT / "riwayat.csv"

# Potret dari webcam lewat browser (Colab tidak punya akses langsung ke kamera laptop).
JS_CAMERA = """
async function takePhoto() {
  const div = document.createElement('div');
  const btn = document.createElement('button');
  btn.textContent = 'Potret';
  const video = document.createElement('video');
  video.style.display = 'block';
  const stream = await navigator.mediaDevices.getUserMedia({video: true});
  document.body.appendChild(div); div.appendChild(video); div.appendChild(btn);
  video.srcObject = stream; await video.play();
  google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
  await new Promise((resolve) => btn.onclick = resolve);
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  stream.getVideoTracks()[0].stop(); div.remove();
  return canvas.toDataURL('image/jpeg', 0.95);
}
"""


def show(img):
    if IN_COLAB:
        from google.colab.patches import cv2_imshow
        cv2_imshow(img)
    else:
        cv2.imshow("Hasil - tekan tombol apa saja", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def rel(p):
    return str(p.relative_to(OUT)) if p.is_relative_to(OUT) else str(p)
FIELDS = ["waktu", "sumber", "pipeline", "hasil", "prob_anemia", "latensi_ms", "file_hasil"]
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT = {"pipeline": "p1", "kamera": 0, "ambang": 0.5}


def load_settings():
    try:
        return {**DEFAULT, **json.loads(SETTINGS.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return dict(DEFAULT)


def save_settings(s):
    OUT.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")


class App:
    def __init__(self):
        self.s = load_settings()
        self.det = None

    def detector(self):
        if self.det is None or self.det.key != self.s["pipeline"] or self.det.threshold != self.s["ambang"]:
            print(f"Memuat {PIPELINES[self.s['pipeline']][0]} ...")
            self.det = AnemiaDetector(self.s["pipeline"], self.s["ambang"])
        return self.det

    def run_one(self, img, source):
        det = self.detector()
        r = det.predict(img)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out = OUT / "citra" / f"{stamp}_{det.key}.png"
        write_image(out, overlay(img, r))
        p = r["prob_anemia"]
        new = not HISTORY.exists()
        with open(HISTORY, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            w.writerow({"waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "sumber": source,
                        "pipeline": det.key, "hasil": r["label"], "prob_anemia": "" if p is None else f"{p:.4f}",
                        "latensi_ms": f"{r['total_ms']:.0f}", "file_hasil": rel(out)})
        detail = f"peluang anemia {p:.2f}" if p is not None else f"gagal di tahap {r['stage_failed']}"
        print(f"  {Path(source).name}: {r['label']} ({detail}), {r['total_ms']:.0f} ms -> {rel(out)}")
        if det.note:
            print(f"  Catatan: {det.note}")
        return r, out

    def camera(self):
        if IN_COLAB:
            from google.colab.output import eval_js
            from IPython.display import Javascript, display
            print("Izinkan akses kamera di browser. Tarik kelopak bawah, lalu klik tombol Potret.")
            display(Javascript(JS_CAMERA))
            try:
                data = b64decode(eval_js("takePhoto()").split(",")[1])
            except Exception as e:  # izin kamera ditolak atau kamera dipakai aplikasi lain: kembali ke menu
                print(f"Kamera tidak bisa dibuka ({e}).\n"
                      "Klik ikon kamera/gembok di address bar, pilih Izinkan untuk colab.research.google.com, "
                      "pastikan Windows Settings > Privacy > Camera mengizinkan browser, lalu pilih [1] lagi. "
                      "Atau pakai [2] untuk unggah foto.")
                return
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            raw = OUT / "foto_kamera" / f"{datetime.now():%Y%m%d_%H%M%S}.png"
            write_image(raw, frame)
            _, out = self.run_one(frame, rel(raw))
            show(read_image(out))
            return
        cap = cv2.VideoCapture(self.s["kamera"], cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(f"Kamera {self.s['kamera']} tidak bisa dibuka. Ganti nomor kamera di menu Pengaturan.")
            return
        print("Jendela kamera terbuka. Tarik kelopak bawah, lalu tekan SPASI untuk memotret, ESC untuk batal.")
        frame = None
        while True:
            ok, f = cap.read()
            if not ok:
                print("Gagal membaca frame dari kamera.")
                break
            cv2.imshow("Kamera - SPASI potret, ESC batal", f)
            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                break
            if k == 32:
                frame = f
                break
        cap.release()
        cv2.destroyAllWindows()
        if frame is None:
            return
        raw = OUT / "foto_kamera" / f"{datetime.now():%Y%m%d_%H%M%S}.png"
        write_image(raw, frame)
        _, out = self.run_one(frame, rel(raw))
        show(read_image(out))

    def file(self):
        hint = " [Enter = unggah dari laptop]" if IN_COLAB else ""
        v = input(f"Path foto{hint}: ").strip().strip('"')
        if not v and IN_COLAB:
            from google.colab import files
            for name, data in files.upload().items():  # file unggahan hanya di memori, tidak disimpan
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    print(f"  {name}: bukan file gambar.")
                    continue
                _, out = self.run_one(img, name)
                show(read_image(out))
            return
        p = Path(v)
        if not p.is_file():
            print("File tidak ditemukan.")
            return
        _, out = self.run_one(read_image(p), str(p))
        if IN_COLAB:
            show(read_image(out))

    def folder(self):
        d = Path(input("Path folder: ").strip().strip('"'))
        files = sorted(f for f in d.rglob("*") if f.suffix.lower() in EXT) if d.is_dir() else []
        if not files:
            print("Tidak ada foto (.jpg/.jpeg/.png/.bmp) di folder itu.")
            return
        print(f"{len(files)} foto ditemukan.")
        count = {}
        for f in files:
            try:
                r, _ = self.run_one(read_image(f), str(f))
                count[r["label"]] = count.get(r["label"], 0) + 1
            except Exception as e:  # satu file rusak tidak menghentikan seluruh folder
                print(f"  {f.name}: gagal ({e})")
        print("Ringkasan:", ", ".join(f"{k} {v}" for k, v in count.items()))

    def history(self):
        if not HISTORY.exists():
            print("Belum ada riwayat.")
            return
        rows = list(csv.DictReader(open(HISTORY, encoding="utf-8")))
        print(f"{len(rows)} deteksi tersimpan. 15 terakhir:")
        for r in rows[-15:]:
            print(f"  {r['waktu']}  {r['pipeline']:4s} {r['hasil']:19s} {r['prob_anemia']:>6s}  {Path(r['sumber']).name}")

    def settings(self):
        print(f"Pipeline sekarang: {self.s['pipeline']} | kamera: {self.s['kamera']} | ambang: {self.s['ambang']}")
        for k, (name, _) in PIPELINES.items():
            print(f"  {k:4s} {name}")
        v = input("Pipeline [Enter = tetap]: ").strip().lower()
        if v in PIPELINES:
            self.s["pipeline"] = v
        v = input("Nomor kamera [Enter = tetap]: ").strip()
        if v.isdigit():
            self.s["kamera"] = int(v)
        v = input("Ambang keputusan 0-1 [Enter = tetap]: ").strip().replace(",", ".")
        try:
            if v and 0 < float(v) < 1:
                self.s["ambang"] = float(v)
        except ValueError:
            print("Ambang tidak valid, tidak diubah.")
        save_settings(self.s)
        print("Tersimpan.")

    def loop(self):
        OUT.mkdir(parents=True, exist_ok=True)
        menu = {"1": self.camera, "2": self.file, "3": self.folder, "4": self.history, "5": self.settings}
        while True:
            print("\n=== DETEKSI ANEMIA (konjungtiva palpebral) ===")
            print(f"Pipeline: {PIPELINES[self.s['pipeline']][0]} | ambang {self.s['ambang']}")
            print("[1] Kamera  [2] File foto  [3] Folder  [4] Riwayat  [5] Pengaturan  [0] Keluar")
            c = input("Pilih: ").strip()
            if c == "0":
                break
            if c not in menu:
                continue
            try:
                menu[c]()
            except FileNotFoundError as e:
                print(e)
            except KeyboardInterrupt:
                print("\nDibatalkan.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):  # stdout notebook Colab tidak punya reconfigure
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Hasil program ini untuk penelitian, bukan diagnosis medis. Pastikan dengan tes Hb.")
    try:
        App().loop()
    except (KeyboardInterrupt, EOFError):
        pass
