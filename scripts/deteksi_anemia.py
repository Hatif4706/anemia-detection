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
  const box = document.createElement('div');  // kotak panduan, sama dengan guide_box() di Python
  box.style.cssText = 'position:absolute;top:5%;height:90%;aspect-ratio:3/4;left:50%;transform:translateX(-50%);border:3px solid #0f0;pointer-events:none';
  const wrap = document.createElement('div');
  wrap.style.cssText = 'position:relative;display:inline-block';
  const stream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 1920}, height: {ideal: 1080}}});
  document.body.appendChild(div); wrap.appendChild(video); wrap.appendChild(box); div.appendChild(wrap); div.appendChild(btn);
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


def guide_box(w, h):
    """Kotak portrait 3:4 di tengah frame. Citra dataset berbentuk 3:4 dengan mata memenuhi bingkai,
    jadi potret dipotong ke kotak ini agar skalanya mendekati data pelatihan."""
    bh = int(h * 0.9)
    bw = min(w, bh * 3 // 4)
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    return x0, y0, x0 + bw, y0 + bh


def crop_guide(frame):
    x0, y0, x1, y1 = guide_box(frame.shape[1], frame.shape[0])
    return frame[y0:y1, x0:x1]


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
FIELDS = ["waktu", "sumber", "pipeline", "hasil", "prob_anemia", "latensi_ms", "kualitas", "file_hasil"]
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT = {"pipeline": "p1", "kamera": 0, "ambang": 0.5, "jumlah_potret": 3, "model": "skripsi"}
# skripsi = model hasil penelitian; webcam = run Colab dengan augmentasi ala webcam (WEBCAM_AUG = True)
MODEL_DIRS = {"skripsi": "models", "webcam": "models_webcam"}
GUIDE = """Panduan foto (model dilatih dengan foto bercahaya terkontrol, jadi cahaya sangat berpengaruh):
  - Cahaya putih merata dari depan. Hindari lampu kuning dan cahaya jendela dari samping.
  - Jangan pakai flash dan hindari pantulan cahaya di konjungtiva.
  - Tarik kelopak bawah sampai konjungtiva terlihat penuh. Kamera dekat, diam, dan fokus.
  - Satu mata saja memenuhi kotak hijau, dengan kelopak bawah di separuh bawah kotak.
    Hanya isi kotak yang dianalisis, seperti foto makro pada data pelatihan.
  - Kamera HP (menu [2] File foto) biasanya lebih tajam daripada webcam laptop.
  - Hasil akhir adalah rata-rata peluang dari potret yang kualitasnya baik."""


def log_history(row):
    new = not HISTORY.exists()
    if not new and HISTORY.read_text(encoding="utf-8").split("\n", 1)[0].strip() != ",".join(FIELDS):
        HISTORY.rename(OUT / f"riwayat_lama_{datetime.now():%Y%m%d_%H%M%S}.csv")  # format kolom lama
        new = True
    with open(HISTORY, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({"waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **row})


def side_by_side(images, height=400):
    return np.hstack([cv2.resize(i, (int(i.shape[1] * height / i.shape[0]), height)) for i in images])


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
        self.det, self.loaded = None, None

    def detector(self):
        want = (self.s["pipeline"], self.s["ambang"], self.s["model"])
        if self.det is None or self.loaded != want:
            print(f"Memuat {PIPELINES[self.s['pipeline']][0]}, model {self.s['model']} ...")
            self.det = AnemiaDetector(self.s["pipeline"], self.s["ambang"], MODEL_DIRS[self.s["model"]])
            self.loaded = want
        return self.det

    def run_one(self, img, source):
        det = self.detector()
        r = det.predict(img)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out = OUT / "citra" / f"{stamp}_{det.key}.png"
        write_image(out, overlay(img, r))
        p = r["prob_anemia"]
        log_history({"sumber": source, "pipeline": det.key, "hasil": r["label"],
                     "prob_anemia": "" if p is None else f"{p:.4f}", "latensi_ms": f"{r['total_ms']:.0f}",
                     "kualitas": "; ".join(r["quality"]) or "baik", "file_hasil": rel(out)})
        detail = f"peluang anemia {p:.2f}" if p is not None else f"gagal di tahap {r['stage_failed']}"
        print(f"  {Path(source).name}: {r['label']} ({detail}), {r['total_ms']:.0f} ms -> {rel(out)}")
        for q in r["quality"]:
            print(f"    ! {q}")
        if det.note:
            print(f"  Catatan: {det.note}")
        return r, out

    def finish_shots(self, frames):
        """Klasifikasi setiap potret, lalu rata-rata peluang dari potret berkualitas baik."""
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        results, outs = [], []
        for i, frame in enumerate(frames, 1):
            raw = OUT / "foto_kamera" / f"{stamp}_{i}.png"
            write_image(raw, frame)
            r, out = self.run_one(frame, rel(raw))
            results.append(r)
            outs.append(read_image(out))
        show(side_by_side(outs))
        scored = [r for r in results if r["prob_anemia"] is not None]
        good = [r for r in scored if not r["quality"]]
        use = good or scored
        if not use:
            print("Hasil akhir: ROI tidak ditemukan di semua potret. Ulangi dengan konjungtiva terlihat penuh.")
            return
        prob = float(np.mean([r["prob_anemia"] for r in use]))
        label = "Anemia" if prob >= self.det.threshold else "Non-anemia"
        basis = f"{len(good)} potret baik" if good else f"{len(scored)} potret, SEMUA kualitasnya kurang"
        print(f"Hasil akhir: {label} (rata-rata peluang anemia {prob:.2f} dari {basis}, total {len(frames)} potret)")
        if not good:
            print("  Hasil ini kurang dapat dipercaya. Perbaiki cahaya sesuai panduan lalu ulangi.")
        log_history({"sumber": f"kamera {stamp} (rata-rata)", "pipeline": self.det.key, "hasil": label,
                     "prob_anemia": f"{prob:.4f}", "latensi_ms": "",
                     "kualitas": "baik" if good else "kurang", "file_hasil": ""})

    def camera(self):
        n = self.s["jumlah_potret"]
        print(GUIDE)
        self.detector()  # muat model sebelum memotret
        if IN_COLAB:
            from google.colab.output import eval_js
            from IPython.display import Javascript, display
            print(f"Izinkan akses kamera di browser, lalu klik tombol Potret {n} kali.")
            display(Javascript(JS_CAMERA))
            frames = []
            try:
                for i in range(n):
                    print(f"  Potret {i + 1}/{n}")
                    data = b64decode(eval_js("takePhoto()").split(",")[1])
                    frames.append(crop_guide(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)))
            except Exception as e:  # izin kamera ditolak atau kamera dipakai aplikasi lain: kembali ke menu
                print(f"Kamera tidak bisa dibuka ({e}).\n"
                      "Klik ikon kamera/gembok di address bar, pilih Izinkan untuk colab.research.google.com, "
                      "pastikan Windows Settings > Privacy > Camera mengizinkan browser, lalu pilih [1] lagi. "
                      "Atau pakai [2] untuk unggah foto.")
                return
            self.finish_shots(frames)
            return
        cap = cv2.VideoCapture(self.s["kamera"], cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(f"Kamera {self.s['kamera']} tidak bisa dibuka. Ganti nomor kamera di menu Pengaturan.")
            return
        # OpenCV membuka webcam di 640x480; minta resolusi tertinggi, driver memilih yang didukung
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        print(f"Resolusi kamera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        print(f"Jendela kamera terbuka. Tekan SPASI {n} kali untuk memotret, ESC untuk berhenti.")
        frames = []
        while len(frames) < n:
            ok, f = cap.read()
            if not ok:
                print("Gagal membaca frame dari kamera.")
                break
            view = f.copy()
            x0, y0, x1, y1 = guide_box(f.shape[1], f.shape[0])
            cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.putText(view, f"Potret {len(frames) + 1}/{n} - SPASI potret, ESC berhenti", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Kamera", view)
            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                break
            if k == 32:
                frames.append(crop_guide(f))
        cap.release()
        cv2.destroyAllWindows()
        if frames:
            self.finish_shots(frames)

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
        print(f"Pipeline sekarang: {self.s['pipeline']} | model: {self.s['model']} | kamera: {self.s['kamera']} | "
              f"potret: {self.s['jumlah_potret']} | ambang: {self.s['ambang']}")
        for k, (name, _) in PIPELINES.items():
            print(f"  {k:4s} {name}")
        v = input("Pipeline [Enter = tetap]: ").strip().lower()
        if v in PIPELINES:
            self.s["pipeline"] = v
        v = input("Model: skripsi atau webcam (folder models_webcam) [Enter = tetap]: ").strip().lower()
        if v in MODEL_DIRS:
            self.s["model"] = v
        v = input("Nomor kamera [Enter = tetap]: ").strip()
        if v.isdigit():
            self.s["kamera"] = int(v)
        v = input("Jumlah potret kamera 1-5 [Enter = tetap]: ").strip()
        if v in {"1", "2", "3", "4", "5"}:
            self.s["jumlah_potret"] = int(v)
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
