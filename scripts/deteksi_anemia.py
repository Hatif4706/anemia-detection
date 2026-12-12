"""Program deteksi anemia mandiri lewat terminal (menu interaktif).

    python scripts/deteksi_anemia.py                     # lokal (butuh .venv dan bobot di models/)
    %run scripts/deteksi_anemia.py --out <folder Drive>  # di Google Colab (notebooks/deteksi_colab.ipynb)

Menu: [1] kamera, [2] file foto, [3] folder, [4] riwayat, [5] pengaturan, [0] keluar.
Hasil (citra beranotasi + riwayat.csv) disimpan di --out (bawaan hasil_deteksi/). Alat skrining awal untuk
penelitian; hasilnya tidak dapat dipakai sebagai diagnosis (lihat DISCLAIMER). Di Colab, kamera diambil lewat browser dan gambar ditampilkan di bawah sel.
"""
import argparse
import csv
import json
import sys
import threading
import time
from base64 import b64decode
from collections import deque
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.inference.detector import MIN_ROI_PX, PIPELINES, AnemiaDetector, overlay  # noqa: E402
from src.utils import read_image, write_image  # noqa: E402

IN_COLAB = "google.colab" in sys.modules
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=str(ROOT / "hasil_deteksi"), help="folder hasil (di Colab: folder Google Drive)")
OUT = Path(_ap.parse_known_args()[0].out)
SETTINGS = OUT / "pengaturan.json"
HISTORY = OUT / "riwayat.csv"
LIVE_LOG = OUT / "log_live.csv"  # satu baris per deteksi di jendela kamera, walau tidak memotret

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
LIVE_N = 5  # jumlah deteksi terakhir yang dirata-rata di tampilan live
HOLD_S = 2.0  # hasil ber-ROI terakhir ditahan selama ini; uji goyangan: 17% frame meleset walau ROI sudah ketemu
DEFAULT = {"pipeline": "p1", "kamera": 0, "ambang": 0.5, "jumlah_potret": 3}
GUIDE = f"""Panduan foto (model dilatih dengan foto bercahaya terkontrol, jadi cahaya sangat berpengaruh):
  - Cahaya putih merata dari depan. Hindari lampu kuning dan cahaya jendela dari samping.
  - Jangan pakai flash dan hindari pantulan cahaya di konjungtiva.
  - Tarik kelopak bawah sampai konjungtiva terlihat penuh. Kamera dekat, diam, dan fokus.
  - Pipeline 1 (p1): zoom otomatis. Kamera boleh agak jauh (wajah terlihat), asal kelopak bawah ditarik
    dan kotak kuning muncul di mata.
  - Label hanya diberi bila konjungtiva minimal {MIN_ROI_PX} px lebarnya (sekitar 30 cm dari webcam 720p).
    ROI kecil membuat classifier condong ke Anemia, jadi ambang keputusan dinaikkan untuk ROI di bawah
    300 px (0,70 sampai 200 px). Makin dekat, makin tajam, makin dapat dipercaya.
  - Pipeline 2 (p2): satu mata saja memenuhi kotak hijau, dengan kelopak bawah di separuh bawah kotak.
    Hanya isi kotak yang dianalisis, seperti foto makro pada data pelatihan.
  - Jendela kamera menampilkan hasil langsung (rata-rata beberapa frame terakhir) sebelum memotret.
    Begitu kontur hijau muncul, tekan SPASI: frame ber-ROI dari 2 detik terakhir yang dipotret.
  - Kamera HP (menu [2] File foto) biasanya lebih tajam daripada webcam laptop.
  - Hasil akhir adalah rata-rata peluang dari potret yang kualitasnya baik.
Pantangan (membuat hasil tidak akurat, umumnya condong ke Anemia):
  - Konjungtiva tampak kecil di gambar karena kamera terlalu jauh atau resolusi webcam rendah. Pada uji
    pengecilan 19 citra uji Non-anemia, 6 terbaca Anemia saat lebar ROI 120 px dan 18 saat 60 px.
  - Cahaya berwarna (lampu kuning atau biru) dan white balance otomatis webcam. Warna kebiruan membuat
    15 dari 19 citra Non-anemia terbaca Anemia.
  - Foto buram (kamera atau kepala bergerak, fokus belum terkunci), terlalu gelap, atau terlalu terang.
  - Pantulan cahaya di konjungtiva.
  - Kelopak bawah tidak ditarik, mata tertutup, atau mata melirik ke bawah. Kontur bisa menempel di garis
    kelopak sehingga hasilnya tidak bermakna.
  - Filter kamera atau efek kecantikan yang mengubah warna kulit dan mata."""
DISCLAIMER = """PERHATIAN: program ini alat skrining awal untuk penelitian skripsi. Hasilnya tidak dapat dipakai sebagai
diagnosis atau vonis anemia.
  - Sistem belum divalidasi oleh tenaga medis atau ahli klinis.
  - Label Anemia/Non-anemia hanya berasal dari ambang peluang classifier (0,5, dinaikkan untuk ROI kecil).
  - Sistem hanya membedakan Anemia dan Non-anemia. Jenis dan penyebab anemia, serta penyakit lain yang dapat
    menimbulkan tanda serupa pada konjungtiva, tidak diteliti.
  - Model diuji pada 33 citra dari satu dataset (Eyes-defy-anemia) dan belum diuji pada foto webcam berlabel Hb.
Pastikan dengan pemeriksaan kadar Hb di fasilitas kesehatan."""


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


class LiveDetector:
    """Deteksi di thread terpisah agar video tidak macet. Hanya frame terbaru yang diproses;
    peluang yang ditampilkan adalah rata-rata LIVE_N deteksi terakhir yang menemukan ROI."""

    def __init__(self, det):
        self.det, self.frame, self.result = det, None, None
        self.probs = deque(maxlen=LIVE_N)
        self.hit = None  # (waktu, frame, hasil) deteksi terakhir yang memberi label
        self.session = datetime.now().strftime("%Y%m%d_%H%M%S")
        new = not LIVE_LOG.exists()
        self.log_file = open(LIVE_LOG, "a", newline="", encoding="utf-8")
        self.log = csv.writer(self.log_file)
        if new:
            self.log.writerow(["sesi", "waktu", "pipeline", "hasil", "roi_px", "prob_anemia", "ambang", "latensi_ms",
                               "kualitas"])
        self.lock, self.running = threading.Lock(), True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self.lock:
            self.frame = frame

    def _run(self):
        while self.running:
            with self.lock:
                f, self.frame = self.frame, None
            if f is None:
                time.sleep(0.01)
                continue
            r = self.det.predict(f)
            if r["prob_anemia"] is not None:
                self.probs.append((r["prob_anemia"], r["threshold"]))
                self.hit = (time.time(), f, r)
            p = r["prob_anemia"]
            self.log.writerow([self.session, datetime.now().strftime("%H:%M:%S.%f")[:-3], r["pipeline"], r["label"],
                               r["roi_px"], "" if p is None else f"{p:.4f}",
                               f"{r['threshold']:.2f}" if p is not None else "", round(r["total_ms"]),
                               "; ".join(r["quality"])])
            self.result = r

    def stop(self):
        self.running = False
        self.thread.join(timeout=5)
        self.log_file.close()
        print(f"Log live: {LIVE_LOG} (sesi {self.session})")
        if self.hit:  # frame ber-label terakhir, untuk dicek ulang
            out = OUT / "live" / f"{self.session}_roi_terakhir.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_image(out, overlay(self.hit[1], self.hit[2]))
            print(f"Frame ber-ROI terakhir: {out}")

    def recent_hit(self):
        """(frame, hasil) ber-label dari HOLD_S detik terakhir, atau None."""
        h = self.hit
        return h[1:] if h and time.time() - h[0] < HOLD_S else None

    def draw(self, view, x0=0, y0=0):
        """Gambar hasil terakhir di view; (x0, y0) = posisi frame yang dianalisis di dalam view."""
        r = self.result
        if r is not None and r["prob_anemia"] is None and self.recent_hit():
            r = self.recent_hit()[1]  # satu frame meleset: tetap tampilkan hasil ber-ROI terakhir
        if r is None:
            text, color, hint = "Memuat deteksi...", (0, 255, 255), ""
        else:
            cnts, _ = cv2.findContours(r["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(view, cnts, -1, (0, 255, 0), 2, offset=(x0, y0))
            if r.get("zoom_box"):
                a, b, c, d = r["zoom_box"]
                cv2.rectangle(view, (x0 + a, y0 + b), (x0 + c, y0 + d), (0, 255, 255), 2)
            if r["detected"] and r["prob_anemia"] is None:  # ROI terlalu kecil untuk dinilai
                text, color = r["label"], (0, 165, 255)
            elif r["prob_anemia"] is None:
                text, color = "ROI belum ditemukan: tarik kelopak bawah, hadapkan mata ke kamera", (0, 165, 255)
            else:
                p, t = np.mean(self.probs, axis=0)  # ambang ikut ukuran ROI, jadi ikut dirata-rata
                label = "Anemia" if p >= t else "Non-anemia"
                text = f"Live: {label} ({p:.2f}, ambang {t:.2f}, {len(self.probs)} frame, ROI {r['roi_px']} px)"
                color = (0, 0, 255) if label == "Anemia" else (0, 200, 0)
            hint = r["quality"][0] if r["quality"] else ""
        cv2.rectangle(view, (0, 0), (view.shape[1], 70 if hint else 40), (0, 0, 0), -1)
        cv2.putText(view, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        if hint:
            cv2.putText(view, "! " + hint, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1, cv2.LINE_AA)


def side_by_side(images, height=400):
    return np.hstack([cv2.resize(i, (int(i.shape[1] * height / i.shape[0]), height)) for i in images])


def load_settings():
    try:
        s = {**DEFAULT, **json.loads(SETTINGS.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return dict(DEFAULT)
    s.pop("model", None)  # pilihan model lama (skripsi/webcam) sudah dihapus
    if s["pipeline"] not in PIPELINES:  # mis. p2b dari pengaturan lama
        s["pipeline"] = DEFAULT["pipeline"]
    return s


def save_settings(s):
    OUT.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")


class App:
    def __init__(self):
        self.s = load_settings()
        self.det, self.loaded = None, None

    def detector(self):
        want = (self.s["pipeline"], self.s["ambang"])
        if self.det is None or self.loaded != want:
            print(f"Memuat {PIPELINES[self.s['pipeline']][0]} ...")
            self.det = AnemiaDetector(self.s["pipeline"], self.s["ambang"])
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
        detail = (f"peluang anemia {p:.2f}" if p is not None else f"lebar ROI {r['roi_px']} px" if r["detected"]
                  else f"gagal di tahap {r['stage_failed']}")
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
            print("Hasil akhir: tidak ada potret yang bisa dinilai (ROI tidak ditemukan atau terlalu kecil). "
                  "Ulangi lebih dekat dengan konjungtiva terlihat penuh.")
            return
        prob = float(np.mean([r["prob_anemia"] for r in use]))
        thr = float(np.mean([r["threshold"] for r in use]))  # ambang ikut ukuran ROI tiap potret
        label = "Anemia" if prob >= thr else "Non-anemia"
        basis = f"{len(good)} potret baik" if good else f"{len(scored)} potret, SEMUA kualitasnya kurang"
        print(f"Hasil akhir: {label} (rata-rata peluang anemia {prob:.2f}, ambang {thr:.2f}, dari {basis}, total {len(frames)} potret)")
        if not good:
            print("  Hasil ini kurang dapat dipercaya. Perbaiki cahaya sesuai panduan lalu ulangi.")
        log_history({"sumber": f"kamera {stamp} (rata-rata)", "pipeline": self.det.key, "hasil": label,
                     "prob_anemia": f"{prob:.4f}", "latensi_ms": "",
                     "kualitas": "baik" if good else "kurang", "file_hasil": ""})

    def camera(self):
        n = self.s["jumlah_potret"]
        print(GUIDE)
        det = self.detector()  # muat model sebelum memotret
        zoom = det.key == "p1"  # P1 punya zoom otomatis, jadi bingkai penuh dipakai tanpa kotak panduan
        prep = (lambda f: f) if zoom else crop_guide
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
                    frames.append(prep(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)))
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
        live = LiveDetector(det)
        frames = []
        while len(frames) < n:
            ok, f = cap.read()
            if not ok:
                print("Gagal membaca frame dari kamera.")
                break
            live.submit(prep(f))
            view = f.copy()
            x0, y0, x1, y1 = guide_box(f.shape[1], f.shape[0])
            if zoom:
                x0, y0 = 0, 0
            else:
                cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 2)
            live.draw(view, x0, y0)
            cv2.putText(view, f"Potret {len(frames) + 1}/{n} - SPASI potret, ESC berhenti", (10, view.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Kamera", view)
            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                break
            if k == 32:  # pakai frame ber-ROI terakhir bila ada, agar potret tidak meleset
                hit = live.recent_hit()
                frames.append(hit[0] if hit else prep(f))
        live.stop()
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
        print(f"Pipeline sekarang: {self.s['pipeline']} | kamera: {self.s['kamera']} | "
              f"potret: {self.s['jumlah_potret']} | ambang: {self.s['ambang']}")
        for k, (name, _) in PIPELINES.items():
            print(f"  {k:4s} {name}")
        v = input("Pipeline [Enter = tetap]: ").strip().lower()
        if v in PIPELINES:
            self.s["pipeline"] = v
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
    print(DISCLAIMER)
    try:
        App().loop()
    except (KeyboardInterrupt, EOFError):
        pass
