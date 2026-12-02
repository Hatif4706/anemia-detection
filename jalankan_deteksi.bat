@echo off
rem Menjalankan program deteksi anemia di laptop (CPU) memakai .venv proyek.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo .venv belum ada. Buat dulu:
  echo   py -3.11 -m venv .venv
  echo   .venv\Scripts\pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
  echo   .venv\Scripts\pip install -r requirements-lokal.txt
  pause
  exit /b 1
)
if not exist "models\unet_resnet34.pt" (
  echo Catatan: models\unet_resnet34.pt belum ada, jadi Pipeline 1 belum bisa dipakai.
  echo Unduh dari Google Drive: anemia-detection-colab/hasil/run_utama/models/unet_resnet34.pt
  echo Sementara itu pilih p2b di menu [5] Pengaturan.
  echo.
)
".venv\Scripts\python.exe" scripts\deteksi_anemia.py
pause
