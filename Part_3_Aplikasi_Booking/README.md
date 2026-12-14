# Part 3 — Aplikasi prediksi pembatalan booking hotel

Formulir Streamlit memakai **Decision Tree hasil Part 2**. File `model/model_booking_cancellation.joblib` menyimpan model, preprocessing, dan ambang **28,14%**. Saat peluang batal mencapai ambang itu, aplikasi menampilkan status **Booking diprediksi batal**.

## Cara tercepat di Windows

1. Ekstrak ZIP Part 3 dan buka folder hasil ekstraknya. Gunakan Python 3.11–3.14 64-bit. Komputer perlu internet untuk instalasi awal.
2. Klik dua kali **jalankan-windows.bat** dan biarkan jendela terminal terbuka.
3. Buka [localhost:8501](http://localhost:8501), isi formulir, lalu klik **Prediksi pembatalan**. Tes berhasil kalau muncul status booking dan probabilitas batal serta tidak batal. Contohnya ada di [laporan Part 3](Part_3_Aplikasi_Booking.pdf).

Model sudah disertakan. Kalau ingin memakai hasil pelatihan baru dari Colab, simpan hasil unduhan dengan nama `model_booking_cancellation.joblib` di folder `model`, lalu jalankan ulang aplikasi.

## Perintah terminal Windows

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Jika `py` tidak tersedia, gunakan `python -m venv .venv`.

## macOS atau Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Jika port 8501 sedang dipakai, lihat URL yang muncul di terminal. Untuk memilih port lain, tambahkan `--server.port 8502` pada perintah Streamlit. Tekan **Ctrl+C** untuk menghentikan aplikasi.

## File yang diunggah ke GitHub

Unggah `app.py`, `booking.py`, `requirements.txt`, `jalankan-windows.bat`, dan folder `model`. Setelah commit, isi URL repositori di **halaman 4 PDF gabungan**. Bukti unduhan model sudah ada di halaman 6. [Panduan unggah file di GitHub](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)

Proyek ini menyimpan model scikit-learn dalam format `.joblib`. Kalau LMS mewajibkan `.pth`, konfirmasi dulu apakah format `.joblib` diterima.
