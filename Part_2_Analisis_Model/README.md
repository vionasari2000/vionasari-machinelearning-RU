# Part 2 — Analisis pembatalan booking hotel

Part 2 memakai data reservasi hotel untuk memilih model yang bisa mengenali booking berisiko batal. Hasilnya adalah model `.joblib` yang dipakai oleh aplikasi Part 3.

## Data dan kaitannya dengan materi awal

File yang dipakai adalah `data/hotel_bookings.csv` dari ZIP Part 2. Nama dataset pada materi awal adalah **Hotel Booking Demand**. Isinya **119.390 reservasi** City Hotel dan Resort Hotel, dengan **32 kolom**. Kolom `is_canceled` menjadi target, dengan nilai 1 untuk batal dan 0 untuk tidak batal. CSV sudah disertakan di paket ini. [Dataset di Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) · [Artikel sumber data](https://pubmed.ncbi.nlm.nih.gov/30581903/)

Materi awal memakai alur CRISP-DM dan menargetkan deteksi lebih dari 80% booking yang benar-benar batal. Pelatihan membagi data menjadi 95.515 reservasi latih dan 23.875 reservasi uji. Dari 32 kolom awal, 13 dipakai sebagai masukan aplikasi. Status akhir reservasi dikeluarkan karena informasi tersebut baru tersedia setelah hasil booking diketahui.

## Hasil yang dipakai di Part 3

Random Forest adalah pilihan awal di materi. Saat dibandingkan dengan Logistic Regression dan Decision Tree, **Decision Tree** memperoleh F1 validasi tertinggi, yaitu **71,08%**. Model dipilih berdasarkan skor validasi, lalu diperiksa pada data uji yang sudah dipisahkan.

Pada ambang aplikasi **28,14%**, model mendeteksi **7.210 dari 8.843** pembatalan di data uji. Recall-nya **81,53%** dan akurasinya **73,30%**. Recall menjawab berapa banyak pembatalan yang berhasil terdeteksi. Akurasi menghitung seluruh prediksi yang benar, termasuk booking yang tidak batal. Lihat [laporan Part 2](Part_2_Analisis_Model.pdf) dan [hasil evaluasi lengkap](model/evaluation.json).

## Jalankan di Google Colab

1. Di [Google Colab](https://colab.research.google.com/), buka **File → Upload notebook** dan pilih `Part_2_Prediksi_Booking.ipynb`.
2. Jalankan sel pertama. Saat **Choose Files** muncul, pilih **Part_2_Analisis_Model.zip** dari folder `02_Paket_ZIP`.
3. Jalankan sel berikutnya sampai tampil nama model terpilih, tabel evaluasi, dan *confusion matrix*.
4. Jalankan sel terakhir untuk mengunduh `model_booking_cancellation.joblib`. Untuk memakai hasil pelatihan ini di Part 3, letakkan file tersebut di folder `model` aplikasi.
5. Bagikan notebook kepada dosen dan masukkan tautannya di halaman 3 PDF gabungan.

## Jalankan di VS Code

Gunakan Python 3.11–3.14 64-bit. Buka folder ini di VS Code. Di PowerShell Windows, jalankan perintah berikut.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```

Untuk macOS atau Linux, gunakan `python3 -m venv .venv` dan interpreter `.venv/bin/python`. Pelatihan ulang menyimpan model dan evaluasi baru di folder `model`.
