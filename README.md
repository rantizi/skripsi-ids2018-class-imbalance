# Analisis Pengaruh Penanganan Class Imbalance terhadap Deteksi Serangan DoS dan Infiltration pada Trafik Jaringan CSE-CIC-IDS2018

Repositori ini memuat kode program dan hasil penelitian skripsi saya di Program Studi
Teknik Informatika, Fakultas MIPA, Universitas Padjadjaran.

Penelitian ini membandingkan model tanpa penanganan class imbalance (kondisi netral)
dengan model yang memakai `class_weight='balanced'` (kondisi balanced). Perbandingan
dilakukan pada dua skenario biner yang terpisah, yaitu DoS dan Infiltration, dengan tiga
model: Logistic Regression, Decision Tree, dan Random Forest. Seluruhnya ada 12 kombinasi.

## Dataset

Berkas data **tidak disertakan** di repositori ini dan perlu diunduh dari sumbernya.

- Dataset asli: CSE-CIC-IDS2018, Canadian Institute for Cybersecurity (CIC), University of
  New Brunswick, <https://www.unb.ca/cic/datasets/ids-2018.html>.
- Versi yang dipakai: D'hooge, L. (2022), *CSE-CIC-IDS2018*, Versi 3, Kaggle, format
  parquet, <https://doi.org/10.34740/KAGGLE/DSV/4059899>.
- Lisensi versi Kaggle: CC BY-NC-SA 4.0. Data hanya boleh dipakai untuk keperluan
  nonkomersial dengan atribusi, dan karya turunannya harus dibagikan dengan lisensi yang sama.

Letakkan kedua berkas berikut di folder yang sama dengan `konfigurasi.py`:

| Skenario | Berkas | Ukuran | Jumlah baris |
|---|---|---|---|
| DoS | `DoS1-Thursday-15-02-2018_TrafficForML_CICFlowMeter.parquet` | 98.618.434 byte | 794.812 |
| Infiltration | `Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet` | 50.954.894 byte | 456.873 |

Cocokkan SHA-256 kedua berkas sebelum menjalankan skrip:

```
DoS1   c4016153a96a1e33154665b19eb1e540fce591a76969975c40237c691ddcd461
Infil1 5ccbff0cb7b2f6a713441c308444f98458ad5212425853cbc06bbf74593fdec3
```

Nilai yang sama, beserta jumlah baris per label, tercatat di `hasil_v2/manifest_dataset.json`.

## Melihat hasil tanpa dataset

Dashboard hanya membaca berkas di `hasil_v2/`, sehingga dapat langsung dijalankan setelah
paket dipasang (Python 3.13.7):

```
pip install -r requirements.txt
streamlit run 06_dashboard.py
```

Berkas CSV ringkasan di `hasil_v2/ringkasan/` disertakan apa adanya karena dibaca oleh dashboard.

## Urutan menjalankan seluruh penelitian

Jalankan dari folder ini setelah kedua berkas data tersedia. Waktu diukur pada AMD Ryzen 3
7320U dengan RAM 8 GB, tanpa GPU.

| Urutan | Perintah | Keluaran | Waktu |
|---|---|---|---|
| 1 | `python 01_cek_dataset.py` | `hasil_v2/awal/` | 20 detik |
| 2 | `python 02_uji_coba_awal_rf.py` | `hasil_v2/awal/` | 3 menit |
| 3 | `python 03_pemeriksaan_outlier.py` | `hasil_v2/outlier/` | 10 detik |
| 4 | `python 04_validasi_silang.py lr --ulang` | `hasil_v2/cv/` | 5 menit |
| 5 | `python 04_validasi_silang.py dt --ulang` | `hasil_v2/cv/` | 11 menit |
| 6 | `python 04_validasi_silang.py rf --ulang` | `hasil_v2/cv/` | 25 menit |
| 7 | `python 05_latih_dan_evaluasi.py --ulang` | `hasil_v2/model/` | 9 menit |
| 8 | `streamlit run 06_dashboard.py` | tampilan peramban | 16 detik (hingga halaman pertama tampil) |
| 9 | `python 07_baseline_dan_subkategori.py` | `hasil_v2/tambahan/baseline/` | 13 detik |
| 10 | `python 08_konflik_label.py` | `hasil_v2/tambahan/konflik_label/` | 30 detik |
| 11 | `python 09_ablation_dos.py` | `hasil_v2/tambahan/ablation_dos/` | 23 menit |

Skrip 04 dan 05 melewati bagian yang hasilnya sudah tersimpan di `hasil_v2/`. Pilihan
`--ulang` memaksa keduanya menghitung kembali. Untuk skrip 05, pilihan ini wajib pada
penggunaan pertama, karena berkas `.npy` yang dibutuhkan skrip 07, 08, dan 09 tidak
disertakan dan hanya dibuat saat model dilatih.

## Isi repositori

| Berkas atau folder | Isi |
|---|---|
| `konfigurasi.py` | pengaturan bersama: alamat berkas, label, fitur, pembagian data, `run_id` |
| `01_cek_dataset.py` | pemeriksaan awal berkas dan label |
| `02_uji_coba_awal_rf.py` | studi kelayakan awal (dokumentasi) |
| `03_pemeriksaan_outlier.py` | IQR, nilai negatif, dan fitur konstan |
| `04_validasi_silang.py` | validasi silang dan pemilihan hyperparameter |
| `05_latih_dan_evaluasi.py` | pelatihan dan evaluasi 12 kombinasi |
| `06_dashboard.py`, `fungsi_dashboard.py` | dashboard dan fungsi pengolahan datanya |
| `07_baseline_dan_subkategori.py` | pembanding sederhana dan recall per subkategori DoS |
| `08_konflik_label.py` | flow dengan fitur identik tetapi label berbeda |
| `09_ablation_dos.py` | ablation fitur dominan pada skenario DoS |
| `fungsi_tambahan.py` | fungsi bersama skrip 07, 08, dan 09 |
| `hasil_v2/awal/`, `outlier/` | hasil pemeriksaan data dan studi kelayakan awal |
| `hasil_v2/cv/`, `model/`, `ringkasan/` | hasil validasi silang, metrik, importance, dan ringkasannya |
| `hasil_v2/tambahan/` | hasil analisis penguatan (`baseline/`, `konflik_label/`, `ablation_dos/`) |

## Reproduktibilitas

Data dibagi 70:30 secara berstrata dengan `random_state=42`. `run_id` adalah 12 karakter
pertama SHA-256 dari berkas dataset, indeks pembagian data, dan seluruh pengaturan
eksperimen. Nilainya `82ca892c9808` untuk DoS dan `e94877fb6ec6` untuk Infiltration. Skrip
berhenti bila menemukan hasil dengan `run_id` yang berbeda.

Indeks pembagian data (`.npz`) serta probabilitas dan prediksi (`.npy`) tidak disertakan
karena ukurannya. Semuanya dibuat ulang oleh skrip di atas.

Random Forest menjumlahkan hasil pohonnya dari beberapa inti prosesor dengan urutan yang
tidak selalu sama. Akibatnya probabilitas dapat berbeda sekitar 2e-16 antarpengulangan.
Prediksi, confusion matrix, dan AP pada empat angka di belakang koma tidak terpengaruh.
