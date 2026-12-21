"""
Pengaturan bersama untuk skrip eksperimen: alamat berkas, random_state, daftar
model dan kondisi, kandidat hyperparameter, daftar label dan fitur, fungsi
pembagian data, serta run_id sebagai penanda asal setiap berkas hasil.

Diimpor oleh skrip lain, tidak dijalankan langsung.
"""

import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from importlib import metadata

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

# ===================== ALAMAT BERKAS =====================
# Seluruh alamat mengikuti letak berkas ini, sehingga skrip dapat dijalankan dari
# folder mana pun dan folder kerja dapat dipindahkan.
FOLDER_DATA = os.path.dirname(os.path.abspath(__file__))
FOLDER_HASIL = os.path.join(FOLDER_DATA, "hasil_v2")

# Arsip hasil 25 Oktober 2026, hanya dibaca untuk pembandingan.
FOLDER_HASIL_AWAL = os.path.join(FOLDER_DATA, "hasil")

BERKAS = {
    "DoS": "DoS1-Thursday-15-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infiltration": "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet",
}

KOLOM_LABEL = "Label"
LABEL_NORMAL = "Benign"

# Label serangan yang diterima pada tiap skenario. Label di luar daftar ini
# menghentikan skrip, agar tidak ada kelas lain yang ikut terhitung serangan.
LABEL_SERANGAN = {
    "DoS": ["DoS attacks-GoldenEye", "DoS attacks-Slowloris"],
    "Infiltration": ["Infilteration"],   # ejaan asli pada berkas dataset
}

# Ke-77 fitur yang dipakai, sesuai urutan kolom pada kedua berkas dataset.
DAFTAR_FITUR = [
    "Protocol", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Fwd Packets Length Total", "Bwd Packets Length Total", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean",
    "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s", "Packet Length Min", "Packet Length Max",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Avg Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets",
    "Subflow Bwd Bytes", "Init Fwd Win Bytes", "Init Bwd Win Bytes",
    "Fwd Act Data Packets", "Fwd Seg Size Min", "Active Mean", "Active Std",
    "Active Max", "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# ===================== PENGATURAN EKSPERIMEN =====================
RANDOM_STATE = 42
PROPORSI_DATA_UJI = 0.3
JUMLAH_LIPATAN = 5
SCORING = "f1"

# Nama panjang model, dipakai pada keluaran dan nama berkas.
NAMA_MODEL = {
    "lr": "Logistic Regression",
    "dt": "Decision Tree",
    "rf": "Random Forest",
}

# Dua kondisi penanganan class imbalance.
# None berarti tanpa penanganan, "balanced" berarti class_weight='balanced'.
KONDISI = {
    "netral": None,
    "balanced": "balanced",
}

# Kandidat hyperparameter sesuai Tabel 3.7 pada naskah.
# Nama parameter untuk Logistic Regression memakai awalan "clf__" karena
# modelnya dibungkus dalam pipeline bersama StandardScaler.
KANDIDAT = {
    "lr": {"clf__C": [0.01, 0.1, 1, 10]},
    "dt": {"max_depth": [None, 5, 10, 15]},
    "rf": {"n_estimators": [100, 200]},
}

# Dinaikkan dari nilai bawaan agar Logistic Regression konvergen.
MAX_ITER_LR = 1000


# ===================== FUNGSI BANTU =====================
class Pencatat:
    """Mencetak teks ke layar sekaligus menyimpannya untuk ditulis ke berkas."""

    def __init__(self):
        self.baris = []

    def __call__(self, teks=""):
        teks = str(teks)
        print(teks)
        self.baris.append(teks)

    def garis(self, judul=""):
        self("")
        self("=" * 70)
        if judul:
            self(judul)
            self("=" * 70)

    def simpan(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as berkas:
            berkas.write("\n".join(self.baris))
        print(f"\nKeluaran disimpan ke: {os.path.abspath(path)}")


def folder(*bagian):
    """Membuat (bila belum ada) lalu mengembalikan alamat folder di dalam hasil_v2/."""
    path = os.path.join(FOLDER_HASIL, *bagian)
    os.makedirs(path, exist_ok=True)
    return path


def angka(n):
    """Memformat bilangan dengan pemisah ribuan gaya Indonesia."""
    return f"{int(n):,}".replace(",", ".")


def persen(x, desimal=2):
    """Memformat pecahan 0-1 menjadi persen gaya Indonesia."""
    return f"{x * 100:.{desimal}f}".replace(".", ",") + "%"


def versi_paket(nama):
    """Mengembalikan versi paket yang terpasang tanpa perlu mengimpornya."""
    try:
        return metadata.version(nama)
    except metadata.PackageNotFoundError:
        return "tidak terpasang"


def info_lingkungan():
    """Mengembalikan daftar baris berisi keterangan lingkungan pengerjaan."""
    return [
        f"Waktu mulai    : {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
        f"Sistem operasi : {platform.platform()}",
        f"Prosesor       : {platform.processor()}",
        f"Python         : {sys.version.split()[0]}",
        f"pandas         : {pd.__version__}",
        f"numpy          : {np.__version__}",
        f"scikit-learn   : {sklearn.__version__}",
        f"pyarrow        : {versi_paket('pyarrow')}",
        f"streamlit      : {versi_paket('streamlit')}",
        f"plotly         : {versi_paket('plotly')}",
        f"matplotlib     : {versi_paket('matplotlib')}",
    ]


def sha256_berkas(path):
    """Menghitung SHA-256 isi sebuah berkas."""
    hitung = hashlib.sha256()
    with open(path, "rb") as berkas:
        for potongan in iter(lambda: berkas.read(1024 * 1024), b""):
            hitung.update(potongan)
    return hitung.hexdigest()


def sha256_indeks(indeks):
    """Menghitung SHA-256 sebuah larik indeks baris (disimpan sebagai int64)."""
    return hashlib.sha256(np.asarray(indeks, dtype=np.int64).tobytes()).hexdigest()


def muat_data(skenario):
    """Memuat satu berkas parquet beserta pemeriksaan singkat kondisinya."""
    if skenario not in BERKAS:
        raise ValueError(f"Skenario '{skenario}' tidak dikenal. Pilihan: {list(BERKAS)}")

    path = os.path.join(FOLDER_DATA, BERKAS[skenario])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Berkas tidak ditemukan: {path}\n"
            f"Periksa kembali nilai FOLDER_DATA pada konfigurasi.py."
        )
    return pd.read_parquet(path)


def periksa_fitur(df, skenario):
    """
    Memastikan berkas berisi tepat DAFTAR_FITUR dan kolom label, seluruh fitur
    numerik, serta tidak ada nilai kosong maupun tak hingga.
    """
    kolom_ada = list(df.columns)
    kolom_seharusnya = DAFTAR_FITUR + [KOLOM_LABEL]
    if sorted(kolom_ada) != sorted(kolom_seharusnya):
        raise ValueError(
            f"Kolom pada berkas skenario {skenario} tidak sesuai DAFTAR_FITUR.\n"
            f"Kolom yang kurang : {sorted(set(kolom_seharusnya) - set(kolom_ada))}\n"
            f"Kolom yang berlebih: {sorted(set(kolom_ada) - set(kolom_seharusnya))}\n"
            f"Jumlah kolom: {len(kolom_ada)}, seharusnya {len(kolom_seharusnya)}."
        )

    for nama in DAFTAR_FITUR:
        if not pd.api.types.is_numeric_dtype(df[nama]):
            raise ValueError(f"Fitur '{nama}' pada skenario {skenario} tidak numerik.")
        if not np.isfinite(df[nama].to_numpy()).all():
            raise ValueError(
                f"Fitur '{nama}' pada skenario {skenario} memuat nilai kosong "
                f"atau tak hingga."
            )


def label_biner(df, skenario):
    """
    Mengubah kolom Label menjadi 0 untuk Benign dan 1 untuk label serangan pada
    LABEL_SERANGAN. Label kosong atau label di luar daftar menghentikan skrip.
    """
    label = df[KOLOM_LABEL]
    teks = label.astype(str)

    jumlah_kosong = int((label.isna() | (teks.str.strip() == "")).sum())
    if jumlah_kosong > 0:
        raise ValueError(
            f"Ditemukan {jumlah_kosong} label kosong pada skenario {skenario}."
        )

    label_ada = set(teks.unique())
    if LABEL_NORMAL not in label_ada:
        raise ValueError(
            f"Nilai '{LABEL_NORMAL}' tidak ditemukan pada kolom {KOLOM_LABEL}. "
            f"Nilai yang ada: {sorted(label_ada)}"
        )

    tidak_dikenal = label_ada - {LABEL_NORMAL} - set(LABEL_SERANGAN[skenario])
    if tidak_dikenal:
        raise ValueError(
            f"Label di luar daftar pada skenario {skenario}: {sorted(tidak_dikenal)}. "
            f"Label serangan yang diterima: {LABEL_SERANGAN[skenario]}"
        )

    return teks.isin(LABEL_SERANGAN[skenario]).astype(int)


# ===================== MANIFEST, SPLIT, DAN RUN ID =====================
def manifest_dataset():
    """
    Mengembalikan catatan kondisi kedua berkas dataset. Manifest ditulis satu kali
    ke hasil_v2/manifest_dataset.json, lalu pemanggilan berikutnya hanya membacanya.
    """
    path_manifest = os.path.join(folder(), "manifest_dataset.json")
    if os.path.exists(path_manifest):
        with open(path_manifest, encoding="utf-8") as berkas:
            return json.load(berkas)

    manifest = {}
    for skenario, nama_berkas in BERKAS.items():
        path = os.path.join(FOLDER_DATA, nama_berkas)
        df = muat_data(skenario)
        periksa_fitur(df, skenario)
        y = label_biner(df, skenario)
        waktu_ubah = datetime.fromtimestamp(os.path.getmtime(path))

        manifest[skenario] = {
            "nama_berkas": nama_berkas,
            "ukuran_byte": os.path.getsize(path),
            "sha256": sha256_berkas(path),
            "waktu_ubah_berkas": waktu_ubah.strftime("%Y-%m-%d %H:%M:%S"),
            "jumlah_baris": int(df.shape[0]),
            "jumlah_kolom": int(df.shape[1]),
            "jumlah_per_label": {
                str(nama): int(jumlah)
                for nama, jumlah in df[KOLOM_LABEL].astype(str).value_counts().items()
            },
            "rasio_mayoritas_minoritas": float((y == 0).sum() / (y == 1).sum()),
            "daftar_fitur": [k for k in df.columns if k != KOLOM_LABEL],
        }
        del df

    with open(path_manifest, "w", encoding="utf-8") as berkas:
        json.dump(manifest, berkas, indent=2, ensure_ascii=False)
    return manifest


def simpan_atau_cocokkan_split(skenario, indeks_latih, indeks_uji):
    """
    Pemanggilan pertama menyimpan indeks baris data latih dan data uji. Pemanggilan
    berikutnya mencocokkan hasil pembagian dengan indeks yang sudah tersimpan.
    """
    path_split = os.path.join(folder("split"), f"split_{skenario}.npz")
    if not os.path.exists(path_split):
        np.savez(
            path_split,
            indeks_latih=indeks_latih,
            indeks_uji=indeks_uji,
            sha256_latih=sha256_indeks(indeks_latih),
            sha256_uji=sha256_indeks(indeks_uji),
        )
        return

    sha_latih, sha_uji = baca_sha256_split(skenario)
    if sha256_indeks(indeks_latih) != sha_latih or sha256_indeks(indeks_uji) != sha_uji:
        raise ValueError(
            f"Pembagian data skenario {skenario} berbeda dari indeks yang tersimpan "
            f"pada {path_split}. Proses dihentikan."
        )


def baca_sha256_split(skenario):
    """Membaca SHA-256 kedua larik indeks, sekaligus memastikan isinya masih utuh."""
    path_split = os.path.join(FOLDER_HASIL, "split", f"split_{skenario}.npz")
    with np.load(path_split) as isi:
        sha_latih, sha_uji = str(isi["sha256_latih"]), str(isi["sha256_uji"])
        utuh = (sha256_indeks(isi["indeks_latih"]) == sha_latih
                and sha256_indeks(isi["indeks_uji"]) == sha_uji)
    if not utuh:
        raise ValueError(f"Isi {path_split} tidak sesuai dengan SHA-256 yang tercatat.")
    return sha_latih, sha_uji


def run_id(skenario):
    """
    Mengembalikan 12 karakter penanda yang dihitung dari berkas dataset, indeks
    pembagian data, dan seluruh pengaturan. Bila salah satunya berubah, run_id ikut
    berubah, sehingga hasil lama tidak mungkin terpakai tanpa disadari.
    """
    sha_dataset = sha256_berkas(os.path.join(FOLDER_DATA, BERKAS[skenario]))
    if sha_dataset != manifest_dataset()[skenario]["sha256"]:
        raise ValueError(
            f"Berkas dataset skenario {skenario} berbeda dari yang tercatat pada "
            f"manifest_dataset.json. Proses dihentikan."
        )

    # Pada pemanggilan pertama, pembagian data dijalankan dulu agar indeksnya ada.
    if not os.path.exists(os.path.join(FOLDER_HASIL, "split", f"split_{skenario}.npz")):
        siapkan_data(skenario)

    isi = {
        "sha256_dataset": sha_dataset,
        "sha256_split": baca_sha256_split(skenario),
        "RANDOM_STATE": RANDOM_STATE,
        "PROPORSI_DATA_UJI": PROPORSI_DATA_UJI,
        "JUMLAH_LIPATAN": JUMLAH_LIPATAN,
        "SCORING": SCORING,
        "KANDIDAT": KANDIDAT,
        "MAX_ITER_LR": MAX_ITER_LR,
        "LABEL_SERANGAN": LABEL_SERANGAN,
        "DAFTAR_FITUR": DAFTAR_FITUR,
    }
    teks = json.dumps(isi, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(teks.encode("utf-8")).hexdigest()[:12]


def siapkan_data(skenario):
    """
    Memuat data, membentuk label biner, lalu membagi 70:30 secara berstrata.

    Hasilnya berupa dictionary berisi X_latih, X_uji, y_latih, y_uji, nomor baris
    asal (indeks_latih, indeks_uji), dan label teks asli (label_latih, label_uji).
    """
    df = muat_data(skenario)
    periksa_fitur(df, skenario)
    X = df[DAFTAR_FITUR]
    y = label_biner(df, skenario)
    label_asli = df[KOLOM_LABEL].astype(str)
    nomor_baris = np.arange(len(df))

    (X_latih, X_uji, y_latih, y_uji, indeks_latih, indeks_uji,
     label_latih, label_uji) = train_test_split(
        X, y, nomor_baris, label_asli,
        test_size=PROPORSI_DATA_UJI,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    simpan_atau_cocokkan_split(skenario, indeks_latih, indeks_uji)

    return {
        "X_latih": X_latih, "X_uji": X_uji,
        "y_latih": y_latih, "y_uji": y_uji,
        "indeks_latih": indeks_latih, "indeks_uji": indeks_uji,
        "label_latih": label_latih, "label_uji": label_uji,
    }


# ===================== Pengaturan analisis tambahan =====================
# Ditetapkan sebelum analisis tambahan dijalankan dan tidak diubah sesudahnya.
FOLDER_TAMBAHAN = "tambahan"            # di dalam FOLDER_HASIL (hasil_v2)
PORSI_VALIDASI = 0.20                   # dari data latih, berstrata
RANDOM_STATE_VALIDASI = 42
SEED_PENGULANGAN = [1, 2, 3, 4, 5]      # pembagian data dan model diulang dengan seed ini
SEED_SKOR_ACAK = [1, 2, 3, 4, 5]        # untuk AP skor acak (ilustrasi baseline)
FITUR_ABLATION_DOS = {
    "tanpa_fwd_seg_size_min": ["Fwd Seg Size Min"],
    "tanpa_init_fwd_win_bytes": ["Init Fwd Win Bytes"],
    "tanpa_fwd_header_length": ["Fwd Header Length"],
    "tanpa_ketiganya": ["Fwd Seg Size Min", "Init Fwd Win Bytes", "Fwd Header Length"],
    "tanpa_protocol": ["Protocol"],
}
JUMLAH_FITUR_TERATAS = 5               # untuk analisis distribusi dan irisan top-k
NILAI_DIPERIKSA = {"Init Fwd Win Bytes": [26883, -1], "Init Bwd Win Bytes": [-1]}
