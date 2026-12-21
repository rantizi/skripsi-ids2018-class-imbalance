"""
Fungsi bersama untuk skrip 07, 08, dan 09 (analisis tambahan): pemeriksaan hasil
eksperimen utama sebelum dipakai, perhitungan metrik, dan penyimpanan keluaran.

Diimpor oleh skrip lain, tidak dijalankan langsung.
"""

import json
import os
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

import konfigurasi as kf

# Definisi model tetap diambil dari skrip 04 agar hanya ditulis di satu tempat.
skrip_validasi = import_module("04_validasi_silang")

# Urutan metrik pada seluruh tabel analisis tambahan.
NAMA_METRIK = ["precision", "recall", "f1", "fpr", "fnr", "ap"]
NAMA_JUMLAH = ["tp", "fp", "fn", "tn"]


# ===================== MEMERIKSA DAN MEMUAT HASIL UTAMA =====================
def folder_analisis(*bagian):
    """Membuat (bila belum ada) folder keluaran di dalam hasil_v2/tambahan/."""
    return kf.folder(kf.FOLDER_TAMBAHAN, *bagian)


def baca_json(path):
    with open(path, encoding="utf-8") as berkas:
        return json.load(berkas)


def baca_metrik_utama(skenario, kode_model, nama_kondisi):
    return baca_json(os.path.join(
        kf.FOLDER_HASIL, "model", f"metrik_{skenario}_{kode_model}_{nama_kondisi}.json"))


def periksa_run_id(skenario):
    """
    Memastikan seluruh hasil eksperimen utama berasal dari run_id saat ini dan dari
    skrip 04 dan 05 yang sama, lalu mengembalikan run_id tersebut.
    """
    id_jalan = kf.run_id(skenario)
    sha_04 = kf.sha256_berkas(os.path.join(kf.FOLDER_DATA, "04_validasi_silang.py"))
    sha_05 = kf.sha256_berkas(os.path.join(kf.FOLDER_DATA, "05_latih_dan_evaluasi.py"))
    for kode_model in kf.NAMA_MODEL:
        for nama_kondisi in kf.KONDISI:
            isi = baca_metrik_utama(skenario, kode_model, nama_kondisi)
            if (isi["run_id"] != id_jalan or isi["sha256_skrip"] != sha_05
                    or isi["sha256_skrip_04"] != sha_04):
                raise ValueError(
                    f"Hasil utama {skenario} + {kode_model} + {nama_kondisi} tidak "
                    f"berasal dari run_id {id_jalan} atau dari skrip yang sama."
                )
    return id_jalan


def muat_artefak(skenario, data):
    """
    Memuat probabilitas dan prediksi data uji dari skrip 05. Urutan barisnya
    dicocokkan dengan split tersimpan, dan confusion matrix serta AP-nya dicocokkan
    dengan berkas metrik.
    """
    folder_model = os.path.join(kf.FOLDER_HASIL, "model")
    id_jalan = kf.run_id(skenario)
    info = baca_json(os.path.join(folder_model, f"info_berkas_uji_{skenario}.json"))
    if info["run_id"] != id_jalan:
        raise ValueError(f"Berkas data uji {skenario} berasal dari run_id lain.")

    y_uji = data["y_uji"].to_numpy()
    seharusnya = {
        "indeks_uji": data["indeks_uji"],
        "label_uji": y_uji,
        "label_asli_uji": data["label_uji"].to_numpy().astype(str),
    }
    for nama, nilai in seharusnya.items():
        tersimpan = np.load(os.path.join(folder_model, f"{nama}_{skenario}.npy"))
        if not np.array_equal(tersimpan, nilai):
            raise ValueError(f"Urutan {nama}_{skenario}.npy berbeda dari split tersimpan.")

    artefak = {}
    for kode_model in kf.NAMA_MODEL:
        for nama_kondisi in kf.KONDISI:
            akhiran = f"{skenario}_{kode_model}_{nama_kondisi}"
            skor = np.load(os.path.join(folder_model, f"proba_{akhiran}.npy"))
            prediksi = np.load(os.path.join(folder_model, f"prediksi_{akhiran}.npy"))
            utama = metrik_utama(skenario, kode_model, nama_kondisi)
            hitungan = hitung_metrik(y_uji, prediksi, skor)
            if any(hitungan[n] != utama[n] for n in NAMA_JUMLAH + ["ap"]):
                raise ValueError(f"Artefak {akhiran} tidak cocok dengan berkas metriknya.")
            artefak[(kode_model, nama_kondisi)] = {"skor": skor, "prediksi": prediksi}
    return artefak


def muat_data_lengkap(skenario):
    """
    Mengembalikan seluruh baris dataset dalam urutan asal beserta nomor baris data
    latih dan data uji. siapkan_data() dipanggil dulu agar berkas, label, fitur, dan
    split ikut diperiksa.
    """
    data = kf.siapkan_data(skenario)
    indeks_latih, indeks_uji = data["indeks_latih"], data["indeks_uji"]
    del data
    df = kf.muat_data(skenario)
    return {
        "X": df[kf.DAFTAR_FITUR],
        "y": kf.label_biner(df, skenario),
        "label": df[kf.KOLOM_LABEL].astype(str),
        "indeks_latih": indeks_latih,
        "indeks_uji": indeks_uji,
    }


# ===================== MODEL DAN METRIK =====================
def latih_model(skenario, kode_model, nama_kondisi, X, y, seed=None):
    """
    Melatih satu model dengan hyperparameter terpilih pada eksperimen utama. Bila
    seed diisi, random_state model diganti dengan nilai tersebut.
    """
    parameter = baca_metrik_utama(skenario, kode_model, nama_kondisi)["hyperparameter"]
    model = skrip_validasi.buat_model(kode_model, class_weight=kf.KONDISI[nama_kondisi])
    model.set_params(**parameter)
    if seed is not None:
        awalan = "clf__" if kode_model == "lr" else ""
        model.set_params(**{f"{awalan}random_state": seed})
    return model.fit(X, y)


def hitung_metrik(y, prediksi, skor=None):
    """
    Menghitung metrik dari prediksi 0/1. Precision bernilai None bila tidak ada
    prediksi serangan. AP hanya dihitung bila skor diberikan.
    """
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(y, prediksi, labels=[0, 1]).ravel())
    recall, fpr = tp / (tp + fn), fp / (fp + tn)
    return {
        "precision": tp / (tp + fp) if tp + fp > 0 else None,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "fpr": fpr,
        "fnr": fn / (tp + fn),
        "ap": float(average_precision_score(y, skor)) if skor is not None else None,
        "akurasi": (tp + tn) / (tp + tn + fp + fn),
        "balanced_accuracy": (recall + 1 - fpr) / 2,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def metrik_utama(skenario, kode_model, nama_kondisi):
    """Metrik data uji dari eksperimen utama dengan nama kolom analisis tambahan."""
    isi = baca_metrik_utama(skenario, kode_model, nama_kondisi)
    m, c = isi["metrik"], isi["confusion_matrix"]
    return {
        "precision": m["precision"] if m["precision_terdefinisi"] else None,
        "recall": m["recall"], "f1": m["f1"], "fpr": m["fpr"], "fnr": m["fnr"],
        "ap": m["ap"],
        "tp": c["true_positive"], "fp": c["false_positive"],
        "fn": c["false_negative"], "tn": c["true_negative"],
    }


def recall_per_label(label_asli, prediksi, skenario):
    """Recall untuk tiap label serangan asli, misalnya GoldenEye dan Slowloris."""
    label_asli, prediksi = np.asarray(label_asli), np.asarray(prediksi)
    baris = []
    for nama in kf.LABEL_SERANGAN[skenario]:
        dipilih = prediksi[label_asli == nama]
        tp = int((dipilih == 1).sum())
        baris.append({"label": nama, "jumlah_uji": len(dipilih), "tp": tp,
                      "fn": len(dipilih) - tp,
                      "recall": tp / len(dipilih) if len(dipilih) else None})
    return baris


# ===================== MENCETAK DAN MENYIMPAN =====================
def angka_desimal(nilai, desimal=4):
    """Menulis pecahan dengan koma desimal, atau N/A bila tidak terdefinisi."""
    if nilai is None or pd.isna(nilai):
        return "N/A"
    return f"{nilai:.{desimal}f}".replace(".", ",")


def cetak_tabel(catat, tabel, desimal=4, kolom_jumlah=()):
    """
    Mencetak tabel dengan koma desimal untuk metrik dan titik ribuan untuk jumlah.
    kolom_jumlah diisi nama kolom jumlah yang tersimpan sebagai pecahan karena
    sebagian barisnya kosong.
    """
    teks = pd.DataFrame(index=tabel.index)
    for nama in tabel.columns:
        kolom = tabel[nama]
        if nama in kolom_jumlah or pd.api.types.is_integer_dtype(kolom):
            teks[nama] = [("N/A" if pd.isna(n) else kf.angka(n)) for n in kolom]
        elif pd.api.types.is_float_dtype(kolom):
            teks[nama] = [angka_desimal(n, desimal) for n in kolom]
        else:
            teks[nama] = [("N/A" if n is None else str(n)) for n in kolom]
    catat(teks.to_string(index=False))


def identitas(path_skrip):
    """SHA-256 skrip yang menghasilkan berkas, termasuk modul yang dipakainya."""
    return {
        "sha256_skrip": kf.sha256_berkas(os.path.abspath(path_skrip)),
        "sha256_fungsi_tambahan": kf.sha256_berkas(os.path.abspath(__file__)),
    }


def simpan_json(path, isi, run_id, path_skrip):
    """Menyimpan JSON beserta run_id dan SHA-256 skrip yang menghasilkannya."""
    lengkap = {"run_id": run_id, **identitas(path_skrip), **isi}
    with open(path, "w", encoding="utf-8") as berkas:
        json.dump(lengkap, berkas, indent=2, ensure_ascii=False)


def simpan_csv(path, tabel, run_id):
    """Menyimpan CSV tanpa pembulatan, dengan run_id tiap skenario pada tiap baris."""
    tabel = tabel.copy()
    tabel["run_id"] = tabel["skenario"].map(run_id)
    tabel.to_csv(path, index=False)


def pembuka(catat, judul, *keterangan):
    """Mencetak judul, keterangan, lingkungan, dan run_id. Mengembalikan run_id."""
    catat("=" * 70)
    catat(judul)
    catat("=" * 70)
    for baris in keterangan:
        catat(baris)
    catat("")
    for baris in kf.info_lingkungan():
        catat(baris)
    id_jalan = {skenario: periksa_run_id(skenario) for skenario in kf.BERKAS}
    for skenario, nilai in id_jalan.items():
        catat(f"run_id {skenario:<12}: {nilai} (cocok dengan eksperimen utama)")
    return id_jalan
