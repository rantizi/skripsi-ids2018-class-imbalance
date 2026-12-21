"""
Pelatihan dan evaluasi 12 kombinasi eksperimen memakai hyperparameter hasil tahap
sebelumnya. Menyimpan metrik data uji dan data latih, probabilitas, prediksi, dan
feature importance. Kombinasi yang sudah ada dilewati bila run_id dan SHA-256
skripnya sama.

Jalankan : python 05_latih_dan_evaluasi.py [model] [skenario] [--ulang]
Keluaran : hasil_v2/model/
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight

import konfigurasi as kf
from importlib import import_module

# Fungsi buat_model dipakai ulang dari skrip validasi silang agar definisi
# model hanya ditulis di satu tempat.
skrip_validasi = import_module("04_validasi_silang")
buat_model = skrip_validasi.buat_model


def ambil_hyperparameter(skenario, kode_model, id_jalan):
    """Membaca hyperparameter terpilih dari hasil validasi silang."""
    path = os.path.join(kf.FOLDER_HASIL, "cv", f"cv_{skenario}_{kode_model}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Hasil validasi silang belum ada: {path}\n"
            f"Jalankan terlebih dahulu: python 04_validasi_silang.py {kode_model} {skenario}"
        )
    with open(path, encoding="utf-8") as berkas:
        isi = json.load(berkas)
    if isi.get("run_id") != id_jalan:
        raise ValueError(
            f"run_id pada {path} adalah {isi.get('run_id')}, sedangkan run_id saat ini "
            f"{id_jalan}. Jalankan ulang: "
            f"python 04_validasi_silang.py {kode_model} {skenario}"
        )
    return isi["hyperparameter_terpilih"], isi.get("skor_f1_terbaik")


def sudah_ada(path_json, id_jalan, sha_skrip):
    """
    Hasil lama hanya dianggap sah bila run_id dan SHA-256 skripnya masih sama. Skrip
    04 ikut diperiksa karena definisi model diambil dari sana.
    """
    if not os.path.exists(path_json):
        return False
    with open(path_json, encoding="utf-8") as berkas:
        isi = json.load(berkas)
    return (isi.get("run_id") == id_jalan
            and isi.get("sha256_skrip") == sha_skrip["05"]
            and isi.get("sha256_skrip_04") == sha_skrip["04"])


def simpan_berkas_uji(skenario, data, id_jalan):
    """
    Menyimpan nomor baris, label biner, dan label teks asli data uji, satu kali per
    skenario. Berkas lama dicocokkan dulu dengan data uji saat ini, dan ditulis
    ulang bila run_id berubah.
    """
    folder_model = kf.folder("model")
    isi_berkas = {
        "indeks_uji": data["indeks_uji"],
        "label_uji": data["y_uji"].to_numpy().astype(np.int8),
        "label_asli_uji": data["label_uji"].to_numpy().astype(str),
    }

    # run_id dari ketiga berkas dicatat pada berkas keterangan ini.
    path_info = f"{folder_model}/info_berkas_uji_{skenario}.json"
    id_tersimpan = None
    if os.path.exists(path_info):
        with open(path_info, encoding="utf-8") as berkas:
            id_tersimpan = json.load(berkas)["run_id"]

    lengkap = all(os.path.exists(f"{folder_model}/{nama}_{skenario}.npy")
                  for nama in isi_berkas)
    if id_tersimpan == id_jalan and lengkap:
        for nama, nilai in isi_berkas.items():
            path = f"{folder_model}/{nama}_{skenario}.npy"
            if not np.array_equal(np.load(path), nilai):
                raise ValueError(f"Isi {path} berbeda dari data uji saat ini.")
        return

    for nama, nilai in isi_berkas.items():
        np.save(f"{folder_model}/{nama}_{skenario}.npy", nilai)
    with open(path_info, "w", encoding="utf-8") as berkas:
        json.dump({"run_id": id_jalan, "jumlah_baris": int(len(data["y_uji"]))},
                  berkas, indent=2)


def hitung_metrik(y, prediksi, probabilitas):
    """Menghitung seluruh metrik dan confusion matrix untuk satu kumpulan data."""
    tn, fp, fn, tp = confusion_matrix(y, prediksi, labels=[0, 1]).ravel()
    metrik = {
        "precision": float(precision_score(y, prediksi, zero_division=0)),
        "precision_terdefinisi": bool(tp + fp > 0),
        "recall": float(recall_score(y, prediksi, zero_division=0)),
        "f1": float(f1_score(y, prediksi, zero_division=0)),
        "ap": float(average_precision_score(y, probabilitas)),
        # AP model yang menebak acak kira-kira sebesar proporsi kelas serangan.
        "ap_pembanding_prevalensi": float((y == 1).mean()),
        "roc_auc": float(roc_auc_score(y, probabilitas)),
        "fpr": float(fp / (fp + tn)),
        "fnr": float(fn / (fn + tp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediksi)),
        "akurasi": float(accuracy_score(y, prediksi)),
    }
    matriks = {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    return metrik, matriks


def jalankan_kombinasi(skenario, kode_model, nama_kondisi, data, parameter, skor_cv,
                       id_jalan, sha_skrip):
    X_latih, X_uji = data["X_latih"], data["X_uji"]
    y_latih, y_uji = data["y_latih"], data["y_uji"]
    class_weight = kf.KONDISI[nama_kondisi]

    catat = kf.Pencatat()
    waktu_total = time.perf_counter()

    catat("=" * 70)
    catat(f"SKENARIO {skenario.upper()} - {kf.NAMA_MODEL[kode_model].upper()} - "
          f"KONDISI {nama_kondisi.upper()}")
    catat("=" * 70)
    catat("")
    for baris in kf.info_lingkungan():
        catat(baris)
    catat(f"run_id         : {id_jalan}")
    catat(f"SHA-256 skrip  : {sha_skrip['05']}")

    # Bobot kelas yang dihasilkan class_weight='balanced' dari data latih.
    bobot_kelas = None
    if class_weight == "balanced":
        bobot = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_latih)
        bobot_kelas = {"0": float(bobot[0]), "1": float(bobot[1])}

    catat("")
    catat("--- Konfigurasi ---")
    catat(f"Model              : {kf.NAMA_MODEL[kode_model]}")
    catat(f"Penanganan imbalance: "
          f"{'tanpa penanganan' if class_weight is None else f'class_weight = {class_weight}'}")
    if bobot_kelas is not None:
        catat(f"  bobot kelas normal   : {bobot_kelas['0']:.6f}")
        catat(f"  bobot kelas serangan : {bobot_kelas['1']:.6f}")
    catat(f"Hyperparameter     : {parameter}")
    catat(f"  diambil dari hasil validasi silang, F1 = {skor_cv:.4f}")
    catat(f"Data latih         : {kf.angka(len(X_latih))} baris")
    catat(f"Data uji           : {kf.angka(len(X_uji))} baris "
          f"(normal {kf.angka((y_uji == 0).sum())}, "
          f"serangan {kf.angka((y_uji == 1).sum())})")

    # ---------- Pelatihan ----------
    model = buat_model(kode_model, class_weight=class_weight)
    model.set_params(**parameter)

    catat("")
    catat("--- Pelatihan ---")
    waktu = time.perf_counter()
    model.fit(X_latih, y_latih)
    waktu_latih = time.perf_counter() - waktu
    catat(f"Waktu pelatihan    : {waktu_latih:.2f} detik")

    # ---------- Prediksi ----------
    waktu = time.perf_counter()
    prediksi = model.predict(X_uji)
    probabilitas = model.predict_proba(X_uji)[:, 1].astype(np.float64)
    waktu_prediksi = time.perf_counter() - waktu
    catat(f"Waktu prediksi     : {waktu_prediksi:.2f} detik")

    # ---------- Metrik ----------
    metrik, matriks = hitung_metrik(y_uji, prediksi, probabilitas)

    # Hasil 25 Oktober 2026 menghitung AP dari probabilitas float32. Nilai itu
    # dihitung lagi di sini hanya untuk keperluan skrip 10.
    metrik["ap_float32"] = float(
        average_precision_score(y_uji, probabilitas.astype(np.float32)))

    # Metrik data latih dipakai untuk memeriksa overfitting.
    waktu = time.perf_counter()
    metrik_latih, matriks_latih = hitung_metrik(
        y_latih, model.predict(X_latih), model.predict_proba(X_latih)[:, 1])
    waktu_evaluasi_latih = time.perf_counter() - waktu

    catat("")
    catat("--- Metrik pada data uji ---")
    catat(f"Precision          : {metrik['precision']:.4f}  "
          f"({kf.persen(metrik['precision'])})")
    if not metrik["precision_terdefinisi"]:
        catat("  precision tidak terdefinisi karena tidak ada prediksi serangan, "
              "dicatat sebagai 0")
    catat(f"Recall             : {metrik['recall']:.4f}  ({kf.persen(metrik['recall'])})")
    catat(f"F1-score           : {metrik['f1']:.4f}  ({kf.persen(metrik['f1'])})")
    catat(f"AP                 : {metrik['ap']:.4f}")
    catat(f"  pembanding         : {metrik['ap_pembanding_prevalensi']:.4f} "
          f"(proporsi kelas serangan pada data uji)")
    catat(f"ROC-AUC            : {metrik['roc_auc']:.4f}")
    catat(f"FPR                : {metrik['fpr']:.6f}  ({kf.persen(metrik['fpr'])})")
    catat(f"FNR                : {metrik['fnr']:.6f}  ({kf.persen(metrik['fnr'])})")
    catat(f"Balanced accuracy  : {metrik['balanced_accuracy']:.4f}  "
          f"({kf.persen(metrik['balanced_accuracy'])})")
    catat(f"Akurasi (pembanding): {metrik['akurasi']:.4f}  ({kf.persen(metrik['akurasi'])})")

    catat("")
    catat("Confusion matrix:")
    catat(f"  True Negative  (normal diprediksi normal)     : "
          f"{kf.angka(matriks['true_negative'])}")
    catat(f"  False Positive (normal diprediksi serangan)   : "
          f"{kf.angka(matriks['false_positive'])}")
    catat(f"  False Negative (serangan diprediksi normal)   : "
          f"{kf.angka(matriks['false_negative'])}")
    catat(f"  True Positive  (serangan diprediksi serangan) : "
          f"{kf.angka(matriks['true_positive'])}")

    catat("")
    catat("--- Metrik pada data latih (pemeriksaan overfitting) ---")
    for nama, label in [("precision", "Precision"), ("recall", "Recall"),
                        ("f1", "F1-score"), ("ap", "AP")]:
        catat(f"{label:<10} : latih {metrik_latih[nama]:.4f}, uji {metrik[nama]:.4f}, "
              f"selisih {metrik_latih[nama] - metrik[nama]:+.4f}")

    # ---------- Menyimpan probabilitas dan prediksi ----------
    folder_model = kf.folder("model")
    path_proba = f"{folder_model}/proba_{skenario}_{kode_model}_{nama_kondisi}.npy"
    np.save(path_proba, probabilitas)

    path_prediksi = f"{folder_model}/prediksi_{skenario}_{kode_model}_{nama_kondisi}.npy"
    np.save(path_prediksi, prediksi.astype(np.int8))

    catat("")
    catat(f"Probabilitas prediksi disimpan ke: {path_proba}")
    catat(f"Hasil prediksi disimpan ke       : {path_prediksi}")

    # ---------- Feature importance (khusus Random Forest) ----------
    path_importance = None
    if kode_model == "rf":
        importance = pd.Series(model.feature_importances_, index=kf.DAFTAR_FITUR)
        importance = importance.sort_values(ascending=False)
        path_importance = f"{folder_model}/importance_{skenario}_rf_{nama_kondisi}.csv"
        importance.rename("importance").rename_axis("fitur").to_csv(path_importance)

        catat("")
        catat("--- Sepuluh fitur dengan importance tertinggi ---")
        for urutan, (nama_fitur, nilai) in enumerate(importance.head(10).items(), start=1):
            catat(f"  {urutan:>2}. {nama_fitur:<30} {nilai:.6f}")
        catat("")
        catat(f"Peringkat seluruh fitur disimpan ke: {path_importance}")

    # ---------- Menyimpan metrik ----------
    ringkasan = {
        "run_id": id_jalan,
        "sha256_skrip": sha_skrip["05"],
        "sha256_skrip_04": sha_skrip["04"],
        "skenario": skenario,
        "kode_model": kode_model,
        "nama_model": kf.NAMA_MODEL[kode_model],
        "kondisi": nama_kondisi,
        "class_weight": class_weight,
        "bobot_kelas": bobot_kelas,
        "hyperparameter": parameter,
        "skor_f1_validasi_silang": skor_cv,
        "jumlah_data_latih": int(len(X_latih)),
        "jumlah_data_uji": int(len(X_uji)),
        "metrik": metrik,
        "confusion_matrix": matriks,
        "metrik_data_latih": metrik_latih,
        "confusion_matrix_data_latih": matriks_latih,
        "waktu_pelatihan_detik": round(waktu_latih, 2),
        "waktu_prediksi_detik": round(waktu_prediksi, 2),
        "waktu_evaluasi_data_latih_detik": round(waktu_evaluasi_latih, 2),
        "berkas_probabilitas": os.path.basename(path_proba),
        "berkas_prediksi": os.path.basename(path_prediksi),
        "berkas_importance": os.path.basename(path_importance) if path_importance else None,
        "catatan_ap": "dihitung dengan average_precision_score pada probabilitas float64",
        "lingkungan": kf.info_lingkungan(),
    }

    path_json = f"{folder_model}/metrik_{skenario}_{kode_model}_{nama_kondisi}.json"
    with open(path_json, "w", encoding="utf-8") as berkas:
        json.dump(ringkasan, berkas, indent=2, ensure_ascii=False)

    catat("")
    catat(f"Metrik disimpan ke: {path_json}")
    catat("")
    catat("=" * 70)
    catat(f"Total waktu: {time.perf_counter() - waktu_total:.2f} detik")

    catat.simpan(f"{folder_model}/hasil_05_{skenario}_{kode_model}_{nama_kondisi}.txt")
    print()


def main():
    argumen = [a for a in sys.argv[1:] if a != "--ulang"]
    ulang = "--ulang" in sys.argv

    daftar_model = [argumen[0]] if argumen else list(kf.NAMA_MODEL)
    for kode in daftar_model:
        if kode not in kf.NAMA_MODEL:
            print(f"Kode model '{kode}' tidak dikenal. Pilihan: {list(kf.NAMA_MODEL)}")
            return

    daftar_skenario = argumen[1:] if len(argumen) > 1 else list(kf.BERKAS)
    for skenario in daftar_skenario:
        if skenario not in kf.BERKAS:
            print(f"Skenario '{skenario}' tidak dikenal. Pilihan: {list(kf.BERKAS)}")
            return

    folder_model = kf.folder("model")
    waktu_awal = time.perf_counter()
    jumlah_dikerjakan = 0
    sha_skrip = {
        "04": kf.sha256_berkas(os.path.abspath(skrip_validasi.__file__)),
        "05": kf.sha256_berkas(os.path.abspath(__file__)),
    }

    for skenario in daftar_skenario:
        id_jalan = kf.run_id(skenario)
        for kode_model in daftar_model:
            # Periksa dulu kondisi mana yang masih perlu dikerjakan, agar data
            # tidak dimuat bila kedua kondisi sudah selesai sebelumnya.
            perlu = []
            for nama_kondisi in kf.KONDISI:
                path_json = (f"{folder_model}/metrik_{skenario}_{kode_model}_"
                             f"{nama_kondisi}.json")
                if sudah_ada(path_json, id_jalan, sha_skrip) and not ulang:
                    print(f"[lewati] {skenario} + {kode_model} + {nama_kondisi} "
                          f"dengan run_id {id_jalan} sudah ada.")
                else:
                    perlu.append(nama_kondisi)

            if not perlu:
                print()
                continue

            parameter, skor_cv = ambil_hyperparameter(skenario, kode_model, id_jalan)

            print(f"\nMenyiapkan data untuk {skenario} + {kode_model} ...")
            data = kf.siapkan_data(skenario)
            simpan_berkas_uji(skenario, data, id_jalan)

            for nama_kondisi in perlu:
                jalankan_kombinasi(skenario, kode_model, nama_kondisi,
                                   data, parameter, skor_cv, id_jalan, sha_skrip)
                jumlah_dikerjakan += 1

            del data

    print("=" * 70)
    print(f"Selesai. {jumlah_dikerjakan} kombinasi dikerjakan pada jalan ini.")
    print(f"Total waktu: {time.perf_counter() - waktu_awal:.2f} detik "
          f"({(time.perf_counter() - waktu_awal) / 60:.1f} menit)")


if __name__ == "__main__":
    main()
