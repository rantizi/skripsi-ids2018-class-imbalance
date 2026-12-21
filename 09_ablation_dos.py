"""
Melatih ulang model skenario DoS tanpa fitur tertentu. Split dan hyperparameter sama
dengan eksperimen utama. Varian semua_fitur dijalankan lebih dulu dan harus menghasilkan
metrik yang sama dengan eksperimen utama.

Jalankan : python 09_ablation_dos.py
Keluaran : hasil_v2/tambahan/ablation_dos/
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import fungsi_tambahan as ft
import konfigurasi as kf

SKENARIO = "DoS"
VARIAN = {"semua_fitur": [], **kf.FITUR_ABLATION_DOS}

# AP Random Forest dapat berubah tipis antar pengulangan karena urutan penjumlahan pohon.
# Batas ini berlaku untuk AP dari float64 dan float32. Nilai lain harus sama persis.
TOLERANSI_AP_RF = 1e-5


def periksa_semua_fitur(kode_model, kondisi, hasil, prediksi, skor, y_uji, artefak, catat):
    """Menghentikan skrip bila varian semua_fitur berbeda dari eksperimen utama."""
    utama = ft.metrik_utama(SKENARIO, kode_model, kondisi)
    ap_32 = float(average_precision_score(y_uji, skor.astype(np.float32)))
    ap_32_utama = ft.baca_metrik_utama(SKENARIO, kode_model, kondisi)["metrik"]["ap_float32"]
    selisih_ap = abs(hasil["ap"] - utama["ap"])
    selisih_ap_32 = abs(ap_32 - ap_32_utama)
    batas_ap = TOLERANSI_AP_RF if kode_model == "rf" else 0

    cocok = (all(hasil[n] == utama[n] for n in ft.NAMA_JUMLAH)
             and all(abs(hasil[n] - utama[n]) <= 1e-12
                     for n in ["precision", "recall", "f1", "fpr", "fnr"])
             and np.array_equal(prediksi, artefak[(kode_model, kondisi)]["prediksi"])
             and selisih_ap_32 <= batas_ap and selisih_ap <= batas_ap)
    if not cocok:
        raise ValueError(f"semua_fitur {kode_model} {kondisi} berbeda dari eksperimen "
                         f"utama: {hasil} dibandingkan {utama}. Proses dihentikan.")
    catat(f"  semua_fitur {kode_model} {kondisi}: sama dengan eksperimen utama "
          f"(selisih AP float64 {selisih_ap:.1e}, float32 {selisih_ap_32:.1e})")


def main():
    catat = kf.Pencatat()
    waktu_total = time.perf_counter()
    folder = ft.folder_analisis("ablation_dos")
    id_jalan = ft.pembuka(
        catat, "PENGHAPUSAN FITUR PADA SKENARIO DOS",
        "Penurunan kinerja setelah sebuah fitur dihapus menunjukkan bahwa model",
        "mengandalkan fitur tersebut. Hal itu saja tidak membuktikan bahwa fitur tersebut",
        "merupakan artefak dataset.")
    catat("")

    data = kf.siapkan_data(SKENARIO)
    artefak = ft.muat_artefak(SKENARIO, data)
    catat(f"Artefak {SKENARIO}: urutan baris cocok dengan split tersimpan")
    y_latih, y_uji = data["y_latih"], data["y_uji"]

    hasil, per_label, importance = [], [], []
    for varian, dihapus in VARIAN.items():
        waktu = time.perf_counter()
        fitur = [f for f in kf.DAFTAR_FITUR if f not in dihapus]
        X_latih, X_uji = data["X_latih"][fitur], data["X_uji"][fitur]
        catat("")
        catat(f"{varian}: {len(fitur)} fitur, dihapus {dihapus if dihapus else 'tidak ada'}")

        for kode_model in kf.NAMA_MODEL:
            for kondisi in kf.KONDISI:
                model = ft.latih_model(SKENARIO, kode_model, kondisi, X_latih, y_latih)
                prediksi = model.predict(X_uji)
                skor = model.predict_proba(X_uji)[:, 1]
                metrik = ft.hitung_metrik(y_uji, prediksi, skor)
                if varian == "semua_fitur":
                    periksa_semua_fitur(kode_model, kondisi, metrik, prediksi, skor, y_uji,
                                        artefak, catat)

                kunci = {"skenario": SKENARIO, "varian": varian, "kode_model": kode_model,
                         "kondisi": kondisi}
                hasil.append({**kunci, "jumlah_fitur": len(fitur), **metrik})
                per_label += [{**kunci, **b} for b in ft.recall_per_label(
                    data["label_uji"], prediksi, SKENARIO)]
                if kode_model == "rf":
                    nilai = pd.Series(model.feature_importances_, index=fitur)
                    nilai = nilai.sort_values(ascending=False)
                    importance += [{**kunci, "peringkat": i, "fitur": n, "importance": float(v)}
                                   for i, (n, v) in enumerate(nilai.items(), start=1)]
                del model
        catat(f"  selesai dalam {time.perf_counter() - waktu:.2f} detik")

    tabel = pd.DataFrame(hasil)
    tabel[ft.NAMA_METRIK] = tabel[ft.NAMA_METRIK].astype(float)
    tabel_label = pd.DataFrame(per_label)
    tabel_importance = pd.DataFrame(importance)

    # Selisih terhadap semua_fitur untuk model dan kondisi yang sama.
    kunci = ["kode_model", "kondisi"]
    kolom = ft.NAMA_METRIK + ft.NAMA_JUMLAH
    acuan = tabel[tabel["varian"] == "semua_fitur"].set_index(kunci)[kolom]
    selisih = tabel[["skenario", "varian"] + kunci].copy()
    pasangan = acuan.loc[pd.MultiIndex.from_frame(tabel[kunci])].reset_index(drop=True)
    selisih[kolom] = tabel[kolom] - pasangan
    selisih = selisih[selisih["varian"] != "semua_fitur"]

    for kode_model, nama_model in kf.NAMA_MODEL.items():
        catat.garis(f"METRIK DATA UJI - {nama_model.upper()}")
        dipilih = tabel[tabel["kode_model"] == kode_model]
        ft.cetak_tabel(catat, dipilih.drop(columns=["skenario", "kode_model", "akurasi",
                                                    "balanced_accuracy"]))
        catat("")
        catat("Selisih terhadap semua_fitur:")
        ft.cetak_tabel(catat, selisih[selisih["kode_model"] == kode_model].drop(
            columns=["skenario", "kode_model"]), desimal=6)

    catat.garis("RECALL PER LABEL SERANGAN ASLI")
    ft.cetak_tabel(catat, tabel_label.drop(columns="skenario"))

    catat.garis("SEPULUH FITUR DENGAN IMPORTANCE TERTINGGI (RANDOM FOREST)")
    for kondisi in kf.KONDISI:
        for varian in VARIAN:
            dipilih = tabel_importance[(tabel_importance["kondisi"] == kondisi)
                                       & (tabel_importance["varian"] == varian)].head(10)
            catat("")
            catat(f"{varian}, {kondisi}:")
            for _, b in dipilih.iterrows():
                catat(f"  {b['peringkat']:>2}. {b['fitur']:<28} "
                      f"{ft.angka_desimal(b['importance'])}")

    for nama, isi in [("ablation_metrik", tabel), ("ablation_selisih", selisih),
                      ("ablation_recall_per_label", tabel_label),
                      ("ablation_importance_rf", tabel_importance)]:
        ft.simpan_csv(f"{folder}/{nama}.csv", isi, id_jalan)
    ft.simpan_json(f"{folder}/ablation_dos.json", {
        "varian": VARIAN, "semua_fitur_sama_dengan_eksperimen_utama": True,
        "hasil": hasil, "recall_per_label": per_label,
    }, id_jalan, __file__)

    catat.garis("SELESAI")
    catat(f"Total waktu: {time.perf_counter() - waktu_total:.2f} detik")
    catat.simpan(f"{folder}/hasil_09_ablation_dos.txt")


if __name__ == "__main__":
    main()
