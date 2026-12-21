"""
Pembanding sederhana pada data uji dan recall per label serangan asli. Tidak ada
model yang dilatih. Prediksi model diambil dari hasil skrip 05.

Jalankan : python 07_baseline_dan_subkategori.py
Keluaran : hasil_v2/tambahan/baseline/
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import fungsi_tambahan as ft
import konfigurasi as kf


def hitung_baseline(skenario, y_uji):
    """Metrik untuk aturan yang selalu menebak normal dan selalu menebak serangan."""
    baris = []
    for nama, tebakan in [("selalu normal", 0), ("selalu serangan", 1)]:
        hasil = ft.hitung_metrik(y_uji, np.full(len(y_uji), tebakan))
        del hasil["ap"]
        baris.append({"skenario": skenario, "aturan": nama, **hasil})
    return baris


def hitung_skor_acak(skenario, y_uji):
    """AP dari skor acak seragam untuk tiap seed, disandingkan dengan prevalensi."""
    prevalensi = float((y_uji == 1).mean())
    baris = []
    for seed in kf.SEED_SKOR_ACAK:
        skor = np.random.default_rng(seed).random(len(y_uji))
        baris.append({"skenario": skenario, "seed": seed, "prevalensi": prevalensi,
                      "ap_skor_acak": float(average_precision_score(y_uji, skor))})
    return baris


def hitung_subkategori(skenario, data, artefak):
    """Recall per label serangan asli dan jumlah trafik normal yang ikut ditandai."""
    label = data["label_uji"].to_numpy().astype(str)
    baris = []
    for (kode_model, kondisi), isi in artefak.items():
        kunci = {"skenario": skenario, "model": kf.NAMA_MODEL[kode_model],
                 "kondisi": kondisi}
        for b in ft.recall_per_label(label, isi["prediksi"], skenario):
            baris.append({**kunci, **b})
        normal = label == kf.LABEL_NORMAL
        baris.append({**kunci, "label": kf.LABEL_NORMAL, "jumlah_uji": int(normal.sum()),
                      "fp": int((isi["prediksi"][normal] == 1).sum())})
    return baris


def main():
    catat = kf.Pencatat()
    waktu_total = time.perf_counter()
    folder = ft.folder_analisis("baseline")
    id_jalan = ft.pembuka(
        catat, "BASELINE SEDERHANA DAN RECALL PER LABEL SERANGAN",
        "Seluruh angka dihitung pada data uji. Tidak ada model yang dilatih.")

    baseline, acak, subkategori = [], [], []
    for skenario in kf.BERKAS:
        data = kf.siapkan_data(skenario)
        y_uji = data["y_uji"].to_numpy()
        baseline += hitung_baseline(skenario, y_uji)
        acak += hitung_skor_acak(skenario, y_uji)
        artefak = ft.muat_artefak(skenario, data)
        catat(f"Artefak {skenario}: urutan baris cocok dengan split tersimpan")
        if skenario == "DoS":
            subkategori += hitung_subkategori(skenario, data, artefak)
        del data, artefak

    tabel_baseline = pd.DataFrame(baseline)
    tabel_acak = pd.DataFrame(acak)
    ringkas_acak = (tabel_acak.groupby(["skenario", "prevalensi"], sort=False)
                    ["ap_skor_acak"].agg(rata_rata="mean", minimum="min", maksimum="max")
                    .reset_index())
    tabel_sub = pd.DataFrame(subkategori)

    catat.garis("1. ATURAN SEDERHANA")
    ft.cetak_tabel(catat, tabel_baseline)
    catat("")
    catat("N/A berarti precision tidak terdefinisi karena tidak ada prediksi serangan.")

    catat.garis("2. AP TANPA KEMAMPUAN MEMBEDAKAN")
    ft.cetak_tabel(catat, ringkas_acak, desimal=6)
    catat("")
    catat(f"Skor acak seragam diulang dengan seed {kf.SEED_SKOR_ACAK}.")
    catat("Prevalensi adalah nilai harapan AP skor acak, bukan nilai yang selalu tepat.")

    catat.garis("3. RECALL PER LABEL SERANGAN ASLI (DOS)")
    serangan = tabel_sub[tabel_sub["label"] != kf.LABEL_NORMAL]
    normal = tabel_sub[tabel_sub["label"] == kf.LABEL_NORMAL]
    ft.cetak_tabel(catat, serangan[["model", "kondisi", "label", "jumlah_uji", "tp",
                                    "fn", "recall"]], kolom_jumlah=["tp", "fn"])
    catat("")
    catat("Trafik normal yang ditandai sebagai serangan (sama dengan FP eksperimen utama):")
    ft.cetak_tabel(catat, normal[["model", "kondisi", "jumlah_uji", "fp"]],
                   kolom_jumlah=["fp"])

    ft.simpan_csv(f"{folder}/baseline_sederhana.csv", tabel_baseline, id_jalan)
    ft.simpan_csv(f"{folder}/ap_skor_acak.csv", tabel_acak, id_jalan)
    ft.simpan_csv(f"{folder}/recall_per_label_dos.csv", tabel_sub, id_jalan)
    ft.simpan_json(f"{folder}/baseline.json", {
        "baseline_sederhana": baseline,
        "ap_skor_acak": ringkas_acak.to_dict("records"),
        "recall_per_label_dos": subkategori,
    }, id_jalan, __file__)

    catat.garis("SELESAI")
    catat(f"Total waktu: {time.perf_counter() - waktu_total:.2f} detik")
    catat.simpan(f"{folder}/hasil_07_baseline.txt")


if __name__ == "__main__":
    main()
