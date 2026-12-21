"""
Pemilihan hyperparameter lewat validasi silang berstrata pada data latih, untuk enam
pasangan skenario dan model. Dijalankan pada kondisi netral. Kandidat dipilih
berdasarkan F1, sedangkan average precision (AP) hanya dicatat sebagai pemeriksaan
kepekaan. Hasil yang sudah ada dilewati bila run_id dan SHA-256 skrip ini sama.

Jalankan : python 04_validasi_silang.py <lr|dt|rf> [skenario] [--ulang]
Keluaran : hasil_v2/cv/
"""

import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import konfigurasi as kf


def buat_model(kode_model, class_weight=None):
    """
    Membuat objek model sesuai kode yang diberikan. Logistic Regression dibungkus
    pipeline bersama StandardScaler agar penskalaan dihitung ulang per lipatan.
    """
    if kode_model == "lr":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=kf.MAX_ITER_LR,
                class_weight=class_weight,
                random_state=kf.RANDOM_STATE,
            )),
        ])

    if kode_model == "dt":
        return DecisionTreeClassifier(
            class_weight=class_weight,
            random_state=kf.RANDOM_STATE,
        )

    if kode_model == "rf":
        return RandomForestClassifier(
            class_weight=class_weight,
            random_state=kf.RANDOM_STATE,
            n_jobs=-1,
        )

    raise ValueError(f"Kode model '{kode_model}' tidak dikenal. Pilihan: {list(kf.NAMA_MODEL)}")


class PencarianPerKandidat(GridSearchCV):
    """
    GridSearchCV biasa, hanya saja kandidatnya dijalankan satu per satu agar jumlah
    peringatan non-konvergensi dapat dicatat untuk tiap kandidat. Lipatan, skor, dan
    peringkatnya sama dengan GridSearchCV.
    """

    def _run_search(self, evaluate_candidates):
        self.jumlah_peringatan_ = []
        for parameter in ParameterGrid(self.param_grid):
            with warnings.catch_warnings(record=True) as tercatat:
                warnings.simplefilter("always", ConvergenceWarning)
                evaluate_candidates([parameter])
            self.jumlah_peringatan_.append(
                sum(1 for w in tercatat if issubclass(w.category, ConvergenceWarning)))


def sudah_ada(path_json, id_jalan, sha_skrip):
    """Hasil lama hanya dianggap sah bila run_id dan SHA-256 skripnya masih sama."""
    if not os.path.exists(path_json):
        return False
    with open(path_json, encoding="utf-8") as berkas:
        isi = json.load(berkas)
    return isi.get("run_id") == id_jalan and isi.get("sha256_skrip") == sha_skrip


def jalankan(skenario, kode_model, ulang=False):
    path_json = f"{kf.folder('cv')}/cv_{skenario}_{kode_model}.json"
    id_jalan = kf.run_id(skenario)
    sha_skrip = kf.sha256_berkas(os.path.abspath(__file__))

    if sudah_ada(path_json, id_jalan, sha_skrip) and not ulang:
        print(f"[lewati] Hasil untuk {skenario} + {kode_model} dengan run_id {id_jalan} "
              f"sudah ada di {path_json}.")
        print("         Tambahkan --ulang bila ingin menjalankannya kembali.\n")
        return

    catat = kf.Pencatat()
    waktu_total = time.perf_counter()

    catat("=" * 70)
    catat(f"VALIDASI SILANG - SKENARIO {skenario.upper()} - {kf.NAMA_MODEL[kode_model].upper()}")
    catat("=" * 70)
    catat("")
    for baris in kf.info_lingkungan():
        catat(baris)
    catat(f"run_id         : {id_jalan}")
    catat(f"SHA-256 skrip  : {sha_skrip}")

    # ---------- Menyiapkan data ----------
    catat("")
    catat("--- Menyiapkan data ---")
    waktu = time.perf_counter()
    data = kf.siapkan_data(skenario)
    X_latih, y_latih = data["X_latih"], data["y_latih"]
    jumlah_fitur = X_latih.shape[1]
    catat(f"Waktu siapkan  : {time.perf_counter() - waktu:.2f} detik")
    catat(f"Data latih     : {kf.angka(len(X_latih))} baris, {jumlah_fitur} fitur")
    catat(f"  kelas normal   : {kf.angka((y_latih == 0).sum())}")
    catat(f"  kelas serangan : {kf.angka((y_latih == 1).sum())} "
          f"({kf.persen((y_latih == 1).mean())})")
    catat(f"Data uji       : {kf.angka(len(data['X_uji']))} baris (tidak dipakai pada tahap ini)")

    # Data uji tidak diperlukan di sini, dilepas agar memori lebih longgar.
    del data

    # ---------- Pengaturan validasi silang ----------
    kandidat = kf.KANDIDAT[kode_model]
    jumlah_kandidat = 1
    for nilai in kandidat.values():
        jumlah_kandidat *= len(nilai)

    catat("")
    catat("--- Pengaturan validasi silang ---")
    catat(f"Model          : {kf.NAMA_MODEL[kode_model]}")
    catat(f"Kondisi        : netral, tanpa class_weight")
    catat(f"Pembagian      : StratifiedKFold({kf.JUMLAH_LIPATAN}, shuffle=True, "
          f"random_state={kf.RANDOM_STATE})")
    catat(f"Kriteria       : {kf.SCORING} pada kelas positif "
          f"(average precision dicatat sebagai pembanding)")
    catat(f"Kandidat       : {kandidat}")
    catat(f"Jumlah pelatihan yang dijalankan: {jumlah_kandidat} kandidat x "
          f"{kf.JUMLAH_LIPATAN} lipatan = {jumlah_kandidat * kf.JUMLAH_LIPATAN} kali")
    catat("")
    catat("Proses ini memakan waktu. Kemajuannya tercetak di layar selama berjalan.")

    lipatan = StratifiedKFold(
        n_splits=kf.JUMLAH_LIPATAN,
        shuffle=True,
        random_state=kf.RANDOM_STATE,
    )

    pencarian = PencarianPerKandidat(
        estimator=buat_model(kode_model, class_weight=None),
        param_grid=kandidat,
        scoring={"f1": "f1", "ap": "average_precision"},
        cv=lipatan,
        n_jobs=1,          # satu pelatihan pada satu waktu, agar hemat memori
        refit=False,       # model akhir dilatih ulang pada skrip berikutnya
        return_train_score=True,
        error_score="raise",
        verbose=2,
    )

    # ---------- Menjalankan pencarian ----------
    print()
    waktu = time.perf_counter()
    pencarian.fit(X_latih, y_latih)
    waktu_cari = time.perf_counter() - waktu

    jumlah_peringatan = sum(pencarian.jumlah_peringatan_)

    # ---------- Hasil ----------
    # Kunci tanpa nama metrik (skor_rata_rata, peringkat) adalah F1 pada lipatan
    # validasi, yaitu kriteria pemilihan. Nilai lain hanya dicatat.
    hasil = pencarian.cv_results_
    nama_lipatan = [f"split{n}" for n in range(kf.JUMLAH_LIPATAN)]
    daftar_kandidat = []
    for i in range(len(hasil["params"])):
        daftar_kandidat.append({
            "parameter": {k: (None if v is None else v) for k, v in hasil["params"][i].items()},
            "peringkat": int(hasil["rank_test_f1"][i]),
            "peringkat_ap": int(hasil["rank_test_ap"][i]),
            "skor_rata_rata": float(hasil["mean_test_f1"][i]),
            "skor_simpangan_baku": float(hasil["std_test_f1"][i]),
            "ap_rata_rata": float(hasil["mean_test_ap"][i]),
            "ap_simpangan_baku": float(hasil["std_test_ap"][i]),
            "f1_latih_rata_rata": float(hasil["mean_train_f1"][i]),
            "f1_latih_simpangan_baku": float(hasil["std_train_f1"][i]),
            "ap_latih_rata_rata": float(hasil["mean_train_ap"][i]),
            "ap_latih_simpangan_baku": float(hasil["std_train_ap"][i]),
            "f1_per_lipatan": {s: float(hasil[f"{s}_test_f1"][i]) for s in nama_lipatan},
            "ap_per_lipatan": {s: float(hasil[f"{s}_test_ap"][i]) for s in nama_lipatan},
            "waktu_latih_rata_rata_detik": float(hasil["mean_fit_time"][i]),
            "waktu_latih_simpangan_baku_detik": float(hasil["std_fit_time"][i]),
            "jumlah_peringatan_konvergensi": pencarian.jumlah_peringatan_[i],
        })
    daftar_kandidat.sort(key=lambda b: b["peringkat"])

    # Kandidat terpilih adalah peringkat pertama menurut F1. Bila ada skor yang
    # sama, diambil yang lebih dulu muncul, sama seperti aturan GridSearchCV.
    indeks_terbaik = int(np.argmin(hasil["rank_test_f1"]))
    terpilih = hasil["params"][indeks_terbaik]
    skor_terbaik = float(hasil["mean_test_f1"][indeks_terbaik])
    pilihan_ap = hasil["params"][int(np.argmin(hasil["rank_test_ap"]))]

    # Selisih F1 berpasangan per lipatan antara kandidat terpilih dan peringkat kedua.
    terbaik, kedua = daftar_kandidat[0], daftar_kandidat[1]
    selisih = {s: terbaik["f1_per_lipatan"][s] - kedua["f1_per_lipatan"][s]
               for s in nama_lipatan}
    selisih_berpasangan = {
        "kandidat_terpilih": terbaik["parameter"],
        "kandidat_peringkat_2": kedua["parameter"],
        "selisih_f1_per_lipatan": selisih,
        "rata_rata": float(np.mean(list(selisih.values()))),
        "minimum": min(selisih.values()),
        "maksimum": max(selisih.values()),
    }

    catat("")
    catat("--- Hasil validasi silang ---")
    catat(f"Waktu pencarian: {waktu_cari:.2f} detik ({waktu_cari / 60:.1f} menit)")
    catat("")
    catat("Skor F1 rata-rata untuk setiap kandidat, diurutkan dari yang terbaik:")
    for b in daftar_kandidat:
        nilai = ", ".join(f"{k} = {v}" for k, v in b["parameter"].items())
        catat(f"  {b['peringkat']}. {nilai:<28} "
              f"F1 = {b['skor_rata_rata']:.4f} "
              f"(simpangan baku {b['skor_simpangan_baku']:.4f}, "
              f"rata-rata {b['waktu_latih_rata_rata_detik']:.1f} detik per pelatihan)")

    catat("")
    catat("Nilai pendamping setiap kandidat:")
    for b in daftar_kandidat:
        nilai = ", ".join(f"{k} = {v}" for k, v in b["parameter"].items())
        catat(f"  {b['peringkat']}. {nilai:<28} "
              f"AP = {b['ap_rata_rata']:.4f}, "
              f"F1 latih = {b['f1_latih_rata_rata']:.4f}, "
              f"AP latih = {b['ap_latih_rata_rata']:.4f}, "
              f"peringatan konvergensi = {b['jumlah_peringatan_konvergensi']}")

    catat("")
    catat(f"Hyperparameter terpilih : {terpilih}")
    catat(f"Skor F1 terbaik         : {skor_terbaik:.4f}")
    catat(f"Pilihan bila memakai AP : {pilihan_ap} "
          f"({'sama' if pilihan_ap == terpilih else 'berbeda'}, hanya sebagai pembanding)")
    catat("Selisih F1 dengan peringkat kedua per lipatan: "
          + ", ".join(f"{s:+.6f}" for s in selisih.values()))
    catat(f"  rata-rata {selisih_berpasangan['rata_rata']:+.6f}, "
          f"minimum {selisih_berpasangan['minimum']:+.6f}, "
          f"maksimum {selisih_berpasangan['maksimum']:+.6f}")

    if jumlah_peringatan > 0:
        catat("")
        catat(f"Peringatan non-konvergensi: {jumlah_peringatan} kali.")
        catat(f"Nilai max_iter saat ini adalah {kf.MAX_ITER_LR}. Bila peringatan masih")
        catat("muncul, nilai tersebut perlu dinaikkan dan prosedur dijalankan ulang.")
    elif kode_model == "lr":
        catat("")
        catat(f"Tidak ada peringatan non-konvergensi dengan max_iter = {kf.MAX_ITER_LR}.")

    # ---------- Simpan ----------
    ringkasan = {
        "run_id": id_jalan,
        "sha256_skrip": sha_skrip,
        "skenario": skenario,
        "kode_model": kode_model,
        "nama_model": kf.NAMA_MODEL[kode_model],
        "kondisi_validasi": "netral, tanpa class_weight",
        "kriteria_pemilihan": kf.SCORING,
        "jumlah_lipatan": kf.JUMLAH_LIPATAN,
        "random_state": kf.RANDOM_STATE,
        "jumlah_data_latih": int(len(X_latih)),
        "jumlah_fitur": jumlah_fitur,
        "kandidat_diuji": {k: list(v) for k, v in kandidat.items()},
        "hasil_setiap_kandidat": daftar_kandidat,
        "hyperparameter_terpilih": terpilih,
        "skor_f1_terbaik": skor_terbaik,
        "pilihan_menurut_ap": pilihan_ap,
        "selisih_berpasangan": selisih_berpasangan,
        "waktu_pencarian_detik": waktu_cari,
        "jumlah_peringatan_konvergensi": jumlah_peringatan,
        "max_iter_logistic_regression": kf.MAX_ITER_LR if kode_model == "lr" else None,
        "lingkungan": kf.info_lingkungan(),
    }

    with open(path_json, "w", encoding="utf-8") as berkas:
        json.dump(ringkasan, berkas, indent=2, ensure_ascii=False)

    catat("")
    catat(f"Hyperparameter terpilih disimpan ke: {path_json}")
    catat("")
    catat("=" * 70)
    catat(f"Total waktu: {time.perf_counter() - waktu_total:.2f} detik")

    catat.simpan(f"{kf.folder('cv')}/hasil_04_validasi_silang_{skenario}_{kode_model}.txt")
    print()


def main():
    argumen = [a for a in sys.argv[1:] if a != "--ulang"]
    ulang = "--ulang" in sys.argv

    if not argumen:
        print(__doc__)
        print(f"Kode model yang tersedia : {list(kf.NAMA_MODEL)}")
        print(f"Skenario yang tersedia   : {list(kf.BERKAS)}")
        return

    kode_model = argumen[0]
    if kode_model not in kf.NAMA_MODEL:
        print(f"Kode model '{kode_model}' tidak dikenal. Pilihan: {list(kf.NAMA_MODEL)}")
        return

    daftar_skenario = argumen[1:] if len(argumen) > 1 else list(kf.BERKAS)
    for skenario in daftar_skenario:
        if skenario not in kf.BERKAS:
            print(f"Skenario '{skenario}' tidak dikenal. Pilihan: {list(kf.BERKAS)}")
            return

    for skenario in daftar_skenario:
        jalankan(skenario, kode_model, ulang=ulang)


if __name__ == "__main__":
    main()
