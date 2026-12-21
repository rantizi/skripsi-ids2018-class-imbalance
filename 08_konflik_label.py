"""
Mencari baris yang nilai ke-77 fiturnya sama persis tetapi labelnya berbeda. Baris
seperti itu tidak dapat dipisahkan oleh model apa pun yang hanya melihat fitur.

Pemeriksaan dijalankan dua kali: pada nilai asli, dan setelah fitur diubah ke float32
seperti yang dilakukan scikit-learn saat melatih pohon keputusan. Tidak ada model yang
dilatih dan tidak ada baris dataset yang dihapus.

Jalankan : python 08_konflik_label.py
Keluaran : hasil_v2/tambahan/konflik_label/
"""

import time

import numpy as np
import pandas as pd
from pandas.util import hash_array

import fungsi_tambahan as ft
import konfigurasi as kf

VERSI = {"nilai_asli": False, "float32": True}

# Banyaknya kelompok contoh yang disimpan untuk dilihat langsung.
JUMLAH_CONTOH = 20

# Bilangan ganjil besar untuk menggabungkan hash antarkolom.
PENGALI_HASH = np.uint64(1099511628211)


def ambil_kolom(X, nama, sebagai_float32):
    """Mengambil satu kolom. Nilai -0.0 disamakan dengan 0.0."""
    nilai = X[nama].to_numpy()
    if sebagai_float32:
        nilai = nilai.astype(np.float32)
    if nilai.dtype.kind == "f":
        nilai = np.where(nilai == 0, nilai.dtype.type(0), nilai)
    return nilai


def hitung_hash(X, sebagai_float32):
    """Menghitung satu hash 64 bit untuk tiap baris."""
    kunci = np.zeros(len(X), dtype=np.uint64)
    for nama in X.columns:
        kunci = kunci * PENGALI_HASH + hash_array(ambil_kolom(X, nama, sebagai_float32))
    return kunci


def kelompokkan(X, sebagai_float32):
    """
    Memberi nomor kelompok yang sama pada baris yang seluruh fiturnya sama. Hash hanya
    dipakai untuk mendekatkan baris, sedangkan keanggotaan kelompok ditentukan oleh
    perbandingan nilai persis. Mengembalikan nomor kelompok dan jumlah benturan hash.
    """
    kunci = hitung_hash(X, sebagai_float32)
    urutan = np.argsort(kunci, kind="stable")
    sama_hash = kunci[urutan][1:] == kunci[urutan][:-1]

    sama_isi = sama_hash.copy()
    for nama in X.columns:
        nilai = ambil_kolom(X, nama, sebagai_float32)[urutan]
        sama_isi &= nilai[1:] == nilai[:-1]

    # Benturan: hash sama tetapi isinya berbeda. Baris pada hash tersebut diurutkan
    # ulang menurut isinya agar baris yang sama kembali berdampingan.
    benturan = sama_hash & ~sama_isi
    nomor_hash = np.cumsum(np.r_[True, ~sama_hash])
    for nomor in np.unique(nomor_hash[1:][benturan]):
        awal, akhir = np.searchsorted(nomor_hash, [nomor, nomor + 1])
        baris = urutan[awal:akhir]
        potongan = X.iloc[baris]
        matriks = np.column_stack([
            ambil_kolom(potongan, nama, sebagai_float32).astype(np.float64)
            for nama in X.columns])
        _, isi = np.unique(matriks, axis=0, return_inverse=True)
        susunan = np.argsort(isi, kind="stable")
        urutan[awal:akhir] = baris[susunan]
        sama_isi[awal:akhir - 1] = np.diff(isi[susunan]) == 0

    kelompok = np.empty(len(X), dtype=np.int64)
    kelompok[urutan] = np.cumsum(np.r_[0, ~sama_isi])
    return kelompok, int(benturan.sum())


def hitung_isi(kelompok, kode, jumlah_kelompok, jumlah_kode):
    """Tabel jumlah baris per kelompok (baris) dan per label (kolom)."""
    gabungan = np.bincount(kelompok * jumlah_kode + kode,
                           minlength=jumlah_kelompok * jumlah_kode)
    return gabungan.reshape(jumlah_kelompok, jumlah_kode)


def periksa_seluruh_data(skenario, versi, kelompok, benturan, label, daftar_label):
    """Ringkasan kelompok pada seluruh data, data latih dan data uji digabung."""
    kode = pd.Categorical(label, categories=daftar_label).codes.astype(np.int64)
    isi = hitung_isi(kelompok, kode, int(kelompok.max()) + 1, len(daftar_label))
    banyak_label = (isi > 0).sum(axis=1) > 1
    berlawanan = (isi[:, 0] > 0) & (isi[:, 1:].sum(axis=1) > 0)
    berulang = (isi > 1).any(axis=1)

    umum = {
        "skenario": skenario, "versi": versi, "jumlah_baris": len(kelompok),
        "vektor_berbeda": len(isi), "benturan_hash": benturan,
        "kelompok_lebih_dari_satu_label": int(banyak_label.sum()),
        "kelompok_normal_dan_serangan": int(berlawanan.sum()),
        "kelompok_label_sama_berulang": int(berulang.sum()),
    }
    per_label = []
    bagian = [(nama, [i]) for i, nama in enumerate(daftar_label)]
    bagian.append(("seluruh serangan", list(range(1, len(daftar_label)))))
    for nama, kolom in bagian:
        total = int(isi[:, kolom].sum())
        terlibat = int(isi[banyak_label][:, kolom].sum())
        per_label.append({
            "skenario": skenario, "versi": versi, "label": nama, "jumlah_baris": total,
            "punya_kembaran_label_lain": terlibat, "porsi": terlibat / total,
            "punya_kembaran_kelas_lawan": int(isi[berlawanan][:, kolom].sum()),
        })
    return umum, per_label, banyak_label


def periksa_menurut_split(skenario, versi, kelompok, y, label, indeks_latih, indeks_uji):
    """
    Kembaran kelas lawan di dalam data latih, disandingkan dengan kesalahan Decision
    Tree pada data latih di eksperimen utama, lalu kembaran data uji di data latih.
    """
    latih = hitung_isi(kelompok[indeks_latih], y[indeks_latih],
                       int(kelompok.max()) + 1, 2)
    normal, serangan = latih[:, 0], latih[:, 1]

    # Kesalahan pohon yang memisahkan semua vektor berbeda: tiap vektor diberi kelas
    # dengan bobot terbesar, dan bobot yang sama besar jatuh ke kelas normal.
    n_normal, n_serangan = normal.sum(), serangan.sum()
    tebakan_netral = serangan > normal
    tebakan_balanced = serangan * n_normal > normal * n_serangan

    utama = {kondisi: ft.baca_metrik_utama(skenario, "dt", kondisi)
             ["confusion_matrix_data_latih"] for kondisi in kf.KONDISI}
    baris = []
    for nama, kembaran, hitungan, acuan in [
        ("DT netral, FN data latih", serangan[normal > 0].sum(),
         serangan[~tebakan_netral].sum(), utama["netral"]["false_negative"]),
        ("DT netral, FP data latih", normal[serangan > 0].sum(),
         normal[tebakan_netral].sum(), utama["netral"]["false_positive"]),
        ("DT balanced, FP data latih", normal[serangan > 0].sum(),
         normal[tebakan_balanced].sum(), utama["balanced"]["false_positive"]),
        ("DT balanced, FN data latih", serangan[normal > 0].sum(),
         serangan[~tebakan_balanced].sum(), utama["balanced"]["false_negative"]),
    ]:
        baris.append({
            "skenario": skenario, "versi": versi, "butir": nama,
            "eksperimen_utama": int(acuan), "baris_punya_kembaran": int(kembaran),
            "selisih_kembaran": int(acuan - kembaran),
            "kesalahan_tak_terhindarkan": int(hitungan),
            "selisih_tak_terhindarkan": int(acuan - hitungan),
        })

    # Data uji yang vektornya sudah muncul pada data latih dengan kelas lawan.
    kelompok_uji, y_uji = kelompok[indeks_uji], y[indeks_uji]
    lawan = np.where(y_uji == 1, normal[kelompok_uji], serangan[kelompok_uji]) > 0
    uji = []
    for nama in [kf.LABEL_NORMAL] + kf.LABEL_SERANGAN[skenario]:
        dipilih = label[indeks_uji] == nama
        uji.append({"skenario": skenario, "versi": versi, "label": nama,
                    "jumlah_uji": int(dipilih.sum()),
                    "kembaran_lawan_di_data_latih": int(lawan[dipilih].sum()),
                    "porsi": float(lawan[dipilih].mean())})
    return baris, uji, lawan


def hitung_diagnostik(skenario, versi, y_uji, lawan, artefak):
    """Metrik uji tanpa baris yang punya kembaran kelas lawan di data latih."""
    sisa = ~lawan
    baris = []
    for (kode_model, kondisi), isi in artefak.items():
        hasil = ft.hitung_metrik(y_uji[sisa], isi["prediksi"][sisa], isi["skor"][sisa])
        utama = ft.metrik_utama(skenario, kode_model, kondisi)
        data = {"skenario": skenario, "versi": versi, "model": kf.NAMA_MODEL[kode_model],
                "kondisi": kondisi,
                "normal_dikeluarkan": int((lawan & (y_uji == 0)).sum()),
                "serangan_dikeluarkan": int((lawan & (y_uji == 1)).sum())}
        for nama in ft.NAMA_METRIK:
            data[nama] = hasil[nama]
        for nama in ft.NAMA_METRIK:
            data[f"{nama}_utama"] = utama[nama]
        baris.append(data)
    return baris


def simpan_contoh(path, X, label, kelompok, banyak_label, indeks_latih, id_jalan):
    """Menyimpan kelompok konflik pertama menurut urutan baris dataset."""
    nomor_baris = np.flatnonzero(banyak_label[kelompok])
    terpilih = pd.unique(kelompok[nomor_baris])[:JUMLAH_CONTOH]
    bagian = np.full(len(X), "uji", dtype=object)
    bagian[indeks_latih] = "latih"

    potongan = []
    for urutan, nomor in enumerate(terpilih, start=1):
        baris = nomor_baris[kelompok[nomor_baris] == nomor]
        tabel = X.iloc[baris].copy()
        tabel.insert(0, "kelompok", urutan)
        tabel.insert(1, "nomor_baris", baris)
        tabel.insert(2, "bagian", bagian[baris])
        tabel.insert(3, "label", label[baris])
        tabel["run_id"] = id_jalan
        potongan.append(tabel)
    contoh = pd.concat(potongan) if potongan else pd.DataFrame(columns=["kelompok"])
    contoh.to_csv(path, index=False)
    return len(terpilih)


def main():
    catat = kf.Pencatat()
    waktu_total = time.perf_counter()
    folder = ft.folder_analisis("konflik_label")
    id_jalan = ft.pembuka(
        catat, "BARIS DENGAN FITUR SAMA TETAPI LABEL BERBEDA",
        "Tidak ada model yang dilatih dan tidak ada baris dataset yang dihapus.")
    catat("")

    umum, per_label, split, uji, diagnostik = [], [], [], [], []
    for skenario in kf.BERKAS:
        lengkap = ft.muat_data_lengkap(skenario)
        X = lengkap["X"]
        indeks_latih, indeks_uji = lengkap["indeks_latih"], lengkap["indeks_uji"]
        y = lengkap["y"].to_numpy()
        label = lengkap["label"].to_numpy().astype(str)
        daftar_label = [kf.LABEL_NORMAL] + kf.LABEL_SERANGAN[skenario]
        artefak = ft.muat_artefak(skenario, {
            "y_uji": lengkap["y"].iloc[indeks_uji], "indeks_uji": indeks_uji,
            "label_uji": lengkap["label"].iloc[indeks_uji]})
        catat(f"Artefak {skenario}: urutan baris cocok dengan split tersimpan")

        for versi, sebagai_float32 in VERSI.items():
            waktu = time.perf_counter()
            kelompok, benturan = kelompokkan(X, sebagai_float32)
            a, b, banyak_label = periksa_seluruh_data(
                skenario, versi, kelompok, benturan, label, daftar_label)
            c, d, lawan = periksa_menurut_split(
                skenario, versi, kelompok, y, label, indeks_latih, indeks_uji)
            umum.append(a)
            per_label += b
            split += c
            uji += d
            diagnostik += hitung_diagnostik(skenario, versi, y[indeks_uji], lawan, artefak)
            if not sebagai_float32:
                jumlah = simpan_contoh(f"{folder}/contoh_konflik_{skenario}.csv", X, label,
                                       kelompok, banyak_label, indeks_latih,
                                       id_jalan[skenario])
                catat(f"{skenario}: {jumlah} kelompok contoh disimpan")
            catat(f"{skenario}, {versi}: selesai dalam "
                  f"{time.perf_counter() - waktu:.2f} detik")
        del lengkap, X, artefak

    tabel = {nama: pd.DataFrame(isi) for nama, isi in [
        ("ringkasan_kelompok", umum), ("per_label", per_label),
        ("penjelasan_data_latih", split), ("kembaran_data_uji", uji),
        ("diagnostik_metrik_uji", diagnostik)]}

    catat.garis("1. KELOMPOK BARIS DENGAN FITUR SAMA (SELURUH DATA)")
    ft.cetak_tabel(catat, tabel["ringkasan_kelompok"].drop(
        columns=["kelompok_label_sama_berulang"]))
    catat("")
    for b in umum:
        catat(f"{b['skenario']}, {b['versi']}: kelompok yang memuat label sama lebih dari "
              f"satu kali = {kf.angka(b['kelompok_label_sama_berulang'])}")
    catat("Pada nilai asli jumlah tersebut seharusnya nol, karena dataset sudah bebas dari")
    catat("duplikasi baris beserta labelnya.")

    catat.garis("2. BARIS YANG TERLIBAT PER LABEL ASLI (SELURUH DATA)")
    ft.cetak_tabel(catat, tabel["per_label"])

    catat.garis("3. DIBANDINGKAN DENGAN KESALAHAN DECISION TREE PADA DATA LATIH")
    ft.cetak_tabel(catat, tabel["penjelasan_data_latih"])
    catat("")
    catat("baris_punya_kembaran       : baris kelas itu pada data latih yang vektornya juga")
    catat("                             ada pada kelas lawan di data latih")
    catat("kesalahan_tak_terhindarkan : kesalahan pohon yang sudah memisahkan seluruh vektor")
    catat("                             berbeda, dihitung langsung dari isi kelompok")
    catat("")
    for b in split:
        if b["selisih_tak_terhindarkan"] == 0:
            putusan = "sama persis dengan kesalahan tak terhindarkan"
        else:
            putusan = (f"TIDAK sama dengan kesalahan tak terhindarkan, selisih "
                       f"{kf.angka(b['selisih_tak_terhindarkan'])} baris")
        catat(f"{b['skenario']}, {b['versi']}, {b['butir']}: {putusan}")

    catat.garis("4. DATA UJI YANG VEKTORNYA ADA DI DATA LATIH DENGAN KELAS LAWAN")
    ft.cetak_tabel(catat, tabel["kembaran_data_uji"])

    catat.garis("5. DIAGNOSTIK: METRIK TANPA BARIS KEMBARAN PADA DATA UJI")
    catat("HANYA DIAGNOSTIK. Tabel ini memakai sebagian data uji dan tidak menggantikan")
    catat("hasil utama. Kolom berakhiran _utama adalah metrik pada seluruh data uji.")
    catat("")
    ft.cetak_tabel(catat, tabel["diagnostik_metrik_uji"])

    for nama, isi in tabel.items():
        ft.simpan_csv(f"{folder}/{nama}.csv", isi, id_jalan)
    ft.simpan_json(f"{folder}/konflik_label.json", {
        "ringkasan_kelompok": umum, "per_label": per_label,
        "penjelasan_data_latih": split, "kembaran_data_uji": uji,
        "diagnostik_metrik_uji": diagnostik,
    }, id_jalan, __file__)

    catat.garis("SELESAI")
    catat(f"Total waktu: {time.perf_counter() - waktu_total:.2f} detik")
    catat.simpan(f"{folder}/hasil_08_konflik_label.txt")


if __name__ == "__main__":
    main()
