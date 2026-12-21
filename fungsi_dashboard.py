"""
Fungsi dashboard yang tidak memerlukan Streamlit: membaca dan memeriksa berkas hasil,
menyaring tabel, menyiapkan isi tabel dan diagram, serta menghitung prevalensi.

Seluruh angka berasal dari berkas hasil skrip 05 dan ringkasannya. Tidak ada model yang dilatih.
Diimpor oleh skrip lain, tidak dijalankan langsung.
"""

import json
import os
import re
from datetime import datetime

import pandas as pd

import konfigurasi as kf

METRIK = os.path.join("ringkasan", "ringkasan_metrik.csv")
CONFUSION = os.path.join("ringkasan", "ringkasan_confusion_matrix.csv")
KONDISI = os.path.join("ringkasan", "perbandingan_kondisi.csv")
CV = os.path.join("ringkasan", "ringkasan_cv_lengkap.csv")
PERINGKAT = os.path.join("ringkasan", "perbandingan_importance.csv")


def berkas_importance(skenario, kondisi):
    return os.path.join("model", f"importance_{skenario}_rf_{kondisi}.csv")


KOLOM_LIPATAN = [f"f1_split{i}" for i in range(kf.JUMLAH_LIPATAN)]
KOLOM_JUMLAH = ["true_negative", "false_positive", "false_negative", "true_positive"]
KOLOM_METRIK = ["precision", "recall", "f1", "fpr", "fnr", "ap"]
KOLOM_PERINGKAT = [f"{s}_{k}_peringkat" for s in kf.BERKAS for k in kf.KONDISI]

# Berkas yang diperlukan dashboard beserta kolom yang harus ada di dalamnya.
BERKAS_WAJIB = {
    METRIK: ["skenario", "model", "kondisi", "hyperparameter", *KOLOM_METRIK,
             "ap_pembanding_prevalensi", "precision_terdefinisi", "run_id"],
    CONFUSION: ["skenario", "model", "kondisi", *KOLOM_JUMLAH, "run_id"],
    KONDISI: ["skenario", "model", "precision_selisih", "recall_selisih", "f1_selisih",
              "fpr_selisih", "ap_selisih", "false_positive_selisih_baris",
              "false_negative_selisih_baris", "run_id"],
    CV: ["skenario", "model", "kandidat", "terpilih", "peringkat_f1", "f1_rata_rata",
         "f1_simpangan_baku", "ap_rata_rata", "f1_latih_rata_rata", *KOLOM_LIPATAN,
         "run_id"],
    PERINGKAT: ["fitur", *KOLOM_PERINGKAT, *[f"{s}_run_id" for s in kf.BERKAS]],
}
for _skenario in kf.BERKAS:
    for _kondisi in kf.KONDISI:
        BERKAS_WAJIB[berkas_importance(_skenario, _kondisi)] = ["fitur", "importance"]

# Nama pendek skenario, dipakai pada judul kolom tabel yang ruangnya sempit.
SKENARIO_PENDEK = {"DoS": "DoS", "Infiltration": "Infil."}


# ===================== MENULIS ANGKA =====================
def desimal(nilai, digit=4):
    """Menulis pecahan dengan koma desimal, atau N/A bila tidak terdefinisi."""
    if pd.isna(nilai):
        return "N/A"
    return f"{nilai:.{digit}f}".replace(".", ",")


def selisih(nilai, digit=4):
    """Seperti desimal(), dengan tanda plus atau minus bila hasil bulatnya bukan nol."""
    if pd.isna(nilai):
        return "N/A"
    teks = desimal(abs(nilai), digit)
    if float(teks.replace(",", ".")) == 0:
        return teks
    return ("+" if nilai > 0 else "-") + teks


def selisih_jumlah(nilai):
    """Menulis selisih jumlah flow dengan tanda dan titik ribuan."""
    nilai = int(nilai)
    return (f"{'+' if nilai > 0 else '-'}{kf.angka(abs(nilai))}" if nilai else "0")


def koma_dalam_teks(teks):
    """Mengganti titik desimal di dalam teks, misalnya 'C = 0.01' menjadi 'C = 0,01'."""
    return re.sub(r"(\d)\.(\d)", r"\1,\2", str(teks))


# ===================== MEMBACA DAN MEMERIKSA BERKAS =====================
def folder_hasil():
    """
    Folder hasil yang dibaca dashboard, yaitu hasil_v2. Variabel lingkungan
    FOLDER_HASIL_DASHBOARD dapat menggantinya:
    dipakai untuk menguji keadaan berkas hilang tanpa mengubah hasil_v2.
    """
    return os.environ.get("FOLDER_HASIL_DASHBOARD") or kf.FOLDER_HASIL


def baca_csv(path):
    """Membaca CSV dengan nilai pecahan yang sama persis dengan yang tertulis."""
    return pd.read_csv(path, float_precision="round_trip")


def baca_json_metrik(skenario, kode_model, kondisi):
    path = os.path.join(folder_hasil(), "model",
                        f"metrik_{skenario}_{kode_model}_{kondisi}.json")
    with open(path, encoding="utf-8") as berkas:
        return json.load(berkas)


def baca_run_id():
    """
    run_id tiap skenario menurut enam berkas metrik_*.json skrip 05. Nilainya None bila
    ada berkas yang tidak ditemukan atau run_id-nya tidak seragam.
    """
    hasil = {}
    for skenario in kf.BERKAS:
        try:
            nilai = {baca_json_metrik(skenario, m, k)["run_id"]
                     for m in kf.NAMA_MODEL for k in kf.KONDISI}
        except FileNotFoundError:
            nilai = set()
        hasil[skenario] = nilai.pop() if len(nilai) == 1 else None
    return hasil


def run_id_berbeda(tabel, run_id):
    """Daftar skenario yang run_id-nya pada tabel tidak sama dengan run_id skenario itu."""
    berbeda = []
    for skenario, seharusnya in run_id.items():
        if f"{skenario}_run_id" in tabel.columns:
            isi = tabel[f"{skenario}_run_id"]
        elif "run_id" in tabel.columns:
            isi = tabel.loc[tabel["skenario"] == skenario, "run_id"]
        else:
            # CSV importance tidak memuat run_id dan mengikuti metrik_*.json pasangannya.
            continue
        if seharusnya is None or not (isi.astype(str) == seharusnya).all():
            berbeda.append(skenario)
    return berbeda


def periksa_berkas(nama, run_id, baca=None):
    """
    Memeriksa satu berkas pada BERKAS_WAJIB. Hasilnya dictionary berisi:
      status : "valid", "berkas hilang", "kolom hilang", atau "run_id berbeda"
      pesan  : keterangan untuk pengguna, kosong bila valid
      tabel  : isi berkas, None bila tidak valid

    baca adalah fungsi pembaca dengan argumen (path, waktu_modifikasi).
    """
    path = os.path.join(folder_hasil(), nama)
    nama_pendek = os.path.basename(nama)
    if not os.path.isfile(path):
        return {"status": "berkas hilang", "tabel": None,
                "pesan": f"Berkas `{nama_pendek}` tidak ditemukan pada folder hasil."}

    try:
        tabel = baca(path, os.path.getmtime(path)) if baca else baca_csv(path)
    except pd.errors.EmptyDataError:
        tabel = pd.DataFrame()

    kurang = [k for k in BERKAS_WAJIB[nama] if k not in tabel.columns]
    if kurang:
        daftar = ", ".join(f"`{k}`" for k in kurang)
        return {"status": "kolom hilang", "tabel": None,
                "pesan": f"Kolom {daftar} tidak ada pada berkas `{nama_pendek}`."}

    berbeda = run_id_berbeda(tabel, run_id)
    if berbeda:
        return {"status": "run_id berbeda", "tabel": None,
                "pesan": f"run_id pada berkas `{nama_pendek}` tidak sama dengan run_id "
                         f"skenario {' dan '.join(berbeda)}."}
    return {"status": "valid", "pesan": "", "tabel": tabel}


def periksa_semua(run_id, baca=None):
    return {nama: periksa_berkas(nama, run_id, baca) for nama in BERKAS_WAJIB}


def waktu_berkas(nama):
    """Waktu modifikasi berkas dalam bentuk dd-mm-yyyy HH:MM, atau '-' bila tidak ada."""
    path = os.path.join(folder_hasil(), nama)
    if not os.path.isfile(path):
        return "-"
    return datetime.fromtimestamp(os.path.getmtime(path)).strftime("%d-%m-%Y %H:%M")


def baca_lingkungan():
    """Versi perkakas dari salah satu berkas metrik, tanpa baris waktu mulai."""
    folder_model = os.path.join(folder_hasil(), "model")
    if not os.path.isdir(folder_model):
        return []
    for nama in sorted(os.listdir(folder_model)):
        if nama.startswith("metrik_") and nama.endswith(".json"):
            with open(os.path.join(folder_model, nama), encoding="utf-8") as berkas:
                daftar = json.load(berkas).get("lingkungan", [])
            pasangan = [b.split(":", 1) for b in daftar
                        if ":" in b and not b.startswith("Waktu mulai")]
            return [f"{label.strip()} {nilai.strip()}" for label, nilai in pasangan]
    return []


# ===================== MENYARING =====================
def saring(tabel, skenario, model, kondisi=None):
    """Menyaring tabel menurut pilihan pada panel filter."""
    pilih = tabel["skenario"].isin(skenario) & tabel["model"].isin(model)
    if kondisi is not None:
        pilih &= tabel["kondisi"].isin(kondisi)
    return tabel[pilih]


def urutkan(tabel):
    """Mengurutkan menurut skenario, model, lalu kondisi (netral lebih dahulu)."""
    urutan = {"skenario": list(kf.BERKAS), "model": list(kf.NAMA_MODEL.values()),
              "kondisi": list(kf.KONDISI)}
    return tabel.sort_values(list(urutan), kind="stable",
                             key=lambda kolom: kolom.map(urutan[kolom.name].index))


# ===================== PANEL A: METRIK =====================
def prevalensi(confusion, skenario):
    """Jumlah serangan, jumlah data uji, dan prevalensi dari isi confusion matrix."""
    baris = confusion[confusion["skenario"] == skenario].iloc[0]
    serangan = int(baris["false_negative"] + baris["true_positive"])
    total = int(sum(baris[nama] for nama in KOLOM_JUMLAH))
    return serangan, total, serangan / total


def judul_skenario(confusion, skenario):
    """Judul blok metrik. confusion bernilai None bila berkasnya tidak dapat dipakai."""
    if confusion is None:
        return f"Skenario {skenario} - prevalensi tidak tersedia"
    serangan, total, nilai = prevalensi(confusion, skenario)
    return (f"Skenario {skenario} - prevalensi kelas serangan pada data uji "
            f"{desimal(nilai)} ({kf.angka(serangan)} dari {kf.angka(total)} flow)")


def hitung_dari_confusion(metrik, confusion):
    """
    Mengganti precision, recall, dan F1 dengan hasil hitung dari TN, FP, FN, dan TP.
    Precision bernilai NaN bila tidak ada prediksi serangan.
    """
    # ringkasan_metrik.csv menyimpan ketiganya dengan pembulatan 6 desimal, sehingga
    # membulatkannya lagi ke 4 desimal dapat menggeser angka terakhir.
    kunci = ["skenario", "model", "kondisi"]
    jumlah = metrik[kunci].merge(confusion, on=kunci, how="left", validate="one_to_one")
    fp, fn, tp = (jumlah[k].to_numpy(dtype=float)
                  for k in ["false_positive", "false_negative", "true_positive"])
    tabel = metrik.copy()
    diprediksi = pd.Series(tp + fp, index=tabel.index)
    tabel["precision"] = tp / diprediksi.where(diprediksi > 0)
    tabel["recall"] = tp / (tp + fn)
    tabel["f1"] = 2 * tp / (2 * tp + fp + fn)
    return tabel


def nilai_metrik(metrik, confusion, skenario, model, kondisi):
    """
    Nilai metrik satu skenario sebelum ditulis sebagai teks, satu baris per kombinasi.
    Bila confusion bernilai None, dipakai nilai 6 desimal dari ringkasan_metrik.csv.
    """
    tabel = urutkan(saring(metrik, [skenario], model, kondisi)).reset_index(drop=True)
    if confusion is None:
        tabel["precision"] = tabel["precision"].where(tabel["precision_terdefinisi"])
    else:
        tabel = hitung_dari_confusion(tabel, confusion)
    return tabel[["model", "kondisi", "hyperparameter", *KOLOM_METRIK,
                  "ap_pembanding_prevalensi"]]


def tabel_metrik(nilai):
    """Mengubah keluaran nilai_metrik() menjadi tabel teks untuk ditampilkan."""
    tabel = nilai[["model", "kondisi", "hyperparameter", *KOLOM_METRIK]].copy()
    tabel["hyperparameter"] = tabel["hyperparameter"].map(koma_dalam_teks)
    for nama in KOLOM_METRIK:
        tabel[nama] = tabel[nama].map(desimal)
    tabel.columns = ["Model", "Kondisi", "Hyperparameter", "Precision", "Recall",
                     "F1-score", "FPR", "FNR", "AP"]
    return tabel


def tabel_selisih(banding, metrik, skenario, model):
    """Nilai kondisi balanced dikurangi nilai kondisi netral untuk tiap model."""
    terdefinisi = metrik.set_index(["skenario", "model", "kondisi"])["precision_terdefinisi"]
    baris = []
    for _, b in banding[(banding["skenario"] == skenario)
                        & banding["model"].isin(model)].iterrows():
        ada = all(terdefinisi[(skenario, b["model"], k)] for k in kf.KONDISI)
        baris.append({
            "Model": b["model"],
            "ΔPrecision": selisih(b["precision_selisih"]) if ada else "N/A",
            "ΔRecall": selisih(b["recall_selisih"]),
            "ΔF1": selisih(b["f1_selisih"]),
            "ΔFPR": selisih(b["fpr_selisih"]),
            "ΔAP": selisih(b["ap_selisih"]),
            "ΔFP": selisih_jumlah(b["false_positive_selisih_baris"]),
            "ΔFN": selisih_jumlah(b["false_negative_selisih_baris"]),
        })
    return pd.DataFrame(baris)


def tabel_kandidat(cv, skenario, model):
    """Seluruh kandidat hyperparameter beserta skor validasi silangnya."""
    isi = saring(cv, [skenario], model)
    return pd.DataFrame({
        "Model": isi["model"],
        "Kandidat": isi["kandidat"].map(koma_dalam_teks),
        "F1 validasi": [f"{desimal(r)} ± {desimal(s)}" for r, s in
                        zip(isi["f1_rata_rata"], isi["f1_simpangan_baku"])],
        "AP validasi": isi["ap_rata_rata"].map(desimal),
        "F1 latih": isi["f1_latih_rata_rata"].map(desimal),
        "Terpilih": ["✓" if t else "" for t in isi["terpilih"]],
    })


def tabel_lipatan(cv, skenario, model):
    """
    Banyaknya lipatan ketika F1 kandidat terpilih lebih tinggi, sama, atau lebih rendah
    daripada kandidat peringkat kedua. Nilai dibandingkan tanpa pembulatan.
    """
    baris = []
    for nama in model:
        isi = saring(cv, [skenario], [nama])
        if isi.empty:
            continue
        satu = isi[isi["terpilih"]].iloc[0]
        dua = isi[~isi["terpilih"]].sort_values("peringkat_f1", kind="stable").iloc[0]
        unggul = sum(satu[k] > dua[k] for k in KOLOM_LIPATAN)
        sama = sum(satu[k] == dua[k] for k in KOLOM_LIPATAN)
        baris.append({
            "Model": nama,
            "Kandidat terpilih": koma_dalam_teks(satu["kandidat"]),
            "Kandidat peringkat 2": koma_dalam_teks(dua["kandidat"]),
            "Unggul / sama / kalah":
                f"{unggul} / {sama} / {len(KOLOM_LIPATAN) - unggul - sama}",
        })
    return pd.DataFrame(baris)


# ===================== PANEL B: CONFUSION MATRIX =====================
def isi_confusion(baris):
    """Jumlah dan persentase tiap sel, dengan jumlah flow kelas aktual sebagai pembagi."""
    tn, fp, fn, tp = (int(baris[nama]) for nama in KOLOM_JUMLAH)
    normal, serangan = tn + fp, fn + tp
    return {"TN": (tn, tn / normal), "FP": (fp, fp / normal),
            "FN": (fn, fn / serangan), "TP": (tp, tp / serangan)}


# ===================== PANEL C: FEATURE IMPORTANCE =====================
def fitur_teratas(importance, jumlah):
    """Nama fitur dengan importance tertinggi, dari yang terbesar."""
    terurut = importance.sort_values("importance", ascending=False, kind="stable")
    return list(terurut["fitur"].head(jumlah))


def tabel_peringkat(peringkat):
    """Peringkat fitur pada keempat kombinasi Random Forest dengan judul kolom pendek."""
    tabel = peringkat[["fitur", *KOLOM_PERINGKAT]].copy()
    tabel.columns = ["Fitur"] + [f"{SKENARIO_PENDEK[s]} {k}"
                                 for s in kf.BERKAS for k in kf.KONDISI]
    return tabel
