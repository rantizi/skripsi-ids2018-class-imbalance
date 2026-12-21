"""
06_dashboard.py

Dashboard visualisasi hasil evaluasi dua belas kombinasi eksperimen. Berkas ini hanya
berisi tata letak Streamlit dan diagram Plotly. Pembacaan dan pengolahan berkas hasil
ada di fungsi_dashboard.py. Tidak ada model yang dilatih.

Jalankan : streamlit run 06_dashboard.py
"""

import os

import plotly.graph_objects as go
import streamlit as st

import fungsi_dashboard as fd
import konfigurasi as kf

# Warna dasar membedakan model, tingkat kecerahan membedakan kondisi penanganan.
WARNA = {
    ("lr", "netral"): "#1d4ed8",
    ("lr", "balanced"): "#93b4fc",
    ("dt", "netral"): "#0f766e",
    ("dt", "balanced"): "#6ee7d7",
    ("rf", "netral"): "#b45309",
    ("rf", "balanced"): "#fcd34d",
}
KODE_MODEL = {nama: kode for kode, nama in kf.NAMA_MODEL.items()}
LABEL_KONDISI = {"netral": "Netral", "balanced": "Balanced"}

JUDUL_METRIK = {"precision": "Precision", "recall": "Recall", "f1": "F1-score",
                "fpr": "FPR", "ap": "AP"}
WARNA_PREVALENSI = "#b02424"

# Legenda menempel pada tepi bawah diagram. Ruangnya disediakan oleh margin bawah yang
# tetap, sehingga legenda tidak menutupi batang pada layar yang sempit.
LEGENDA_BAWAH = dict(orientation="h", yref="container", yanchor="bottom", y=0, x=0)

# Tinggi judul kolom dan tinggi baris tabel peringkat fitur, dalam piksel.
TINGGI_JUDUL, TINGGI_BARIS = 36, 24

# Pemisah bilangan gaya Indonesia: koma untuk desimal, titik untuk ribuan.
PEMISAH_ANGKA = ",."


# Waktu modifikasi ikut menjadi argumen agar berkas yang berubah dibaca ulang. Cache
# mengenali pemanggilan dari nilai argumennya, sehingga waktu baru berarti bacaan baru.
@st.cache_data
def baca_csv(path, waktu_modifikasi):
    return fd.baca_csv(path)


def kepala(run_id):
    st.title("Dashboard Visualisasi Hasil Evaluasi Deteksi DoS dan Infiltration")
    folder = fd.folder_hasil()
    if os.path.dirname(folder) == kf.FOLDER_DATA:
        folder = os.path.basename(folder)
    st.markdown(
        f"Folder hasil: `{folder}`  \n"
        + " | ".join(f"run_id {s}: `{n or 'tidak tersedia'}`" for s, n in run_id.items())
        + f"  \nBerkas `ringkasan_metrik.csv` terakhir diubah: {fd.waktu_berkas(fd.METRIK)}"
        + "  \nDashboard hanya membaca berkas hasil dan tidak melatih model."
    )


def panel_filter():
    """Menggambar panel filter di sisi kiri dan mengembalikan pilihan pengguna."""
    st.sidebar.header("Filter Tampilan")
    pilihan = st.sidebar.radio("Skenario", [*kf.BERKAS, "Keduanya"])
    skenario = list(kf.BERKAS) if pilihan == "Keduanya" else [pilihan]

    st.sidebar.markdown("**Model**")
    model = [nama for kode, nama in kf.NAMA_MODEL.items()
             if st.sidebar.checkbox(nama, value=True, key=f"model_{kode}")]

    st.sidebar.markdown("**Kondisi**")
    kondisi = [nama for nama in kf.KONDISI
               if st.sidebar.checkbox(LABEL_KONDISI[nama], value=True,
                                      key=f"kondisi_{nama}")]

    jumlah_fitur = st.sidebar.slider("Jumlah fitur teratas", 5, 30, 10)
    return skenario, model, kondisi, jumlah_fitur


# ===================== PANEL A: METRIK EVALUASI =====================
def grafik_metrik(nilai):
    """Diagram batang berkelompok untuk satu skenario."""
    fig = go.Figure()
    kolom = list(JUDUL_METRIK)
    lebar = 0.8 / len(nilai)

    # Letak batang dihitung sendiri agar tulisan N/A tepat di tempat batang yang kosong.
    for urutan, baris in nilai.iterrows():
        letak = [i + (urutan - (len(nilai) - 1) / 2) * lebar for i in range(len(kolom))]
        tinggi = [None if baris[m] != baris[m] else baris[m] for m in kolom]
        fig.add_bar(
            name=f"{baris['model']} - {baris['kondisi']}",
            x=letak, y=tinggi, width=lebar,
            marker_color=WARNA[(KODE_MODEL[baris["model"]], baris["kondisi"])],
            marker_line_color="#ffffff", marker_line_width=0.5,
            customdata=list(JUDUL_METRIK.values()),
            hovertemplate="%{customdata}: %{y:.4f}<extra>%{fullData.name}</extra>",
        )
        for x, y in zip(letak, tinggi):
            if y is None:
                fig.add_annotation(x=x, y=0, yanchor="bottom", text="N/A", xshift=-4,
                                   showarrow=False, font=dict(size=11, color="#1f2328"))

    # Garis prevalensi hanya digambar pada kelompok AP. Keterangannya di kanan diagram
    # agar tidak menutupi batang.
    acuan = nilai["ap_pembanding_prevalensi"].iloc[0]
    tengah = kolom.index("ap")
    fig.add_shape(type="line", x0=tengah - 0.45, x1=tengah + 0.5, y0=acuan, y1=acuan,
                  line=dict(color=WARNA_PREVALENSI, width=2, dash="dash"))
    fig.add_annotation(x=tengah + 0.5, y=acuan, xanchor="left", align="left",
                       text="Prevalensi<br>(AP skor acak)", showarrow=False,
                       font=dict(size=12, color=WARNA_PREVALENSI))

    fig.update_layout(
        barmode="overlay", height=420, margin=dict(l=10, r=105, t=20, b=105),
        plot_bgcolor="white", separators=PEMISAH_ANGKA,
        yaxis=dict(title="Nilai metrik", range=[0, 1.05], dtick=0.2, gridcolor="#eceff1"),
        xaxis=dict(title="", range=[-0.5, len(kolom) - 0.5], showgrid=False,
                   tickvals=list(range(len(kolom))), ticktext=list(JUDUL_METRIK.values())),
        legend=LEGENDA_BAWAH,
    )
    return fig


def panel_a(berkas, skenario, model, kondisi):
    st.subheader("A. Metrik Evaluasi")
    metrik = berkas[fd.METRIK]
    if metrik["status"] != "valid":
        st.error(metrik["pesan"])
        return

    if len(skenario) > 1:
        st.caption("Precision, F1-score, dan AP bergantung pada prevalensi kelas serangan "
                   "pada setiap skenario, sehingga nilainya tidak dibandingkan langsung "
                   "antarskenario.")
    confusion = berkas[fd.CONFUSION]["tabel"]
    if confusion is None:
        st.warning("Isi confusion matrix tidak tersedia. Precision, recall, dan F1-score "
                   "diambil dari `ringkasan_metrik.csv` yang dibulatkan 6 desimal.")

    for nama in skenario:
        st.markdown(f"**{fd.judul_skenario(confusion, nama)}**")
        nilai = fd.nilai_metrik(metrik["tabel"], confusion, nama, model, kondisi)
        st.dataframe(fd.tabel_metrik(nilai), hide_index=True)
        st.plotly_chart(grafik_metrik(nilai), key=f"grafik_metrik_{nama}")

        with st.expander("Selisih kondisi balanced terhadap netral"):
            banding = berkas[fd.KONDISI]
            if banding["status"] != "valid":
                st.error(banding["pesan"])
            else:
                st.dataframe(fd.tabel_selisih(banding["tabel"], metrik["tabel"], nama, model),
                             hide_index=True)
                st.caption("Selisih dihitung sebagai nilai kondisi balanced dikurangi nilai "
                           "kondisi netral pada pembagian data eksperimen utama.")

        with st.expander("Hasil validasi silang"):
            cv = berkas[fd.CV]
            if cv["status"] != "valid":
                st.error(cv["pesan"])
            else:
                st.dataframe(fd.tabel_kandidat(cv["tabel"], nama, model), hide_index=True)
                st.markdown("Jumlah lipatan ketika kandidat terpilih unggul, sama, atau "
                            "kalah dari kandidat peringkat 2 menurut F1 validasi:")
                st.dataframe(fd.tabel_lipatan(cv["tabel"], nama, model), hide_index=True)
                st.caption("Kandidat dipilih menurut rata-rata F1 validasi. Bila F1 sama, "
                           "kandidat yang lebih dahulu pada daftar kandidat dipilih.")


# ===================== PANEL B: CONFUSION MATRIX =====================
def grafik_confusion(baris):
    """Diagram 2x2. Warna menandai benar atau salah, bukan besar kecilnya angka."""
    teks = {nama: f"{nama}<br>{kf.angka(jumlah)}<br>{kf.persen(porsi)}"
            for nama, (jumlah, porsi) in fd.isi_confusion(baris).items()}
    fig = go.Figure(go.Heatmap(
        z=[[1, 0], [0, 1]],   # 1 untuk prediksi benar, 0 untuk prediksi salah
        text=[[teks["TN"], teks["FP"]], [teks["FN"], teks["TP"]]],
        texttemplate="%{text}",
        x=["Prediksi normal", "Prediksi serangan"],
        y=["Aktual normal", "Aktual serangan"],
        colorscale=[[0, "#fde2e2"], [1, "#dff0e6"]],
        showscale=False, xgap=4, ygap=4, hoverinfo="text",
    ))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(size=13), plot_bgcolor="white", separators=PEMISAH_ANGKA)
    # Baris kelas normal diletakkan di atas dan judul kolom di sisi atas.
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    return fig


def panel_b(berkas, skenario, model, kondisi):
    st.subheader("B. Confusion Matrix")
    confusion = berkas[fd.CONFUSION]
    if confusion["status"] != "valid":
        st.error(confusion["pesan"])
        return

    terpilih = fd.urutkan(fd.saring(confusion["tabel"], skenario, model, kondisi))
    kolom = st.columns(2)
    for urutan, (_, baris) in enumerate(terpilih.iterrows()):
        with kolom[urutan % 2]:
            st.markdown(f"**{baris['skenario']} - {baris['model']} - {baris['kondisi']}**")
            st.plotly_chart(grafik_confusion(baris), key=f"cm_{urutan}")

    st.caption("Warna menandai jenis prediksi: hijau untuk prediksi benar dan merah untuk "
               "prediksi salah. Warna tidak menunjukkan besar kecilnya angka. Persentase "
               "dihitung terhadap jumlah flow pada kelas aktual yang sama.")


# ===================== PANEL C: FEATURE IMPORTANCE =====================
def grafik_importance(importance, fitur, dua_skenario):
    """Diagram batang mendatar untuk fitur teratas pada kombinasi terpilih."""
    fig = go.Figure()
    for (skenario, kondisi), tabel in importance.items():
        nilai = tabel.set_index("fitur")["importance"]
        # Bila dua skenario tampil bersamaan, Infiltration diberi arsiran.
        arsiran = "/" if dua_skenario and skenario == "Infiltration" else ""
        fig.add_bar(name=f"{skenario} - {kondisi}", orientation="h",
                    y=fitur, x=list(nilai.loc[fitur]),
                    marker_color=WARNA[("rf", kondisi)], marker_pattern_shape=arsiran)
    # Legenda dua skenario dapat memerlukan dua baris pada layar yang sempit.
    tinggi_fitur = max(18, 11 * len(importance))
    bawah = 120 if dua_skenario else 68
    fig.update_layout(
        barmode="group", height=tinggi_fitur * len(fitur) + bawah + 5,
        margin=dict(l=10, r=10, t=5, b=bawah), plot_bgcolor="white",
        separators=PEMISAH_ANGKA,
        xaxis=dict(title="Nilai MDI", gridcolor="#eceff1"),
        legend=LEGENDA_BAWAH,
    )
    # Dibalik agar fitur teratas berada di baris paling atas.
    fig.update_yaxes(autorange="reversed")
    return fig


def panel_c(berkas, skenario, model, kondisi, jumlah_fitur):
    st.subheader("C. Feature Importance (MDI)")
    if kf.NAMA_MODEL["rf"] not in model:
        st.info("Feature importance hanya tersedia untuk Random Forest. Centang Random "
                "Forest pada panel filter untuk menampilkan bagian ini.")
        return

    st.markdown("**Fitur teratas pada kombinasi terpilih**")
    importance = {}
    for s in skenario:
        for k in kondisi:
            isi = berkas[fd.berkas_importance(s, k)]
            if isi["status"] == "valid":
                importance[(s, k)] = isi["tabel"]
            else:
                st.error(isi["pesan"])
    if importance:
        fitur = fd.fitur_teratas(next(iter(importance.values())), jumlah_fitur)
        st.plotly_chart(grafik_importance(importance, fitur, len(skenario) > 1),
                        key="grafik_importance")

    st.markdown("**Peringkat fitur pada empat kombinasi Random Forest**")
    peringkat = berkas[fd.PERINGKAT]
    if peringkat["status"] != "valid":
        st.error(peringkat["pesan"])
    else:
        # Tinggi tabel cukup untuk judul kolom dan sepuluh baris. Sisanya dapat digulir.
        st.dataframe(fd.tabel_peringkat(peringkat["tabel"]), hide_index=True,
                     row_height=TINGGI_BARIS, height=TINGGI_JUDUL + 10 * TINGGI_BARIS + 1)

    st.caption("Nilai MDI (Mean Decrease Impurity) dihitung dari data latih Random Forest. "
               "Nilai ini menunjukkan seberapa banyak fitur dipakai untuk membelah data "
               "latih dan tidak menunjukkan hubungan sebab-akibat. Urutan fitur pada grafik "
               "mengikuti kombinasi pertama yang dipilih.")


# ===================== SUSUNAN HALAMAN =====================
def main():
    st.set_page_config(page_title="Dashboard Hasil Evaluasi", layout="wide")
    run_id = fd.baca_run_id()
    berkas = fd.periksa_semua(run_id, baca_csv)

    kepala(run_id)
    skenario, model, kondisi, jumlah_fitur = panel_filter()

    if not model or not kondisi:
        st.info("Pilih minimal satu model dan satu kondisi pada panel filter.")
    else:
        panel_a(berkas, skenario, model, kondisi)
        st.divider()
        panel_b(berkas, skenario, model, kondisi)
        st.divider()
        panel_c(berkas, skenario, model, kondisi, jumlah_fitur)

    lingkungan = fd.baca_lingkungan()
    if lingkungan:
        st.divider()
        st.caption("Lingkungan eksperimen: " + " | ".join(lingkungan))


if __name__ == "__main__":
    main()
