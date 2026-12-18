# -*- coding: utf-8 -*-
"""
APLIKASI PERINGKASAN TEKS OTOMATIS ARTIKEL BERBAHASA INDONESIA BERBASIS TRANSFORMER
UAS Natural Language Processing - Magister Teknik Informatika, Universitas Pamulang

Jalankan lokal : streamlit run app.py
Akses dari HP/laptop lain di jaringan yang sama:
                 streamlit run app.py --server.address 0.0.0.0
Online (publik): deploy gratis ke Streamlit Community Cloud (lihat README.md)
"""
import io
import pandas as pd
import streamlit as st

from summarizer import (MODELS, load_model, ringkas, rouge, baca_file, baca_tabel, hitung_kata,
                        bersihkan_teks, CONTOH_ARTIKEL)

st.set_page_config(page_title="Peringkas Artikel Indonesia", page_icon="📰", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=1)
def ambil_model(repo):
    """Model dimuat sekali dan dipakai bersama semua pengunjung. max_entries=1: hanya satu model
    yang disimpan di memori agar muat di batas RAM hosting gratis (Streamlit Community Cloud)."""
    return load_model(repo)


def siapkan(nama_model):
    repo = MODELS[nama_model]["repo"]
    with st.spinner(f"Memuat model {nama_model}... (pertama kali bisa 1-3 menit karena mengunduh model)"):
        return ambil_model(repo)


# ---------------------------------------------------------------------------
# Sidebar: pengaturan
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Pengaturan")
nama_model = st.sidebar.selectbox("Model Transformer", list(MODELS.keys()))
st.sidebar.caption(f"{MODELS[nama_model]['arsitektur']}  \n`{MODELS[nama_model]['repo']}`")
min_len, max_len = st.sidebar.slider("Panjang ringkasan (token)", 10, 300, (30, 120), step=5)
num_beams = st.sidebar.slider("Jumlah beam (beam search)", 1, 8, 4,
                              help="Makin besar makin teliti, tetapi makin lambat.")
st.sidebar.markdown("---")
st.sidebar.caption("Kedua model sudah di-fine-tune pada dataset ringkasan berita Liputan6.")

# ---------------------------------------------------------------------------
# Halaman utama
# ---------------------------------------------------------------------------
st.title("📰 Peringkasan Teks Otomatis Artikel Berbahasa Indonesia")
st.caption("Implementasi model Transformer (T5 dan BART) untuk peringkasan abstraktif")

tab1, tab2, tab3, tab4 = st.tabs(["✂️ Ringkas Artikel", "⚖️ Bandingkan Model", "📊 Evaluasi ROUGE", "ℹ️ Tentang"])

# ---------------- Tab 1: ringkas satu artikel ----------------
with tab1:
    if "artikel" not in st.session_state:
        st.session_state.artikel = ""

    cara = st.radio("Cara memasukkan artikel", ["✍️ Input teks", "📄 Upload file"], horizontal=True)

    if cara == "📄 Upload file":
        unggah = st.file_uploader("Unggah file artikel (.txt, .pdf, atau .docx)", type=["txt", "pdf", "docx"])
        if unggah is not None:
            data = unggah.getvalue()
            id_file = f"{unggah.name}-{len(data)}"
            # file hanya dibaca sekali, agar hasil editan di kotak teks tidak tertimpa
            if st.session_state.get("id_file") != id_file:
                try:
                    st.session_state.artikel = bersihkan_teks(baca_file(unggah.name, data))
                    st.session_state.id_file = id_file
                except Exception as e:
                    st.error(f"Gagal membaca file: {e}")
            if hitung_kata(st.session_state.artikel) == 0:
                st.warning("Tidak ada teks yang terbaca. Jika PDF berupa hasil scan/gambar, salin teksnya "
                           "secara manual lewat pilihan Input teks.")
            else:
                st.success(f"File **{unggah.name}** berhasil dibaca. Isinya tampil di bawah dan masih bisa diedit.")
    else:
        if st.button("Isi dengan contoh artikel"):
            st.session_state.artikel = CONTOH_ARTIKEL

    artikel = st.text_area("Isi artikel", key="artikel", height=280,
                           placeholder="Ketik atau tempel isi artikel berbahasa Indonesia di sini...")
    st.caption(f"{hitung_kata(artikel)} kata")

    with st.expander("Opsional: ringkasan referensi (untuk menghitung skor ROUGE)"):
        referensi = st.text_area("Ringkasan buatan manusia", height=100, key="ref1")

    if st.button("🚀 Ringkas", type="primary", disabled=hitung_kata(artikel) < 20):
        tok, mdl, dev = siapkan(nama_model)
        with st.spinner("Sedang meringkas..."):
            hasil, info = ringkas(artikel, tok, mdl, dev, MODELS[nama_model]["max_input"],
                                  min_len, max_len, num_beams)
        st.subheader("Ringkasan")
        st.success(hasil)
        m = st.columns(5)
        m[0].metric("Kata artikel", info["kata_input"])
        m[1].metric("Kata ringkasan", info["kata_ringkasan"])
        m[2].metric("Rasio kompresi", f"{info['rasio_kompresi_%']}%")
        m[3].metric("Bagian diproses", info["jumlah_bagian"])
        m[4].metric("Waktu", f"{info['waktu_detik']} s")
        if info["jumlah_bagian"] > 1:
            st.info(f"Artikel melebihi kapasitas model ({MODELS[nama_model]['max_input']} token), "
                    f"sehingga dipecah menjadi {info['jumlah_bagian']} bagian lalu ringkasannya digabung.")
        if referensi.strip():
            s = rouge(hasil, referensi)
            st.markdown("**Skor ROUGE terhadap ringkasan referensi (F1)**")
            st.dataframe(pd.DataFrame([s]), hide_index=True)
        st.download_button("💾 Unduh ringkasan (.txt)", hasil, file_name="ringkasan.txt")
    elif hitung_kata(artikel) < 20:
        st.caption("Masukkan minimal 20 kata untuk mulai meringkas.")

# ---------------- Tab 2: bandingkan dua model ----------------
with tab2:
    st.markdown("Bandingkan hasil kedua model pada artikel yang sama (artikel diambil dari tab **Ringkas Artikel**).")
    ref2 = st.text_area("Ringkasan referensi (opsional, untuk ROUGE)", height=90, key="ref2")
    if st.button("⚖️ Jalankan kedua model", disabled=hitung_kata(st.session_state.get("artikel", "")) < 20):
        kolom = st.columns(len(MODELS))
        baris = []
        for kol, nama in zip(kolom, MODELS):
            tok, mdl, dev = siapkan(nama)
            with st.spinner(f"Meringkas dengan {nama}..."):
                hasil, info = ringkas(st.session_state.artikel, tok, mdl, dev, MODELS[nama]["max_input"],
                                      min_len, max_len, num_beams)
            with kol:
                st.markdown(f"#### {nama}")
                st.write(hasil)
                st.caption(f"{info['kata_ringkasan']} kata · {info['waktu_detik']} detik")
            r = {"Model": nama, "Kata": info["kata_ringkasan"], "Waktu (s)": info["waktu_detik"]}
            if ref2.strip():
                r.update(rouge(hasil, ref2))
            baris.append(r)
        st.dataframe(pd.DataFrame(baris), hide_index=True, use_container_width=True)

# ---------------- Tab 3: evaluasi ROUGE pada banyak artikel ----------------
with tab3:
    st.markdown(
        "Unggah file **CSV atau Excel (.xlsx)** berisi dua kolom: `artikel` dan `ringkasan` (ringkasan buatan manusia). "
        "Aplikasi akan meringkas setiap artikel lalu menghitung rata-rata ROUGE-1, ROUGE-2, dan ROUGE-L. "
        "Data uji bisa diambil dari dataset Liputan6.")
    csv = st.file_uploader("File CSV atau Excel", type=["csv", "xlsx"], key="csv")
    df = None
    if csv is not None:
        try:
            df = baca_tabel(csv.name, csv.getvalue())
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")
    if df is not None:
        kolom_artikel = next((c for c in df.columns if c.lower() in ("artikel", "article", "clean_article", "text")), None)
        kolom_ref = next((c for c in df.columns if c.lower() in ("ringkasan", "summary", "clean_summary")), None)
        if kolom_artikel is None or kolom_ref is None:
            st.error("Kolom `artikel` dan `ringkasan` tidak ditemukan di CSV.")
        else:
            n = st.number_input("Jumlah artikel yang diuji", 1, len(df), min(20, len(df)))
            pilih = st.multiselect("Model yang dievaluasi", list(MODELS), default=list(MODELS))
            if st.button("📊 Mulai evaluasi", disabled=not pilih):
                semua = []
                for nama in pilih:
                    tok, mdl, dev = siapkan(nama)
                    bar = st.progress(0.0, text=f"{nama}")
                    for i, row in df.head(int(n)).iterrows():
                        hasil, info = ringkas(str(row[kolom_artikel]), tok, mdl, dev, MODELS[nama]["max_input"],
                                              min_len, max_len, num_beams)
                        semua.append({"model": nama, "no": i + 1, "ringkasan_model": hasil,
                                      "ringkasan_referensi": row[kolom_ref], "waktu_detik": info["waktu_detik"],
                                      **rouge(hasil, str(row[kolom_ref]))})
                        bar.progress((i + 1) / int(n), text=f"{nama}: {i + 1}/{int(n)}")
                hasil_df = pd.DataFrame(semua)
                rata = hasil_df.groupby("model")[["ROUGE-1", "ROUGE-2", "ROUGE-L", "waktu_detik"]].mean().round(4)
                st.subheader("Rata-rata skor")
                st.dataframe(rata, use_container_width=True)
                st.bar_chart(rata[["ROUGE-1", "ROUGE-2", "ROUGE-L"]].T)
                st.subheader("Detail per artikel")
                st.dataframe(hasil_df, use_container_width=True, hide_index=True)
                buf = io.BytesIO()
                hasil_df.to_csv(buf, index=False)
                st.download_button("💾 Unduh hasil evaluasi (.csv)", buf.getvalue(), file_name="hasil_evaluasi_rouge.csv")

# ---------------- Tab 4: tentang ----------------
with tab4:
    st.markdown("""
### Cara kerja aplikasi
1. **Praproses** – teks dibersihkan dari spasi dan baris kosong berlebih.
2. **Tokenisasi** – teks diubah menjadi token sub-kata oleh tokenizer model.
3. **Encoder Transformer** – membaca seluruh token sekaligus dan memahami hubungan antarkata
   melalui mekanisme *self-attention*.
4. **Decoder Transformer** – menghasilkan ringkasan kata demi kata dengan *beam search*,
   sambil memperhatikan representasi dari encoder (*cross-attention*).
5. **Artikel panjang** – bila melebihi kapasitas model, artikel dipecah per kalimat menjadi beberapa
   bagian, tiap bagian diringkas, lalu gabungannya diringkas kembali.

### Model
| Model | Arsitektur | Data latih |
|---|---|---|
| `cahya/t5-base-indonesian-summarization-cased` | T5 base (encoder-decoder) | Liputan6 |
| `gaduhhartawan/indobart-base-v2` | BART base (encoder-decoder) | Liputan6 |

### Evaluasi
Kualitas ringkasan diukur dengan **ROUGE** (Recall-Oriented Understudy for Gisting Evaluation):
ROUGE-1 (kesamaan kata), ROUGE-2 (kesamaan pasangan kata), dan ROUGE-L (urutan kata terpanjang yang sama).
Nilai yang ditampilkan adalah F1 dengan rentang 0–1.
""")
    st.caption("UAS Natural Language Processing · Magister Teknik Informatika · Universitas Pamulang")
