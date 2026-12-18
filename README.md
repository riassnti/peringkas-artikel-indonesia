# Peringkasan Teks Otomatis Artikel Berbahasa Indonesia Berbasis Transformer

Aplikasi web (Python + Streamlit) untuk meringkas artikel berbahasa Indonesia secara abstraktif
menggunakan model Transformer encoder-decoder dari Hugging Face:

| Model | Arsitektur | Data latih |
|---|---|---|
| `cahya/t5-base-indonesian-summarization-cased` | T5 base | Liputan6 |
| `gaduhhartawan/indobart-base-v2` | BART base | Liputan6 |

Fitur:
1. **Ringkas Artikel**: input teks langsung atau upload file .txt/.pdf/.docx, lalu atur panjang ringkasan dan beam search.
2. **Bandingkan Model**: hasil T5 dan IndoBART ditampilkan berdampingan.
3. **Evaluasi ROUGE**: upload CSV (`artikel`, `ringkasan`), lalu dapatkan rata-rata ROUGE-1/2/L tiap model.
4. **Tentang**: penjelasan cara kerja Transformer di aplikasi ini.

Artikel yang lebih panjang dari kapasitas model dipecah per kalimat, tiap bagian diringkas, lalu
gabungannya diringkas kembali.

---

## A. Online dan gratis: Streamlit Community Cloud

Butuh akun GitHub dan akun Streamlit (login memakai akun GitHub). Tidak perlu kartu kredit.

**1. Unggah kode ke GitHub**
1. Login ke https://github.com lalu klik **New** (repository baru).
2. Beri nama, misalnya `peringkas-artikel-indonesia`, pilih **Public**, lalu klik **Create repository**.
3. Klik tautan **uploading an existing file**, seret file `app.py`, `summarizer.py`,
   `requirements.txt`, `README.md`, dan `contoh_evaluasi.csv`, lalu klik **Commit changes**.

**2. Deploy di Streamlit**
1. Buka https://share.streamlit.io dan login dengan akun GitHub (izinkan akses saat diminta).
2. Klik **Create app** lalu pilih deploy dari GitHub.
3. Isi **Repository** dengan repository tadi, **Branch** `main`, dan **Main file path** `app.py`.
   Boleh juga mengisi **App URL**, misalnya `peringkas-artikel-indonesia`.
4. Buka **Advanced settings**, pilih **Python 3.11**, lalu klik **Deploy**.
5. Tunggu instalasi selesai (sekitar 5–10 menit). Link aplikasi berbentuk
   `https://<nama>.streamlit.app` dan bisa dibuka siapa saja.

Catatan:
- Ringkasan pertama butuh 1–3 menit karena server mengunduh model.
- Agar muat di batas memori hosting gratis, hanya satu model yang disimpan di memori. Saat berganti
  model, model sebelumnya dilepas dan model baru dimuat ulang (beberapa puluh detik).
- Aplikasi akan "tidur" bila lama tidak dibuka. Klik tombol untuk membangunkannya, lalu tunggu sebentar.
- Bila muncul pesan bahwa aplikasi melebihi batas sumber daya, buka menu **Manage app → Reboot app**.

## B. Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
Buka http://localhost:8501. Model diunduh otomatis saat pertama dipakai (±900 MB untuk T5 dan
±500 MB untuk IndoBART).

Supaya bisa dibuka dari perangkat lain di Wi-Fi yang sama:
`python -m streamlit run app.py --server.address 0.0.0.0`, lalu bagikan `http://<IP-laptop>:8501`.

Catatan Windows: bila muncul pesan *"An Application Control policy has blocked this file"*,
Smart App Control memblokir file torch. Gunakan cara A (online) sebagai gantinya.

## C. Data untuk evaluasi ROUGE

Gunakan dataset **Liputan6** (Koto dkk., 2020), berisi 215.827 pasangan artikel-ringkasan berita.
Ambil beberapa puluh baris dari set uji, simpan sebagai CSV dengan kolom `artikel` dan `ringkasan`,
lalu unggah di tab **Evaluasi ROUGE**. File `contoh_evaluasi.csv` hanya contoh format.
