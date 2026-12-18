# -*- coding: utf-8 -*-
"""
Logika inti peringkasan teks (tanpa Streamlit) agar mudah diuji dan dipakai ulang.

Berisi:
  * daftar model Transformer peringkas bahasa Indonesia dari Hugging Face
  * pembersihan teks dan pemotongan artikel panjang per kalimat (chunking)
  * fungsi meringkas (beam search, deterministik)
  * metrik ROUGE-1, ROUGE-2, ROUGE-L (F1) yang ditulis ulang agar tanpa dependensi tambahan
"""
import re
import time
from collections import Counter

# ---------------------------------------------------------------------------
# Model yang tersedia (keduanya dilatih pada dataset Liputan6)
# ---------------------------------------------------------------------------
MODELS = {
    "T5 Base Indonesia (cahya)": {
        "repo": "cahya/t5-base-indonesian-summarization-cased",
        "arsitektur": "T5 (encoder-decoder Transformer)",
        "max_input": 512,
    },
    "IndoBART v2 (gaduhhartawan)": {
        "repo": "gaduhhartawan/indobart-base-v2",
        "arsitektur": "BART (encoder-decoder Transformer)",
        "max_input": 1024,
    },
}


def load_model(repo):
    """Memuat tokenizer dan model seq2seq dari Hugging Face (diunduh sekali, lalu di-cache)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo).to(device)
    model.eval()
    return tokenizer, model, device


# ---------------------------------------------------------------------------
# Praproses teks
# ---------------------------------------------------------------------------
def bersihkan_teks(teks):
    """Menghapus spasi berlebih, baris kosong ganda, dan karakter kontrol."""
    teks = teks.replace("\r", "\n")
    teks = re.sub(r"[\t\x0b\x0c]", " ", teks)
    teks = re.sub(r"\n{2,}", "\n", teks)
    teks = re.sub(r"[ ]{2,}", " ", teks)
    return teks.strip()


def pecah_kalimat(teks):
    """Memecah teks menjadi kalimat berdasarkan tanda baca akhir . ! ? diikuti spasi/baris baru."""
    teks = bersihkan_teks(teks).replace("\n", " ")
    kalimat = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(])", teks)
    return [k.strip() for k in kalimat if k.strip()]


def potong_per_bagian(teks, tokenizer, max_tokens):
    """
    Membagi artikel panjang menjadi beberapa bagian yang masing-masing <= max_tokens,
    tanpa memotong di tengah kalimat. Kalimat yang sendirian sudah terlalu panjang tetap
    dijadikan satu bagian (nanti dipotong oleh tokenizer).
    """
    bagian, sekarang, panjang = [], [], 0
    for k in pecah_kalimat(teks):
        n = len(tokenizer.encode(k, add_special_tokens=False))
        if sekarang and panjang + n > max_tokens:
            bagian.append(" ".join(sekarang))
            sekarang, panjang = [], 0
        sekarang.append(k)
        panjang += n
    if sekarang:
        bagian.append(" ".join(sekarang))
    return bagian


def hitung_kata(teks):
    return len(re.findall(r"\w+", teks))


# ---------------------------------------------------------------------------
# Peringkasan
# ---------------------------------------------------------------------------
def _generate(teks, tokenizer, model, device, max_input, min_len, max_len, num_beams):
    import torch

    enc = tokenizer(teks, return_tensors="pt", truncation=True, max_length=max_input).to(device)
    enc.pop("token_type_ids", None)  # beberapa tokenizer BART mengembalikan kolom ini
    with torch.no_grad():
        out = model.generate(
            **enc,
            min_length=min_len,
            max_length=max_len,
            num_beams=num_beams,
            repetition_penalty=2.5,
            no_repeat_ngram_size=2,
            length_penalty=1.0,
            early_stopping=True,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()


def ringkas(teks, tokenizer, model, device, max_input=512, min_len=30, max_len=120, num_beams=4):
    """
    Meringkas satu artikel.
    Artikel pendek diringkas langsung. Artikel yang lebih panjang dari kapasitas model
    dipecah per bagian, tiap bagian diringkas, lalu gabungan ringkasan diringkas sekali lagi.
    Mengembalikan (ringkasan, info) dengan info berisi jumlah token, jumlah bagian, dan waktu.
    """
    t0 = time.time()
    teks = bersihkan_teks(teks)
    n_token = len(tokenizer.encode(teks))
    batas = max_input - 16

    if n_token <= batas:
        hasil, n_bagian = _generate(teks, tokenizer, model, device, max_input, min_len, max_len, num_beams), 1
    else:
        bagian = potong_per_bagian(teks, tokenizer, batas)
        n_bagian = len(bagian)
        sub = [_generate(b, tokenizer, model, device, max_input, max(10, min_len // 2), max_len, num_beams)
               for b in bagian]
        gabungan = " ".join(sub)
        if len(tokenizer.encode(gabungan)) > max_len:
            hasil = _generate(gabungan, tokenizer, model, device, max_input, min_len, max_len, num_beams)
        else:
            hasil = gabungan

    info = {"token_input": n_token, "jumlah_bagian": n_bagian, "waktu_detik": round(time.time() - t0, 2),
            "kata_input": hitung_kata(teks), "kata_ringkasan": hitung_kata(hasil)}
    info["rasio_kompresi_%"] = round(100 * info["kata_ringkasan"] / max(info["kata_input"], 1), 1)
    return hasil, info


# ---------------------------------------------------------------------------
# ROUGE (Lin, 2004) - F1 berbasis token kata, huruf kecil
# ---------------------------------------------------------------------------
def _token(teks):
    return re.findall(r"\w+", teks.lower())


def _ngram(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _f1(overlap, n_pred, n_ref):
    if n_pred == 0 or n_ref == 0 or overlap == 0:
        return 0.0
    p, r = overlap / n_pred, overlap / n_ref
    return 2 * p * r / (p + r)


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge(prediksi, referensi):
    """Mengembalikan dict skor F1 ROUGE-1, ROUGE-2, dan ROUGE-L (0-1)."""
    p, r = _token(prediksi), _token(referensi)
    skor = {}
    for n in (1, 2):
        gp, gr = _ngram(p, n), _ngram(r, n)
        skor[f"ROUGE-{n}"] = _f1(sum((gp & gr).values()), sum(gp.values()), sum(gr.values()))
    skor["ROUGE-L"] = _f1(_lcs(p, r), len(p), len(r))
    return {k: round(v, 4) for k, v in skor.items()}


# ---------------------------------------------------------------------------
# Membaca file unggahan
# ---------------------------------------------------------------------------
def baca_file(nama, data):
    """Membaca isi .txt, .pdf, atau .docx dari bytes."""
    nama = nama.lower()
    if nama.endswith(".txt"):
        for enc in ("utf-8", "latin-1"):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                continue
    if nama.endswith(".pdf"):
        import io
        from pypdf import PdfReader
        return "\n".join((hal.extract_text() or "") for hal in PdfReader(io.BytesIO(data)).pages)
    if nama.endswith(".docx"):
        import io
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    raise ValueError("Format file belum didukung. Gunakan .txt, .pdf, atau .docx")


def baca_tabel(nama, data):
    """
    Membaca data evaluasi dari .csv atau .xlsx.
    CSV dari Excel berbahasa Indonesia biasanya memakai pemisah titik koma (;),
    jadi beberapa pemisah dan encoding dicoba berurutan.
    """
    import io
    import pandas as pd
    nama = nama.lower()
    if nama.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    dikenal = {"artikel", "article", "clean_article", "text", "ringkasan", "summary", "clean_summary"}
    cadangan = None
    for enc in ("utf-8-sig", "latin-1"):
        for sep in (";", ",", "\t", None):
            try:
                df = pd.read_csv(io.BytesIO(data), sep=sep, engine="python", encoding=enc)
            except Exception:
                continue
            df.columns = [str(c).strip() for c in df.columns]
            if len(dikenal & {c.lower() for c in df.columns}) >= 2:
                return df                      # pemisah yang menghasilkan kolom artikel & ringkasan
            if cadangan is None and df.shape[1] >= 2:
                cadangan = df
    if cadangan is not None:
        return cadangan
    raise ValueError("File tidak dapat dibaca. Pastikan ada dua kolom: artikel dan ringkasan.")


CONTOH_ARTIKEL = (
    "Pemerintah kota meluncurkan program pengelolaan sampah berbasis bank sampah di 50 kelurahan mulai "
    "pekan ini. Melalui program tersebut, warga dapat menyetorkan sampah plastik, kertas, dan logam yang "
    "sudah dipilah ke bank sampah terdekat dan menerima saldo tabungan yang dapat ditukar dengan kebutuhan "
    "pokok atau dibayarkan untuk tagihan listrik. Kepala Dinas Lingkungan Hidup mengatakan volume sampah "
    "yang masuk ke tempat pembuangan akhir saat ini mencapai lebih dari 1.200 ton per hari dan terus "
    "meningkat setiap tahun. Dengan bank sampah, pemerintah menargetkan pengurangan sampah hingga 20 persen "
    "dalam dua tahun ke depan. Setiap kelurahan akan mendapatkan pendampingan dari petugas dinas serta "
    "pelatihan bagi pengurus bank sampah mengenai pencatatan, penimbangan, dan penjualan sampah ke pengepul. "
    "Selain itu, sekolah-sekolah di wilayah tersebut diminta ikut terlibat dengan mengajak siswa membawa "
    "sampah terpilah dari rumah setiap hari Jumat. Sejumlah warga menyambut baik program ini karena selain "
    "membantu menjaga kebersihan lingkungan, mereka juga memperoleh tambahan penghasilan. Namun, beberapa "
    "warga berharap pemerintah menyediakan jadwal penjemputan sampah agar warga lanjut usia tidak kesulitan "
    "membawa sampah ke lokasi bank sampah. Pemerintah kota menyatakan akan mengevaluasi program ini setiap "
    "tiga bulan dan memperluasnya ke seluruh kelurahan apabila hasilnya sesuai target."
)
