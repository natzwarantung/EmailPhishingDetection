# -*- coding: utf-8 -*-
"""
Prototipe Detektor Email Phishing (Streamlit).

Cara menjalankan (dari folder deployment):
    pip install -r requirements.txt
    streamlit run app.py
Peramban akan terbuka di http://localhost:8501.

Isi file ini:
    1. clean_text()        : pembersihan teks, sama persis dengan NB00 saat pelatihan
    2. muat_model()        : memuat model RoBERTa hasil Tri-Training (sekali saja)
    3. prediksi()          : menghitung peluang email termasuk Phishing
    4. kata_berpengaruh()  : mencari kata yang paling berpengaruh dengan Integrated Gradients
    5. tampilan            : kotak email, tombol Analisis Email, dan hasilnya
"""
import html
import json
import os
import re

import streamlit as st
import torch
from bs4 import BeautifulSoup
from transformers import AutoModelForSequenceClassification, RobertaTokenizer
from wordcloud import STOPWORDS, WordCloud

FOLDER = os.path.dirname(os.path.abspath(__file__))
FOLDER_MODEL = os.path.join(FOLDER, "model")
INFO = json.load(open(os.path.join(FOLDER, "deploy.json"), encoding="utf-8"))
MAX_TOKEN = INFO["max_length"]           # model hanya membaca 256 token pertama
MAX_KARAKTER = 100_000                   # batas panjang email yang boleh dimasukkan


# ============================================================ 1. clean_text (salinan dari NB00, jangan diubah)
MAX_CHARS = 3000
SHORTCUT_TOKENS = ["jose", "nazario", "monkey.org", "monkey",
                   "enron", "enronxgate", "ect", "hou", "hpl", "kaminski", "vkamins", "vince",
                   "houston", "louise", "kitchen", "westdesk", "hourahead", "ena", "ees", "epmi", "eol"]
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
CF_EMAIL_RE = re.compile(r"\[email(?:\s|&#160;|\xa0)*protected\]", re.I)
PHONE_RE = re.compile(r"(?<![\w\[])(?!\d{1,3}(?:[,.]\d{3})+(?![\d.,]))\+?\d[\d\s().-]{7,}\d(?![\w\]])")
YEAR_RE = re.compile(r"\b(?:19[5-9]\d|20[0-4]\d)\b")
NUM_RE = re.compile(r"\b\d{1,3}(?:[,.]\d{3})+\b|\b\d{3,}\b")
PLACEHOLDER_RE = re.compile(r"\[(url|email|phone|year|num)\]", re.I)
SHORTCUT_RE = re.compile(r"\b(?:" + "|".join(sorted((re.escape(t) for t in SHORTCUT_TOKENS), key=len, reverse=True))
                         + r")\b", re.I)
SPACE_PUNCT_RE = re.compile(r"\s+([,.!?;:)])")
INVISIBLE_RE = re.compile(r"[​-‏ - ⁠﻿\xad�]")
REPEAT_RE = re.compile(r"([^\w\s\[\]])\1{2,}")
JUNK_TOKEN_RE = re.compile(r"(?<![\w\[])[A-Za-z0-9+/=_-]{30,}(?![\w\]])")
WS_RE = re.compile(r"\s+")


def clean_text(text, max_chars=MAX_CHARS):
    t = html.unescape(text)
    if re.search(r"</?[a-zA-Z][^>]*>", t):                  # buang tag HTML bila ada
        soup = BeautifulSoup(t, "lxml")
        for tag in soup(["script", "style", "head"]):
            tag.decompose()
        t = soup.get_text(" ")
    t = INVISIBLE_RE.sub("", t).lower()
    t = PLACEHOLDER_RE.sub(lambda m: f" [{m.group(1).upper()}] ", t)
    t = CF_EMAIL_RE.sub(" [EMAIL] ", t)
    t = URL_RE.sub(" [URL] ", t)
    t = EMAIL_RE.sub(" [EMAIL] ", t)
    t = SHORTCUT_RE.sub(" ", t)
    t = YEAR_RE.sub(" [YEAR] ", t)
    t = PHONE_RE.sub(" [PHONE] ", t)
    t = JUNK_TOKEN_RE.sub(" ", t)
    t = NUM_RE.sub(" [NUM] ", t)
    t = REPEAT_RE.sub(r"\1", t)
    t = WS_RE.sub(" ", t).strip()
    t = SPACE_PUNCT_RE.sub(r"\1", t)
    return t[:max_chars]


# ============================================================ 2. memuat model (sekali saja, lalu disimpan Streamlit)
@st.cache_resource
def muat_model():
    tokenizer = RobertaTokenizer.from_pretrained(FOLDER_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FOLDER_MODEL)
    model.eval()
    return tokenizer, model


tokenizer, model = muat_model()


# ============================================================ 3. prediksi
def prediksi(teks_bersih):
    """Mengembalikan peluang email termasuk Phishing (0 sampai 1)."""
    token = tokenizer(teks_bersih, truncation=True, max_length=MAX_TOKEN, return_tensors="pt")
    with torch.no_grad():
        peluang = torch.softmax(model(**token).logits[0], dim=-1)
    return float(peluang[1])                                   # indeks 0 = Legitimate, 1 = Phishing


# ============================================================ 4. kata yang paling berpengaruh (Integrated Gradients)
def kata_berpengaruh(teks_bersih, langkah=16):
    """Integrated Gradients (Sundararajan dkk., 2017).

    Email diubah perlahan dari titik acuan (semua kata diganti token <pad>) menjadi email asli dalam 16 langkah.
    Pada setiap langkah dihitung gradien skor (logit Phishing - logit Legitimate) terhadap embedding setiap token.
    Nilai positif mendorong ke Phishing, nilai negatif mendorong ke Legitimate.
    """
    token = tokenizer(teks_bersih, truncation=True, max_length=MAX_TOKEN, return_tensors="pt")
    ids = token["input_ids"]
    acuan = ids.clone()
    acuan[0, 1:-1] = tokenizer.pad_token_id                   # <s> dan </s> tetap, kata lain jadi <pad>

    embedding = model.get_input_embeddings()
    x = embedding(ids).detach()
    x0 = embedding(acuan).detach()
    total_gradien = torch.zeros_like(x)
    for k in range(langkah):
        xi = (x0 + (k + 0.5) / langkah * (x - x0)).requires_grad_(True)
        logit = model(inputs_embeds=xi, attention_mask=token["attention_mask"]).logits[0]
        total_gradien += torch.autograd.grad(logit[1] - logit[0], xi)[0]
    pengaruh = ((x - x0) * total_gradien / langkah).sum(dim=-1)[0].tolist()

    # token RoBERTa yang diawali "Ġ" adalah awal kata baru; potongan kata yang sama digabung
    hasil, kata, nilai = {}, "", 0.0
    for tok, p in zip(tokenizer.convert_ids_to_tokens(ids[0])[1:-1] + ["Ġ"], pengaruh[1:-1] + [0.0]):
        if tok.startswith("Ġ") and kata:
            w = re.sub(r"^[^\w\[\]]+|[^\w\[\]]+$", "", kata)  # buang tanda baca di tepi kata
            if w.startswith("[") or (len(w) >= 2 and w not in STOPWORDS and re.search(r"[a-z]", w)):
                hasil[w] = hasil.get(w, 0.0) + nilai
            kata, nilai = "", 0.0
        kata, nilai = kata + tok.replace("Ġ", ""), nilai + p
    return sorted(hasil.items(), key=lambda kv: -abs(kv[1]))[:24]


def gambar_word_cloud(daftar):
    """Ukuran kata sesuai besar pengaruhnya; merah mendorong ke Phishing, hijau ke Legitimate."""
    daftar = [(w, p) for w, p in daftar if p != 0]
    warna = {w: ("#e05a7a" if p > 0 else "#3aa985") for w, p in daftar}
    wc = WordCloud(width=900, height=320, background_color="white", prefer_horizontal=1.0, max_font_size=90,
                   color_func=lambda word, **_: warna[word], random_state=42)
    return wc.generate_from_frequencies({w: abs(p) for w, p in daftar}).to_array()


# ============================================================ 5. tampilan
st.set_page_config(page_title="Detektor Email Phishing", page_icon="🛡️")
st.title("🛡️ Detektor Email Phishing")
st.caption("Prototipe skripsi: deteksi email phishing berbasis semi-supervised learning dengan Tri-Training "
           f"dan transformer. Model: RoBERTa hasil Tri-Training, membaca {MAX_TOKEN} token pertama.")

email = st.text_area("Email (subjek di baris pertama, lalu isi email)", height=320,
                     placeholder="Your account has been suspended\n\nDear user, please verify your account ...")

if st.button("Analisis Email", type="primary", width="stretch"):
    teks_bersih = clean_text(email)
    if not email.strip():
        st.warning("Email tidak boleh kosong. Tempel email terlebih dahulu.")
    elif len(email) > MAX_KARAKTER:
        st.warning("Email terlalu panjang (maksimal 100.000 karakter).")
    elif not teks_bersih:
        st.warning("Email tidak berisi kata yang dapat dianalisis.")
    else:
        p_phishing = prediksi(teks_bersih)
        if p_phishing >= 0.5:
            st.error(f"### Phishing ({p_phishing:.2%})\nEmail ini terindikasi phishing. Jangan membuka tautan atau "
                     "membalas dengan data pribadi, lalu laporkan ke tim TI.")
        else:
            st.success(f"### Legitimate ({1 - p_phishing:.2%})\nEmail ini terlihat wajar. Tetap waspada bila email "
                       "meminta kata sandi, data pribadi, atau pembayaran.")
        st.write(f"Peluang Phishing: **{p_phishing:.2%}**  |  Peluang Legitimate: **{1 - p_phishing:.2%}**")

        st.subheader("Kata yang paling berpengaruh")
        with st.spinner("Menghitung kata yang paling berpengaruh..."):
            daftar = kata_berpengaruh(teks_bersih)
        if daftar:
            st.image(gambar_word_cloud(daftar), width="stretch")
            st.caption("Semakin besar tulisan, semakin besar pengaruh kata itu. Merah mendorong ke Phishing, hijau "
                       "mendorong ke Legitimate. [URL] = tautan, [EMAIL] = alamat email, [NUM] = angka.")

st.caption("Model dilatih dengan email berbahasa Inggris. Teks yang dianalisis tidak disimpan. "
           "Hasil deteksi adalah alat bantu, bukan satu-satunya dasar keputusan.")
