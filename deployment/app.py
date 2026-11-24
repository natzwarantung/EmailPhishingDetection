# -*- coding: utf-8 -*-
"""
Prototipe Detektor Email Phishing (Streamlit).

Cara menjalankan (dari folder deployment):
    pip install streamlit torch transformers beautifulsoup4 lxml wordcloud matplotlib
    streamlit run app.py
Peramban akan terbuka di http://localhost:8501.

Isi file ini:
    1. clean_text()        : pembersihan teks, sama persis dengan NB00 saat pelatihan
    2. muat_model()        : memuat model RoBERTa hasil Tri-Training (sekali saja)
    3. prediksi()          : menghitung peluang Phishing dan Legitimate
    4. kata_berpengaruh()  : mencari kata yang paling berpengaruh dengan Integrated Gradients
    5. tampilan            : halaman Streamlit
"""
import html
import json
import os
import random
import re

import matplotlib.pyplot as plt
import streamlit as st
import torch
from bs4 import BeautifulSoup
from transformers import AutoModelForSequenceClassification, RobertaTokenizer
from wordcloud import STOPWORDS, WordCloud

# Lokasi file: app.py boleh berada di folder deployment atau di folder utama proyek
FOLDER = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(FOLDER, "deploy.json")):
    FOLDER = os.path.join(FOLDER, "deployment")
FOLDER_MODEL = os.path.join(FOLDER, "model")
INFO = json.load(open(os.path.join(FOLDER, "deploy.json"), encoding="utf-8"))
EMAIL_ACAK = json.load(open(os.path.join(FOLDER, "samples.json"), encoding="utf-8"))
MAX_TOKEN = INFO["max_length"]          # model hanya membaca 256 token pertama
MAX_KARAKTER = 100_000                   # batas panjang email yang boleh dimasukkan


# ============================================================ 1. clean_text (salinan dari NB00)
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
    """Mengembalikan peluang Legitimate dan Phishing, serta jumlah token email."""
    token = tokenizer(teks_bersih, truncation=True, max_length=MAX_TOKEN, return_tensors="pt")
    with torch.no_grad():
        logit = model(**token).logits[0]
    peluang = torch.softmax(logit, dim=-1)
    jumlah_token = len(tokenizer(teks_bersih)["input_ids"])
    return float(peluang[0]), float(peluang[1]), jumlah_token


# ============================================================ 4. kata yang paling berpengaruh (Integrated Gradients)
def kata_berpengaruh(teks_bersih, langkah=16):
    """Integrated Gradients (Sundararajan dkk., 2017).

    Email diubah perlahan dari titik acuan (semua kata diganti token <pad>) menjadi email asli dalam 16 langkah.
    Pada setiap langkah dihitung gradien skor (logit Phishing - logit Legitimate) terhadap embedding setiap token.
    Rata-rata gradien dikali selisih embedding email asli dan titik acuan menjadi pengaruh setiap token.
    Nilai positif mendorong ke Phishing, nilai negatif mendorong ke Legitimate.
    """
    token = tokenizer(teks_bersih, truncation=True, max_length=MAX_TOKEN, return_tensors="pt")
    ids = token["input_ids"]
    acuan = ids.clone()
    acuan[0, 1:-1] = tokenizer.pad_token_id                   # <s> dan </s> tetap, kata lain jadi <pad>

    embedding = model.get_input_embeddings()
    x = embedding(ids).detach()                                # embedding email asli
    x0 = embedding(acuan).detach()                             # embedding titik acuan
    total_gradien = torch.zeros_like(x)
    for k in range(langkah):
        alpha = (k + 0.5) / langkah                            # titik tengah setiap langkah
        xi = (x0 + alpha * (x - x0)).requires_grad_(True)
        logit = model(inputs_embeds=xi, attention_mask=token["attention_mask"]).logits[0]
        skor = logit[1] - logit[0]
        gradien, = torch.autograd.grad(skor, xi)
        total_gradien += gradien
    pengaruh_token = ((x - x0) * total_gradien / langkah).sum(dim=-1)[0].tolist()

    # gabungkan token menjadi kata: token RoBERTa yang diawali "Ġ" adalah awal kata baru
    potongan = tokenizer.convert_ids_to_tokens(ids[0])
    kata, nilai = [], []
    for tok, p in zip(potongan[1:-1], pengaruh_token[1:-1]):  # lewati <s> dan </s>
        if tok.startswith("Ġ") or not kata:
            kata.append(tok.replace("Ġ", ""))
            nilai.append(p)
        else:
            kata[-1] += tok
            nilai[-1] += p

    # kata yang sama dijumlahkan; tanda baca di tepi kata dan stopword dibuang
    hasil = {}
    for w, p in zip(kata, nilai):
        w = re.sub(r"^[^\w\[\]]+|[^\w\[\]]+$", "", w)
        if w.startswith("[") or (len(w) >= 2 and w not in STOPWORDS and re.search(r"[a-z]", w)):
            hasil[w] = hasil.get(w, 0.0) + p
    return sorted(hasil.items(), key=lambda kv: -abs(kv[1]))


def gambar_word_cloud(daftar):
    """Ukuran kata sesuai besar pengaruhnya; merah mendorong ke Phishing, hijau ke Legitimate."""
    daftar = [(w, p) for w, p in daftar[:24] if p != 0]
    warna = {w: ("#e05a7a" if p > 0 else "#3aa985") for w, p in daftar}
    wc = WordCloud(width=700, height=300, background_color="white", prefer_horizontal=1.0, max_font_size=90,
                   color_func=lambda word, **_: warna[word], random_state=42)
    return wc.generate_from_frequencies({w: abs(p) for w, p in daftar}).to_array()


def gambar_grafik(daftar):
    """Grafik batang delapan kata paling berpengaruh."""
    daftar = daftar[:8][::-1]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh([w for w, _ in daftar], [p for _, p in daftar],
            color=["#e05a7a" if p > 0 else "#3aa985" for _, p in daftar])
    ax.axvline(0, color="#9aa5b5", linewidth=1)
    ax.set_xlabel("pengaruh  (kiri: Legitimate, kanan: Phishing)")
    fig.tight_layout()
    return fig


# ============================================================ 5. tampilan
CONTOH = {
    "Phishing: akun email ditangguhkan": "Action required: your mailbox will be suspended\n\nDear user,\n\nWe detected unusual sign-in activity on your email account. To avoid suspension, verify your account within 24 hours by clicking the link below:\nhttp://secure-verify-mailbox.example/login\n\nIf you do not verify, your account will be permanently closed and all messages will be deleted.\n\nThank you,\nMail Administrator",
    "Phishing: paket tertahan": "Your package is on hold - delivery fee required\n\nDear customer,\n\nWe were unable to deliver your parcel because the shipping fee of $1.99 has not been paid. Your package will be returned to the sender within 48 hours.\n\nTo schedule a new delivery, confirm your address and pay the fee here:\nhttp://parcel-redelivery-center.example/track\n\nCustomer Service Team",
    "Phishing: tagihan belum dibayar": "Overdue invoice - immediate payment needed\n\nHello,\n\nOur records show that invoice INV-20931 is now 15 days overdue. Please review the attached invoice and send the payment today to avoid a late penalty and suspension of your services.\n\nNote that our bank details have changed. Please use the new account in the invoice and reply with the transfer receipt.\n\nRegards,\nAccounts Department",
    "Phishing: hadiah undian": "Congratulations! You have won a $1,000 gift card\n\nDear winner,\n\nYour email address was selected in our monthly customer reward draw. To claim your $1,000 gift card, simply complete the short form and enter your card details for identity verification.\n\nClaim your prize now: http://reward-claim-center.example\n\nThis offer expires tonight.",
    "Legitimate: agenda rapat": "Agenda for Thursday working group call\n\nHi all,\n\nBelow is the draft agenda for Thursday's call. We will review the open issues on the transport draft and discuss the timeline for the next revision. Please send comments to the list before Wednesday so the editors can update the document.\n\nThanks,\nMaria",
    "Legitimate: laporan mingguan": "Weekly project update\n\nHi team,\n\nHere is a short summary of this week. The data cleaning step is finished and the baseline results are in the shared folder. Next week we will run the remaining experiments and start writing the evaluation section.\n\nLet me know if I missed anything before our meeting on Monday.\n\nBest,\nDavid",
    "Legitimate: undangan seminar": "Invitation: guest lecture on machine learning\n\nDear students and faculty,\n\nThe department will host a guest lecture on machine learning in practice next Friday at 10 am in room 301. The speaker will share experiences from building recommendation systems.\n\nThe lecture is open to everyone and no registration is needed. Slides will be shared after the session.\n\nKind regards,\nDepartment Office",
    "Legitimate: diskusi mailing list": "Re: question about the parser option\n\nOn Tuesday, Alex wrote:\n> Does the new parser option also work with the older config files?\n\nYes, it should. The option only changes how comments are handled, so older files are read the same way. I tested it with the sample configs from the previous release and did not see any difference.\n\nIf you find a case that breaks, please open an issue with the file attached.\n\nCheers,\nSam",
}

st.set_page_config(page_title="Detektor Email Phishing", page_icon="🛡️", layout="wide")
if "email" not in st.session_state:
    st.session_state.email = ""
    st.session_state.acak = None                               # email acak yang sedang dipakai


def pakai_contoh():
    pilihan = st.session_state.pilihan_contoh
    if pilihan in CONTOH:
        st.session_state.email = CONTOH[pilihan]
        st.session_state.acak = None


def ambil_email_acak():
    sebelumnya = st.session_state.acak
    st.session_state.acak = random.choice([e for e in EMAIL_ACAK if e is not sebelumnya])
    st.session_state.email = st.session_state.acak["text"]
    st.session_state.pilihan_contoh = "(pilih contoh)"


def bersihkan():
    st.session_state.email = ""
    st.session_state.acak = None
    st.session_state.pilihan_contoh = "(pilih contoh)"


st.title("🛡️ Detektor Email Phishing")
st.caption("Prototipe skripsi: deteksi email phishing secara semi-supervised dengan Tri-Training dan model transformer. "
           f"Model: RoBERTa hasil Tri-Training dengan {INFO['fraction']:.0%} label, membaca {MAX_TOKEN} token pertama.")

kiri, kanan = st.columns([1.1, 1], gap="large")

with kiri:
    st.subheader("Periksa email")
    st.selectbox("Pilih contoh email", ["(pilih contoh)"] + list(CONTOH), key="pilihan_contoh", on_change=pakai_contoh)
    st.button("🎲 Email acak", on_click=ambil_email_acak,
              help="Label email acak baru ditampilkan setelah analisis, sehingga Anda bisa menebak dulu.")
    if st.session_state.acak and st.session_state.email == st.session_state.acak["text"]:
        st.caption("Email acak. Label sebenarnya ditampilkan setelah analisis.")
    st.text_area("Email (subjek di baris pertama, lalu isi email)", key="email", height=300,
                 placeholder="Your account has been suspended\n\nDear user, please verify your account ...")
    tombol1, tombol2 = st.columns(2)
    analisis = tombol1.button("Analisis Email", type="primary")
    tombol2.button("Bersihkan", on_click=bersihkan)
    st.info("Model dilatih dengan email berbahasa Inggris, sehingga hasil untuk email berbahasa lain belum tentu tepat. "
            "Teks yang dianalisis tidak disimpan.")

with kanan:
    st.subheader("Hasil prediksi")
    email = st.session_state.email
    if not analisis:
        st.write("Hasil analisis akan tampil di sini.")
    elif not email.strip():
        st.warning("Email tidak boleh kosong. Tempel email terlebih dahulu.")
    elif len(email) > MAX_KARAKTER:
        st.warning(f"Email terlalu panjang (maksimal {MAX_KARAKTER:,} karakter).".replace(",", "."))
    elif not clean_text(email):
        st.warning("Email tidak berisi kata yang dapat dianalisis.")
    else:
        teks_bersih = clean_text(email)
        p_legit, p_phish, jumlah_token = prediksi(teks_bersih)
        label = "Phishing" if p_phish >= p_legit else "Legitimate"

        if label == "Phishing":
            st.error(f"### {label}  ({p_phish:.2%})\nEmail ini terindikasi phishing. Jangan membuka tautan atau membalas "
                     "dengan data pribadi, lalu laporkan ke tim TI.")
        else:
            st.success(f"### {label}  ({p_legit:.2%})\nEmail ini terlihat wajar. Tetap waspada bila email meminta kata "
                       "sandi, data pribadi, atau pembayaran.")
        st.write(f"Peluang Phishing: **{p_phish:.2%}**")
        st.progress(p_phish)
        st.write(f"Peluang Legitimate: **{p_legit:.2%}**")
        st.progress(p_legit)
        if jumlah_token > MAX_TOKEN:
            st.warning(f"Email ini cukup panjang ({jumlah_token} token). Model hanya membaca {MAX_TOKEN} token pertama.")

        acak = st.session_state.acak
        if acak and email == acak["text"]:                     # kunci jawaban untuk email acak
            label_asli = INFO["labels"][str(acak["label"])]
            hasil = "tebakan model sesuai ✓" if label_asli == label else "tebakan model tidak sesuai ✗"
            st.info(f"**Label sebenarnya: {label_asli}**, {hasil}  \nSkenario: {acak['scenario']}")

        st.subheader("Kata yang paling berpengaruh")
        with st.spinner("Menghitung kata yang paling berpengaruh..."):
            daftar = kata_berpengaruh(teks_bersih)
        if daftar:
            st.image(gambar_word_cloud(daftar))
            st.caption("Semakin besar tulisan, semakin besar pengaruh kata itu. Merah mendorong ke Phishing, hijau "
                       "mendorong ke Legitimate. [URL] = tautan, [EMAIL] = alamat email, [NUM] = angka.")
            st.pyplot(gambar_grafik(daftar))
        with st.expander("Teks setelah dibersihkan"):
            st.write(teks_bersih)

st.caption("Prototipe lokal untuk penelitian skripsi Program Studi Sains Data, Universitas Bunda Mulia. "
           "Hasil deteksi adalah alat bantu, bukan satu-satunya dasar keputusan.")
