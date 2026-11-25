# Pengembangan Model Deteksi Email Phishing Berbasis Semi-Supervised Learning Menggunakan Tri-Training dan Transformer
Skripsi Natzwa Novena Rantung (36230026), Program Studi Sains Data, Universitas Bunda Mulia

BERT · DistilBERT · RoBERTa | data berlabel Zenodo + email modern tanpa label hasil scraping | prototipe Streamlit

Seluruh pipeline penelitian ada di notebook (`notebooks/*.ipynb`), dan prototipe aplikasinya ada di `deployment/app.py` (lihat bagian **Prototipe aplikasi web**). Tidak ada paket tersembunyi.
Konfigurasi dan seluruh fungsi berada di `notebooks/00_config_and_utils.ipynb`, yang otomatis dimuat oleh notebook lain lewat `%run`.

## Struktur repositori
```
skripsi_phishing_ssl/
├── notebooks/        # 00–08: konfigurasi, scraping, dataset, EDA, preprocessing, tuning, baseline, Tri-Training, evaluasi
├── deployment/       # prototipe aplikasi web Streamlit (app.py, deploy.json, samples.json, requirements.txt, screenshots/)
├── figures/          # grafik yang dihasilkan notebook (eda_*, tuning_*, tri_*, eval_*)
│   └── diagram/      # diagram alur penelitian
├── results/          # tabel hasil eksperimen per notebook (02_* … 08_*, dalam .csv/.json/.md/.tex)
└── README.md
```
Folder `data/`, `checkpoints/`, dan `deployment/model/` dibuat otomatis saat notebook dijalankan dan tidak disertakan di repositori karena ukurannya besar.

## Urutan menjalankan

| No | Notebook | Di mana | Output |
|----|----------|---------|--------|
| 01 | `01_scraping_unlabeled` | Laptop/Colab (CPU), beberapa jam, bisa dilanjutkan | `data/processed/unlabeled_scraped.csv` |
| 02 | `02_labeled_dataset` | CPU | `data/processed/{train,val,test}.csv` (scam 419 dibatasi, split per kelompok email hampir-sama) |
| 03 | `03_eda` | CPU | `figures/eda_*.png` |
| 04 | `04_preprocessing` | CPU (Colab disarankan untuk statistik token) | `results/04_preprocessed.pkl` (termasuk **test eksternal modern**), `results/04_external_manual_check.csv` |
| 05 | `05_hyperparameter_tuning` | **GPU** | `results/05_tuning.pkl` |
| 06 | `06_baseline_training` | **GPU** | `checkpoints/baseline/` (baseline per porsi label, batas atas 100%, baseline **tanpa** class weights untuk ablasi) |
| 07 | `07_tri_training` | **GPU** (terlama, bisa dilanjutkan) | Kurva konvergensi, Tri-Training utama dengan aturan Zhou & Li, Tri-Training tanpa class weights → `checkpoints/tri/`, `results/07_*` |
| 08 | `08_evaluation` | **GPU** | `results/08_*.csv`: tabel artikel dengan AUC per model, signifikansi, **ablasi 2×2**, **test eksternal modern**, pembanding TF-IDF, trade-off deployment; model terpilih ke `deployment/` |

## Prototipe aplikasi web (Streamlit)

Folder `deployment/` berisi **Detektor Email Phishing**, aplikasi web sederhana yang memakai model terbaik dari penelitian ini:
RoBERTa hasil Tri-Training dengan 10% data berlabel (*seed* 44), dipilih otomatis oleh NB08 berdasarkan data validasi.

| Metrik model terpilih | Nilai |
|---|---|
| F1-macro validasi | 98,91% |
| Akurasi / F1-macro uji internal (1.150 email Zenodo) | 98,61% / 98,55% |
| AUC uji internal | 99,82% |
| F1-macro uji eksternal (739 email modern) | 88,59% |

![Tampilan utama aplikasi](deployment/screenshots/tampilan_utama.png)

### Fitur
- **Prediksi label** *Phishing* atau *Legitimate* beserta peluang kedua kelas (softmax) dan saran tindakan.
- **Kata yang paling berpengaruh**, dihitung dengan *Integrated Gradients* (16 langkah) dan ditampilkan sebagai *word cloud*
  (merah = mendorong ke *phishing*, hijau = mendorong ke *legitimate*) serta grafik batang 8 kata teratas.
- **8 contoh email** siap pakai (4 *phishing*, 4 *legitimate*) yang ditulis khusus untuk aplikasi, bukan diambil dari dataset.
- **Email acak**: 20 email dengan label tersembunyi; label sebenarnya dan skenarionya baru muncul setelah analisis.
- **Teks setelah dibersihkan**: menampilkan teks yang benar-benar dibaca model. Pembersihannya memakai `clean_text`
  yang sama persis dengan NB00, sehingga prediksi di aplikasi konsisten dengan hasil penelitian.
- Validasi masukan: email kosong, email tanpa kata, email lebih dari 100.000 karakter, dan peringatan bila email lebih panjang dari 256 token.

| Hasil prediksi email *phishing* | Email acak dengan label sebenarnya |
|---|---|
| ![Hasil prediksi phishing](deployment/screenshots/hasil_phishing.png) | ![Email acak](deployment/screenshots/email_acak.png) |

### Isi folder `deployment/`
| Berkas | Isi |
|---|---|
| `app.py` | Seluruh kode aplikasi (±280 baris Python): pembersihan teks, prediksi, *Integrated Gradients*, *word cloud*, dan tampilan |
| `deploy.json` | Informasi model terpilih dari NB08 (model, porsi label, *seed*, metrik) |
| `samples.json` | 20 email untuk fitur Email acak |
| `requirements.txt` | Daftar pustaka Python yang dibutuhkan aplikasi |
| `.streamlit/config.toml` | Tema warna dan pengaturan agar aplikasi hanya terbuka di `localhost` |
| `email_uji_baru.txt` | 10 email uji baru (5 *phishing*, 5 *legitimate*) di luar dataset, untuk pengujian tambahan |
| `screenshots/` | Tangkapan layar untuk README |
| `model/` | Model RoBERTa dan *tokenizer* (**tidak ada di repositori**, unduh dari Google Drive, lihat langkah 1 di bawah) |

### Cara menjalankan
1. **Siapkan model.** File `model.safetensors` berukuran ±476 MB, melebihi batas GitHub 100 MB, sehingga folder `deployment/model/`
   tidak diunggah. Unduh folder `model` dari [Google Drive](https://drive.google.com/drive/folders/13BDgLnz6QW7LoA_ESnFG1khtgZC-n4CH?usp=sharing)
   (7 file, sekitar 476 MB), lalu letakkan di dalam folder `deployment/` sehingga menjadi `deployment/model/config.json`,
   `deployment/model/model.safetensors`, dan seterusnya. Model juga dapat dibuat ulang dengan menjalankan NB01 sampai NB08.
2. **Pasang pustaka** (Python 3.10 atau lebih baru):
   ```bash
   cd deployment
   pip install -r requirements.txt
   ```
3. **Jalankan aplikasi:**
   ```bash
   streamlit run app.py
   ```
   Browser akan terbuka di `http://localhost:8501`. Tempel subjek dan isi email (subjek di baris pertama), pilih contoh email,
   atau tekan **Email acak**, lalu tekan **Analisis Email**. Tekan `Ctrl + C` di terminal untuk menghentikan aplikasi.

Aplikasi tidak membutuhkan GPU maupun internet setelah pustaka terpasang. Pada CPU dua inti, prediksi satu email memerlukan
sekitar 93 ms dan *word cloud* sekitar 2,4 sampai 3,3 detik. Teks email yang dianalisis tidak disimpan.

### Uji coba
- **20 email acak** di `samples.json` (10 *phishing*, 10 *legitimate*) seluruhnya diprediksi benar, dengan waktu prediksi rata-rata 93 ms per email pada CPU.
- **10 email uji baru** di `email_uji_baru.txt` juga seluruhnya diprediksi benar.

> Catatan: model dilatih dengan email berbahasa Inggris dan membaca 256 token pertama. Hasil deteksi adalah alat bantu,
> bukan satu-satunya dasar keputusan. Email yang meminta kata sandi, data pribadi, atau pembayaran tetap perlu diverifikasi lewat saluran resmi.

## Mulai dari nol (disarankan untuk run final)
1. *Clone* repositori ini (atau salin folder `notebooks/` + README ke folder baru).
2. Buka notebook di folder `notebooks/` dan jalankan berurutan 01 → 08. Semua folder (`data/`, `results/`, `checkpoints/`, `figures/`, `deployment/`) dibuat otomatis.
3. Hanya hasil NB01 yang ingin diulang? Set `RESET_SCRAPED_DATA = True` di sel konfigurasi NB01, jalankan sekali, lalu kembalikan ke `False`.

> Setiap notebook memeriksa versi `00_config_and_utils.ipynb` dan berhenti dengan pesan jelas bila versinya tidak cocok.
> Jadi selalu ganti **semua** file `.ipynb` sekaligus.

## Cara pakai di Google Colab (opsional)
1. Upload folder ini ke Google Drive sebagai `MyDrive/skripsi_phishing_ssl/`.
2. Buka notebook dari `MyDrive/skripsi_phishing_ssl/notebooks/`, lalu pilih **Runtime → Change runtime type → T4 GPU** (untuk 05–08).
3. Jalankan **sel pertama** (mount Drive + `%run ./00_config_and_utils.ipynb`), lalu sel-sel berikutnya berurutan.
   Jika nama folder berbeda, ubah `PROJECT_DIR` di sel pertama (harus menunjuk ke folder `notebooks`).

Di laptop (Jupyter/VS Code), cukup buka notebook dari folder `notebooks/`. NB00 otomatis memakai folder di atasnya sebagai folder project,
sehingga `data/`, `results/`, `figures/`, `checkpoints/`, dan `deployment/` tetap berada di root repositori.

## Menjalankan di laptop (mis. RTX 3050 6 GB, RAM 8 GB)
Cukup jalankan seperti biasa di VS Code. NB00 otomatis menyesuaikan diri dengan GPU:
saat training, setiap batch 16 dimasukkan ke GPU per 8 email (gradien dijumlahkan), sehingga muat di VRAM 6 GB dengan hasil yang setara.
Saat NB00 dimuat, GPU, VRAM, dan RAM bebas dicetak. Bila muncul peringatan RAM, tutup browser dan notebook lain dulu.
NB05 = 9 run, NB07 paling lama (sebaiknya semalaman). Semua bisa dilanjutkan bila terhenti: cukup jalankan ulang.

**Uji cepat dulu:** set `SMOKE = True` di `00_config_and_utils.ipynb`, lalu jalankan 02→08. Data akan diperkecil dan training hanya 1 epoch.
Kalau semuanya lancar, kembalikan ke `SMOKE = False`.

## Data
- **Berlabel:** *Phishing Email Curated Datasets* — Champa, Rabbi & Zibran (Idaho State University), Zenodo
  DOI [10.5281/zenodo.8339691](https://doi.org/10.5281/zenodo.8339691), CC BY 4.0. Diunduh otomatis dan diverifikasi MD5 di NB02.
  - `Nazario_5.csv`: phishing (Nazario Phishing Corpus) + legitimate (SpamAssassin, TREC-05/06/07, CEAS-08)
  - `Nigerian_5.csv`: scam advance-fee/419 + legitimate dari 5 korpus yang sama
  - `Enron.csv`: **hanya email ham (label 0)** sebagai tambahan kelas Legitimate (email korporat).
    Spam Enron tidak dipakai karena spam iklan ≠ phishing. Atur lewat `USE_ENRON_HAM`, `ENRON_HAM_N`, `MAX_LEGIT_PER_PHISHING`.
- **Tidak berlabel** (NB01):
  - ScamWarners.com (email scam): web scraping yang mematuhi robots.txt. Situs ini memasang Cloudflare;
    jika muncul halaman blokir, scraping berhenti (tidak diakali) dan email yang sudah terkumpul tetap dipakai.
  - [Phishing Pot](https://github.com/rf-peixoto/phishing_pot) (email phishing asli dari honeypot, CC BY-NC 4.0, wajib atribusi):
    melengkapi sisi scam sampai `TARGET_SCAM`. Dengan `git` (mis. Colab) hanya sampel yang diperlukan yang diunduh;
    tanpa `git` (mis. Windows) otomatis memakai arsip ZIP repositori (±1 GB, unduhan bisa dilanjutkan).
    Commit yang dipakai dicatat di `results/01_phishing_pot_source.json`.
  - **Arsip teks resmi IETF** (email profesional, mailing list `ietf@ietf.org`): file mbox bulanan `YYYY-MM.mail`
    dari `https://www.ietf.org/ietf-ftp/ietf-mail-archive/ietf/` (2015–2022), diunduh lewat HTTPS dengan robots.txt dicek.
    Bulan yang dipakai dicatat di `results/01_ietf_source.json`.
  - **Bukti etika untuk lampiran skripsi** (dibuat otomatis oleh NB01): `results/01_robots_scamwarners.txt` (snapshot robots.txt + tanggal akses),
    `results/01_robots_compliance.csv` (tabel kepatuhan), dan `data/raw/scraped/access_log.csv` (log setiap request HTTP).

### Pencegahan *shortcut learning*
Beberapa pola hanya muncul di satu kelas karena cara dataset dikumpulkan, misalnya nama inbox Nazario (`jose@monkey.org`),
token Enron (`enron`, `ect`, `hou`, `kaminski`), format Enron (huruf kecil semua, spasi sebelum tanda baca), dan tahun.
`clean_text` di NB00 menghapus/menormalkan semuanya, dan NB03 bagian 4 membuktikannya dengan tabel sebelum/sesudah.
NB03 juga punya **detektor token shortcut otomatis**. Jika muncul nama orang/perusahaan/server yang mencurigakan,
tambahkan ke `SHORTCUT_TOKENS` di NB00 lalu jalankan ulang NB02–NB04.

## Pengaturan eksperimen (di `00_config_and_utils.ipynb`, bagian 3)
`SEEDS`, `LABEL_FRACTIONS`, `POOLS`, `MODEL_NAMES`, `MAX_LENGTH`, `MAX_EPOCHS`, dan dict `TT`
(mode `agreement`/`zhou_li`, `conf_threshold`, `max_iters`, dll.). Default: `SEEDS = [42, 43, 44]`,
`LABEL_FRACTIONS = [0.01, 0.02, 0.05, 0.10]` (53–537 email berlabel), `MAIN_FRACTION = 0.05`.

### Perubahan versi 2026.11.04 (menjawab "hasil 0,99 terlalu mudah")
- **Porsi label lebih kecil** (1–10%), supaya ada ruang bagi Tri-Training. Data latih sangat sedikit → epoch ditambah otomatis (`MIN_TRAIN_STEPS`).
- **Scam 419 dibatasi** (`MAX_NIGERIAN_PER_NAZARIO`) dan **token shortcut Enron** tambahan di `SHORTCUT_TOKENS`.
- **Split per kelompok email hampir-sama** (`NEAR_DUP_THRESHOLD`): template yang sama tidak bisa ada di train dan test.
- **Test eksternal modern** (`EXTERNAL_TEST`): Phishing Pot + ScamWarners + IETF disisihkan dari pool, label berdasarkan sumber.
  Cek manual 100 sampel di `results/04_external_manual_check.csv` (kolom `label_manual`).
- **Pembanding TF-IDF + Logistic Regression** di NB08, dan model deployment dipilih dari skenario label terbatas (`DEPLOY_SEMI_ONLY`).
- Pool kontrol `indomain` hanya di porsi utama (`INDOMAIN_FRACTIONS`) untuk menghemat waktu GPU.

### Perubahan versi 2026.11.05 (Tri-Training asli Zhou & Li)
- `TT["mode"] = "zhou_li"`: pseudo-label dari kesepakatan dua model lain **tanpa threshold**, model hanya diperbarui bila error gabungan
  turun, dan jumlah pseudo-label dibatasi |Lₜ|·eₜ < |Lₜ₋₁|·e'ₜ₋₁ (subsampling) → bertambah bertahap. `max_pseudo` tidak dipakai, `TT_SEARCH` nonaktif.
- `TT["fixed_seed"] = True`: retrain memakai seed yang sama dengan baseline.
- Validation Tri-Training = validation Zenodo + validation modern (`EXTERNAL_VAL_FRACTION` = 30% email eksternal); test eksternal NB08 = 70% sisanya.
- Error gabungan memakai estimasi Laplace (salah + 1) / (sepakat + 2) agar batas Zhou & Li tetap berlaku saat error mendekati 0.
- Cukup jalankan ulang **NB07 dan NB08**; baseline NB05–NB06 tetap dipakai.

**Perkiraan waktu GPU (Colab T4, 3 seed):** NB05 ±15 menit, NB06 ±1 jam, NB07 ±6–8 jam, NB08 ±15 menit. Semua bisa dilanjutkan bila terputus.
Waktu terbatas? Set `SEEDS = [42]` (sekitar sepertiganya, tanpa ± std).

Analisis metodologi (semuanya di dalam NB06–NB08, bisa dimatikan bila waktu GPU terbatas):
- `TT_SEARCH`: hanya untuk mode `agreement` dan **nonaktif** pada run final, karena di mode `zhou_li` jumlah pseudo-label ditentukan aturan Zhou & Li.
  `results/07_tt_search.csv` dan `figures/tri_search_max_pseudo.png` berasal dari percobaan mode lama dan tidak digunakan dalam skripsi.
- `CONVERGENCE`: satu run 8 iterasi tanpa early stopping untuk menunjukkan kapan Val F1 memuncak (NB07 bagian 3).
- `ABLATION`: desain 2×2 class weights × Tri-Training (NB06 bagian 2, NB07 bagian 5, NB08 bagian 6).

Setiap notebook dibuka dengan tabel **Tujuan / Input / Output / Perangkat / Selanjutnya** dan daftar langkah yang sama dengan nomor bagian di dalamnya.
