# Panduan Presentasi Klien & Interview (`credit-risk-decision-engine`)

Cheat-sheet ringkas dalam bahasa Indonesia agar kamu bisa menjelaskan proyek ini dengan percaya diri ke klien freelance (Upwork/Toptal/startup) maupun saat interview teknis.

---

## 1. Pitch 60 Detik ke Klien

> *"Saya membangun sistem Credit Risk Scoring & Decision Engine end-to-end berbasis data transaksi relasional nyata (307.511 pengajuan kredit dan >58 juta baris riwayat cicilan, kartu kredit, serta biro kredit).
>
> Alih-alih sekadar mengejar AUC di notebook dengan batas keputusan 0.50, saya menggunakan **DuckDB + Polars** untuk merangkai 225 fitur bebas leakage, melatih dan mengadu **LightGBM (Optuna-tuned) vs XGBoost dengan Isotonic Calibration** (Champion **LightGBM ROC-AUC `0.7868`, KS `43.50%`**, ECE turun 99.9% ke `0.00020`), lalu mengoptimasi 3 zona keputusan (`AUTO_APPROVE < 8%`, `MANUAL_REVIEW 8–22%`, `AUTO_REJECT >= 22%`) berdasarkan matriks kerugian bisnis nyata.
>
> Hasilnya meningkatkan simulasi profit portofolio sebesar **+\$78.17 juta** dibanding threshold naive `0.50` dan menurunkan gagal bayar pada pinjaman disetujui dari `7.78%` menjadi `3.23%`. Sistem ini sudah dibungkus dalam **FastAPI** (dengan Top-5 **SHAP Reason Codes** untuk audit), **Streamlit Underwriter Simulator**, laporan **Evidently AI Data Drift**, **ECOA 80% Fairness Audit**, **Docker Compose**, dan **GitHub Actions CI**."*

---

## 2. Jawaban Pertanyaan Tersulit Klien / Interviewer

### Q1: Kenapa tidak pakai threshold standar `0.50`?
Karena biaya kesalahan di kredit **tidak simetris**. Dengan asumsi pinjaman `\$10,000`, margin bunga pinjaman lancar adalah `+\$1,500` (15%), sedangkan kerugian gagal bayar (LGD 85%) adalah `-\$8,500` — rasionya **5.67×**. Di data Home Credit yang base default rate-nya `8.07%`, skor PD yang terkalibrasi hampir tidak pernah melewati `0.50`. Threshold `0.50` meloloskan `99.4%` pemohon sehingga bank rugi `\$202.3M` karena default. Optimasi 3 zona kita memangkas kerugian default lebih dari separuh ke `\$81.4M` dan menyaring kasus abu-abu (`8%–22%`) ke analis manusia.

### Q2: Kenapa harus ada *Probability Calibration* (Isotonic)?
Karena saat training data *imbalanced* kita memakai `scale_pos_weight ≈ 11.4`, probabilitas mentah LightGBM terdorong naik jauh di atas kenyataan (`ECE = 0.2946`, `Brier = 0.1741`). Kalau langsung dipakai menghitung `Expected Profit = (1 - PD) * Margin - PD * LGD`, angkanya pasti salah. Setelah kalibrasi **Isotonic** secara *out-of-fold*, `ECE` turun ke `0.00020` dan `Brier` turun ke `0.0659` — artinya prediksi `10%` benar-benar mencerminkan risiko gagal bayar ~10%.

### Q3: Bagaimana memastikan tidak terjadi *Data Leakage* pada 7 tabel relasional?
1. **Entity separation:** Dicek via DuckDB bahwa overlap `SK_ID_CURR` antara `application_train` (`307,511`) dan `application_test` (`48,744`) adalah **0**.
2. **No 1:N:M fan-out:** `bureau_balance` (`27.3M` baris) diagregasi per `SK_ID_BUREAU` dulu baru di-join ke `bureau`, lalu semua tabel histori di-join dengan `validate="1:1"`.
3. **Pure historical & row-level features:** Semua agregasi hanya memakai histori masa lalu (`DAYS_* <= 0`), tanpa target encoding global atau imputasi statistik gabungan.
4. **Automated anti-leakage test (`tests/test_features.py`):** Membalik kolom `TARGET` pada tabel latih dan memverifikasi seluruh 225 fitur tetap identik bit-demi-bit.

### Q4: Apa temuan EDA paling penting dan bagaimana penanganannya?
Pada `application_train`, terdapat **55.374 baris (18.01%)** dengan nilai `DAYS_EMPLOYED = 365243` (sekitar 1.000 tahun) — ternyata itu kode sistem untuk pensiunan/tidak bekerja. Menariknya, kelompok ini justru punya *default rate* **5.40%** vs **8.66%** pada pekerja biasa. Jadi kita tidak menghapus baris tersebut: kita membuat fitur indikator `DAYS_EMPLOYED_ANOM = 1` dan mengubah nilai `365243` menjadi `null` agar rata-rata masa kerja tidak rusak.

### Q5: Kenapa pakai DuckDB + Polars, bukan Pandas biasa?
Tabel `bureau_balance` (27.3 juta baris), `installments_payments` (13.6 juta baris), dan `pos_cash_balance` (10 juta baris) akan memakan RAM belasan GB jika dibaca sekaligus dengan Pandas. DuckDB membaca file Parquet ZSTD secara *out-of-core* (hemat RAM bahkan di laptop 8 GB dan Colab gratis), melakukan agregasi paralel via SQL, lalu hasil ringkas per `SK_ID_CURR` di-join rapi di Polars.

### Q6: Bagaimana hasil perbandingan model LightGBM vs XGBoost dan optimasinya?
Kedua keluarga model diadu secara adil pada 5-fold Stratified CV yang sama. Awalnya LightGBM sempat *underfit* (`0.7427`) karena *early stopping* memantau `binary_logloss` yang terdampak `scale_pos_weight = 11.4`. Setelah menambahkan `metric="auc"` + `first_metric_only=True` dan tuning 8 trial Optuna, **LightGBM melesat menjadi Champion (`ROC-AUC 0.7868`, `PR-AUC 0.2778`, `KS 43.50%`, `+$78.17M` profit lift)** mengalahkan **XGBoost (`ROC-AUC 0.7836`, `KS 42.72%`, `+$76.92M` lift)**.

### Q7: Bagaimana model ini bisa diaudit regulator dan tim analis kredit?
Setiap panggilan `POST /predict` menggunakan `shap.TreeExplainer` (yang di-cache di memori sehingga latensi turun dari `768ms → 121ms`) untuk mengembalikan **Top-5 Reason Codes** yang diterjemahkan ke istilah bisnis (misalnya `Average External Credit Score`, `POS Past-Due Months (Last 12M)`, `Installment Late Payment Rate`). Analis tahu persis mengapa aplikasi masuk `MANUAL_REVIEW` atau `AUTO_REJECT`.

### Q8: Bagaimana hasil *Fairness Audit* (ECOA 80% Rule)?
Pada 5.000 sampel terstratifikasi dengan batas `[8%, 22%]`:
- **`CODE_GENDER`:** *Disparate Impact Ratio* **`0.8039`** → **Lolos aturan 80%** (`>= 0.80`), dengan error kalibrasi `< 0.37%` di kedua gender.
- **`AGE_BAND`:** *Disparate Impact Ratio* **`0.5831`** → **Terdeteksi di bawah 0.80** karena kelompok usia `<30` memang memiliki *observed default rate* historis `11.95%` vs `60+` sebesar `4.66%`. Audit ini sengaja ditampilkan secara transparan agar tim kepatuhan bisa memutuskan apakah fitur usia harus dilepas pada kebijakan *age-neutral underwriting*.

### Q9: Apa yang terjadi saat kondisi ekonomi berubah (*Data Drift*)?
Modul `src/monitoring/drift_report.py` membandingkan distribusi produksi terbaru terhadap `reference_sample.parquet` menggunakan **Evidently AI**. Saat diuji dengan simulasi stres ekonomi (`--simulate-stress`), laporan HTML otomatis mendeteksi pergeseran pada `EXT_SOURCE_MEAN`, `inst_late_rate`, `EXT_SOURCE_3`, dan `calibrated_pd` (`4/21` fitur bergeser), memicu sinyal re-training sebelum kerugian portofolio membengkak.

### Q10: Masalah MLOps nyata apa yang kamu temui saat memindahkan model antar-OS?
File `pickle`/`joblib` internal `XGBClassifier` dari Linux Colab gagal di-unpickle di Windows (`XGBoostError: input stream corrupted`). Solusinya, `CreditDecisionEngine.save_portable` / `load_from_dir` memisahkan bobot XGBoost ke format native portabel `xgboost_model.json` + `engine_metadata.joblib`, sekaligus membersihkan file model lama jika champion berganti ke LightGBM (`decision_engine.joblib`), sehingga API, Streamlit, dan container Docker selalu memuat champion yang benar.
