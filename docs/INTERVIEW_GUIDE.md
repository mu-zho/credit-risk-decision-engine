# Panduan Presentasi Klien & Interview (`credit-risk-decision-engine`)

Cheat-sheet ringkas dalam bahasa Indonesia agar kamu bisa menjelaskan proyek ini dengan percaya diri ke klien freelance (Upwork/Toptal/startup) maupun saat interview teknis.

---

## 1. Pitch 60 Detik ke Klien

> *"Saya membangun sistem Credit Risk Scoring & Decision Engine end-to-end berbasis data transaksi relasional nyata (307.511 pengajuan kredit dan >58 juta baris riwayat cicilan, kartu kredit, serta biro kredit).
>
> Alih-alih sekadar mengejar AUC di notebook dengan batas keputusan 0.50, saya menggunakan **DuckDB + Polars** untuk merangkai 225 fitur bebas leakage, melatih **XGBoost dengan Isotonic Calibration** (ROC-AUC `0.7849`, KS `43.05%`, ECE turun 99.9% ke `0.00033`), lalu mengoptimasi 3 zona keputusan (`AUTO_APPROVE < 9%`, `MANUAL_REVIEW 9–27%`, `AUTO_REJECT >= 27%`) berdasarkan matriks kerugian bisnis nyata.
>
> Hasilnya meningkatkan simulasi profit portofolio sebesar **+\$77.1 juta** dibanding threshold naive `0.50` dan menurunkan gagal bayar pada pinjaman disetujui dari `7.73%` menjadi `3.53%`. Sistem ini sudah dibungkus dalam **FastAPI** (dengan Top-5 **SHAP Reason Codes** untuk audit), **Streamlit Underwriter Simulator**, laporan **Evidently AI Data Drift**, **ECOA 80% Fairness Audit**, **Docker Compose**, dan **GitHub Actions CI**."*

---

## 2. Jawaban Pertanyaan Tersulit Klien / Interviewer

### Q1: Kenapa tidak pakai threshold standar `0.50`?
Karena biaya kesalahan di kredit **tidak simetris**. Dengan asumsi pinjaman `\$10,000`, margin bunga pinjaman lancar adalah `+\$1,500` (15%), sedangkan kerugian gagal bayar (LGD 85%) adalah `-\$8,500` — rasionya **5.67×**. Di data Home Credit yang base default rate-nya `8.07%`, skor PD yang terkalibrasi hampir tidak pernah melewati `0.50`. Threshold `0.50` meloloskan `99.3%` pemohon sehingga bank rugi `\$200.5M` karena default. Optimasi 3 zona kita memangkas kerugian default lebih dari separuh ke `\$94.3M` dan menyaring kasus abu-abu (`9%–27%`) ke analis manusia.

### Q2: Kenapa harus ada *Probability Calibration* (Isotonic)?
Karena saat training data *imbalanced* kita memakai `scale_pos_weight ≈ 11.4`, probabilitas mentah XGBoost terdorong naik jauh di atas kenyataan (`ECE = 0.2827`, `Brier = 0.1668`). Kalau langsung dipakai menghitung `Expected Profit = (1 - PD) * Margin - PD * LGD`, angkanya pasti salah. Setelah kalibrasi **Isotonic** secara *out-of-fold*, `ECE` turun ke `0.00033` dan `Brier` turun ke `0.0660` — artinya prediksi `10%` benar-benar mencerminkan risiko gagal bayar ~10%.

### Q3: Bagaimana memastikan tidak terjadi *Data Leakage* pada 7 tabel relasional?
1. **Entity separation:** Dicek via DuckDB bahwa overlap `SK_ID_CURR` antara `application_train` (`307,511`) dan `application_test` (`48,744`) adalah **0**.
2. **No 1:N:M fan-out:** `bureau_balance` (`27.3M` baris) diagregasi per `SK_ID_BUREAU` dulu baru di-join ke `bureau`, lalu semua tabel histori di-join dengan `validate="1:1"`.
3. **Pure historical & row-level features:** Semua agregasi hanya memakai histori masa lalu (`DAYS_* <= 0`), tanpa target encoding global atau imputasi statistik gabungan.
4. **Automated anti-leakage test (`tests/test_features.py`):** Membalik kolom `TARGET` pada tabel latih dan memverifikasi seluruh 225 fitur tetap identik bit-demi-bit.

### Q4: Apa temuan EDA paling penting dan bagaimana penanganannya?
Pada `application_train`, terdapat **55.374 baris (18.01%)** dengan nilai `DAYS_EMPLOYED = 365243` (sekitar 1.000 tahun) — ternyata itu kode sistem untuk pensiunan/tidak bekerja. Menariknya, kelompok ini justru punya *default rate* **5.40%** vs **8.66%** pada pekerja biasa. Jadi kita tidak menghapus baris tersebut: kita membuat fitur indikator `DAYS_EMPLOYED_ANOM = 1` dan mengubah nilai `365243` menjadi `null` agar rata-rata masa kerja tidak rusak.

### Q5: Kenapa pakai DuckDB + Polars, bukan Pandas biasa?
Tabel `bureau_balance` (27.3 juta baris), `installments_payments` (13.6 juta baris), dan `pos_cash_balance` (10 juta baris) akan memakan RAM belasan GB jika dibaca sekaligus dengan Pandas. DuckDB membaca file Parquet ZSTD secara *out-of-core* (hemat RAM bahkan di laptop 8 GB dan Colab gratis), melakukan agregasi paralel via SQL, lalu hasil ringkas per `SK_ID_CURR` di-join rapi di Polars.

### Q6: Kenapa LightGBM (`0.7427`) kalah jauh dari XGBoost (`0.7849`) di benchmark?
Di run awal Colab, LightGBM berhenti dini di iterasi 10 karena *early stopping* memantau `binary_logloss` yang memburuk akibat `scale_pos_weight = 11.4`. Pemilihan model otomatis memilih champion berdasarkan metrik OOF terbaik (**XGBoost `0.7849`**, `KS 43.05%`), dan kode di `src/models/train.py` sudah diperbaiki (`metric="auc"`, `first_metric_only=True`) untuk pelatihan ulang berikutnya.

### Q7: Bagaimana model ini bisa diaudit regulator dan tim analis kredit?
Setiap panggilan `POST /predict` menggunakan `shap.TreeExplainer` (yang di-cache di memori sehingga latensi turun dari `335ms → 150ms`) untuk mengembalikan **Top-5 Reason Codes** yang diterjemahkan ke istilah bisnis (misalnya `Collateral Goods-to-Credit LTV Proxy`, `Average External Credit Score`, `Installment Late Payment Rate`). Analis tahu persis mengapa aplikasi masuk `MANUAL_REVIEW` atau `AUTO_REJECT`.

### Q8: Bagaimana hasil *Fairness Audit* (ECOA 80% Rule)?
Pada 5.000 sampel terstratifikasi:
- **`CODE_GENDER`:** *Disparate Impact Ratio* **`0.8284`** → **Lolos aturan 80%** (`>= 0.80`), dengan error kalibrasi `< 0.35%` di kedua gender.
- **`AGE_BAND`:** *Disparate Impact Ratio* **`0.6225`** → **Terdeteksi di bawah 0.80** karena kelompok usia `<30` memang memiliki *observed default rate* historis `11.95%` vs `60+` sebesar `4.66%`. Audit ini sengaja ditampilkan secara transparan agar tim kepatuhan bisa memutuskan apakah fitur usia harus dilepas pada kebijakan *age-neutral underwriting*.

### Q9: Apa yang terjadi saat kondisi ekonomi berubah (*Data Drift*)?
Modul `src/monitoring/drift_report.py` membandingkan distribusi produksi terbaru terhadap `reference_sample.parquet` menggunakan **Evidently AI**. Saat diuji dengan simulasi stres ekonomi (`--simulate-stress`), laporan HTML otomatis mendeteksi pergeseran pada `EXT_SOURCE_MEAN`, `inst_late_rate`, dan `calibrated_pd` (`3/21` fitur bergeser), memicu sinyal re-training sebelum kerugian portofolio membengkak.

### Q10: Masalah MLOps nyata apa yang kamu temui saat memindahkan model dari Colab ke Windows?
File `pickle`/`joblib` internal `XGBClassifier` dari Linux Colab gagal di-unpickle di Windows (`XGBoostError: input stream corrupted`). Solusinya, `CreditDecisionEngine.save_portable` / `load_from_dir` memisahkan bobot XGBoost ke format native portabel `xgboost_model.json` + `engine_metadata.joblib`, sehingga model lintas OS berjalan 100% stabil di API, Streamlit, dan container Docker.
