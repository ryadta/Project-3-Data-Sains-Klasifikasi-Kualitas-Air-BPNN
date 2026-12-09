# LAPORAN TUGAS PROJECT 3
## MATA KULIAH DATA SAINS
### Pengembangan Aplikasi Klasifikasi Kelayakan Kualitas Air Menggunakan Backpropagation Neural Network (BPNN)

---

## BAB I – PENDAHULUAN

### 1.1 Latar Belakang
Air bersih yang layak konsumsi merupakan kebutuhan dasar manusia yang sangat krusial bagi kesehatan masyarakat. Pencemaran sumber air oleh logam berat (seperti arsenik, timbal, merkuri, kadmium, kromium), senyawa nitrogen (amonia, nitrat, nitrit), radionuklida (radium, uranium), serta mikroorganisme patogen (bakteri dan virus) dapat menimbulkan dampak kesehatan serius, mulai dari gangguan pencernaan akut hingga kerusakan ginjal, gangguan sistem saraf, gangguan tiroid, dan risiko kanker.

Pengujian laboratorium menghasilkan berbagai parameter konsentrasi kimia dan biologis secara bersamaan yang memiliki hubungan non-linear terhadap status kelayakan air. Oleh karena itu, diperlukan pendekatan Data Science berbasis **Backpropagation Neural Network (BPNN)** yang mampu mempelajari pola non-linear antar 20 parameter kualitas air untuk mengklasifikasikan apakah suatu sampel air aman atau tidak aman dikonsumsi.

### 1.2 Rumusan Masalah
1. Bagaimana melakukan *preprocessing* yang tepat pada dataset kualitas air `mssmartypants/water-quality` yang memiliki anomali data (`#NUM!`, nilai konsentrasi negatif, dan ketidakseimbangan kelas)?
2. Bagaimana merancang arsitektur dan konfigurasi hyperparameter Backpropagation Neural Network (BPNN) yang optimal untuk klasifikasi kelayakan air?
3. Bagaimana perbandingan kinerja antar beberapa skenario konfigurasi model BPNN berdasarkan metrik Accuracy, Precision, Recall, F1-Score, ROC-AUC, dan Confusion Matrix?
4. Bagaimana mengimplementasikan model BPNN terbaik ke dalam aplikasi sederhana yang interaktif dan mudah digunakan?

### 1.3 Tujuan
1. Mengidentifikasi permasalahan Data Science dalam klasifikasi kelayakan kualitas air minum.
2. Melakukan eksplorasi data serta mendokumentasikan alasan dan referensi ilmiah/standar resmi dari ke-20 fitur input.
3. Menerapkan tahapan *preprocessing* data secara sistematis.
4. Membangun, melatih, dan membandingkan minimal 3 (dalam proyek ini dilakukan 4) skenario eksperimen model BPNN.
5. Mengembangkan aplikasi berbasis web menggunakan Streamlit untuk melakukan klasifikasi kualitas air secara *real-time* maupun *batch*.

### 1.4 Manfaat
- **Bagi Pengelola Air Minum (PDAM/Laboratorium):** Membantu skrining cepat kelayakan air berdasarkan hasil uji multi-parameter.
- **Bagi Masyarakat:** Memberikan sarana edukasi dan simulasi untuk memahami parameter kimia dan mikrobiologi yang memengaruhi keamanan air minum.
- **Bagi Akademisi/Mahasiswa:** Menjadi referensi penerapan lengkap alur kerja Data Science menggunakan BPNN pada data tabular yang tidak seimbang (*imbalanced*).

---

## BAB II – TINJAUAN PUSTAKA

### 2.1 Data Science
Data Science adalah disiplin ilmu interdisipliner yang menggabungkan statistika, ilmu komputer, dan pengetahuan domain untuk mengekstrak wawasan serta membangun sistem prediktif dari data melalui alur terstruktur: perumusan masalah, pengumpulan data, *preprocessing*, pemodelan, evaluasi, hingga implementasi aplikasi.

### 2.2 Machine Learning
Machine Learning merupakan cabang kecerdasan buatan yang memungkinkan sistem belajar dari data historis tanpa diprogram secara eksplisit. Pada kasus klasifikasi biner (`is_safe`: `0` atau `1`), algoritma *supervised learning* mempelajari pemetaan dari vektor fitur $X \in \mathbb{R}^{20}$ menuju label target $y \in \{0, 1\}$.

### 2.3 Backpropagation Neural Network (BPNN)
Backpropagation Neural Network (BPNN) atau Multilayer Perceptron (MLP) yang dilatih dengan algoritma propagasi balik terdiri atas *Input Layer*, satu atau lebih *Hidden Layer*, dan *Output Layer*. Proses pelatihan berlangsung dalam dua fase:
1. **Forward Propagation:** Data input diteruskan melalui bobot dan bias setiap lapisan menggunakan fungsi aktivasi non-linear (misalnya ReLU pada *hidden layer* dan Sigmoid pada *output layer*) untuk menghasilkan prediksi $\hat{y}$.
2. **Backward Propagation:** Kesalahan antara prediksi $\hat{y}$ dan label aktual $y$ dihitung menggunakan fungsi *loss* (*Binary Crossentropy*), kemudian gradien kesalahan dipropagasikan mundur dari *output layer* ke lapisan sebelumnya untuk memperbarui bobot menggunakan optimizer (seperti Adam).

### 2.4 Permasalahan/Domain yang Diteliti
Klasifikasi potabilitas/keamanan air minum merupakan domain kesehatan lingkungan yang menuntut tingkat kehati-hatian tinggi terhadap *False Positive* (kesalahan memprediksi air tercemar sebagai air aman). Oleh sebab itu, selain Accuracy, metrik Precision kelas aman (`1`), F1-Score, Recall, Confusion Matrix, dan ROC-AUC sangat penting untuk dianalisis.

### 2.5 Dataset
Dataset yang digunakan adalah **"Water Quality"** (`mssmartypants/water-quality`) yang diperoleh melalui platform Kaggle menggunakan `kagglehub`. Dataset ini berisi **7.999 baris** data hasil simulasi kualitas air perkotaan dengan **20 fitur numerik** dan **1 target biner** (`is_safe`).

### 2.6 Fitur yang Digunakan dan Referensi Pendukung
Setiap fitur input pada dataset digunakan karena merepresentasikan kontaminan kimia, disinfektan, radionuklida, atau indikator mikrobiologi yang diatur dalam standar baku mutu air minum oleh **World Health Organization (WHO)** dan **U.S. Environmental Protection Agency (US EPA)**:

| No | Fitur | Satuan | Ambang Dataset | Referensi Resmi / Ilmiah |
|---:|---|---|---:|---|
| 1 | `aluminium` | mg/L | ≤ 2.8 | WHO *Guidelines for Drinking-water Quality (GDWQ)* menetapkan tujuan operasional koagulasi ≤ 0.2 mg/L; ambang bahaya dataset > 2.8 mg/L. |
| 2 | `ammonia` | mg/L | ≤ 32.5 | US EPA menjelaskan amonia merupakan prekursor pembentukan kloramin dalam sistem distribusi air; ambang dataset > 32.5 mg/L. |
| 3 | `arsenic` | mg/L | ≤ 0.01 | WHO GDWQ dan US EPA *Maximum Contaminant Level (MCL)* menetapkan batas 0.01 mg/L karena sifat karsinogenik dan risiko lesi kulit. |
| 4 | `barium` | mg/L | ≤ 2.0 | US EPA MCL menetapkan batas 2.0 mg/L untuk mencegah risiko peningkatan tekanan darah. |
| 5 | `cadmium` | mg/L | ≤ 0.005 | US EPA MCL (0.005 mg/L) dan WHO GDWQ (0.003 mg/L) karena akumulasi toksik pada korteks ginjal. |
| 6 | `chloramine` | mg/L | ≤ 4.0 | US EPA *Maximum Residual Disinfectant Level (MRDL)* sebesar 4.0 mg/L sebagai batas aman disinfektan sekunder. |
| 7 | `chromium` | mg/L | ≤ 0.1 | US EPA MCL (0.1 mg/L) dan WHO GDWQ (0.05 mg/L untuk total kromium). |
| 8 | `copper` | mg/L | ≤ 1.3 | US EPA *Action Level* (1.3 mg/L) dan WHO GDWQ (2.0 mg/L) untuk mencegah gangguan gastrointestinal akut. |
| 9 | `flouride` | mg/L | ≤ 1.5 | WHO GDWQ (1.5 mg/L) untuk mencegah risiko fluorosis gigi dan tulang. |
| 10 | `bacteria` | norm. | 0 | US EPA *Revised Total Coliform Rule* mengatur pengendalian bakteri patogen/koliform dengan target nol patogen. |
| 11 | `viruses` | norm. | 0 | US EPA *Surface Water Treatment Rule* menetapkan *MCLG = 0* serta inaktivasi minimal 99.99% (4-log) untuk virus enterik. |
| 12 | `lead` | mg/L | ≤ 0.015 | US EPA *Action Level* (0.015 mg/L) dan WHO GDWQ (0.01 mg/L) karena timbal merupakan neurotoksin kumulatif. |
| 13 | `nitrates` | mg/L | ≤ 10.0 | US EPA MCL (10 mg/L sebagai N) dan WHO GDWQ (50 mg/L sebagai ion $NO_3^-$) untuk mencegah *methaemoglobinaemia* pada bayi. |
| 14 | `nitrites` | mg/L | ≤ 1.0 | US EPA MCL (1.0 mg/L sebagai N) dan WHO GDWQ (3.0 mg/L sebagai ion $NO_2^-$). |
| 15 | `mercury` | mg/L | ≤ 0.002 | US EPA MCL (0.002 mg/L) dan WHO GDWQ (0.006 mg/L merkuri anorganik) karena toksisitas terhadap ginjal. |
| 16 | `perchlorate` | µg/L | ≤ 56.0 | US EPA mengkaji regulasi perchlorate karena mengganggu penyerapan iodida pada kelenjar tiroid; ambang dataset > 56. |
| 17 | `radium` | pCi/L | ≤ 5.0 | US EPA MCL untuk gabungan Radium-226 dan Radium-228 sebesar 5 pCi/L karena meningkatkan risiko kanker. |
| 18 | `selenium` | mg/L | ≤ 0.5 | US EPA MCL (0.05 mg/L) dan WHO GDWQ (0.04 mg/L) terkait risiko selenosis; ambang dataset > 0.5. |
| 19 | `silver` | mg/L | ≤ 0.1 | US EPA *National Secondary Drinking Water Regulations (NSDWR)* menetapkan 0.10 mg/L untuk mencegah argyria. |
| 20 | `uranium` | mg/L | ≤ 0.3 | WHO GDWQ dan US EPA MCL (0.03 mg/L) berdasarkan nefrotoksisitas kimia; ambang dataset > 0.3. |

### 2.7 Penelitian Terdahulu
Berbagai penelitian terdahulu menunjukkan efektivitas BPNN/MLP dalam klasifikasi kualitas air:
- Penelitian pada *Journal of Information System Research (JOSH)* menunjukkan arsitektur *multi-layer backpropagation* mampu mengklasifikasikan kelayakan air minum setelah dilakukan normalisasi data.
- Studi evaluasi kualitas air permukaan/akuakultur (2026) menunjukkan bahwa MLP/BPNN terstruktur dengan *hidden layer* yang teroptimasi mampu mencapai akurasi tinggi dengan beban komputasi yang lebih efisien dibandingkan arsitektur yang terlalu dalam.
- Literatur *AIMS Environmental Science* mengonfirmasi bahwa normalisasi fitur (*StandardScaler*/*MinMaxScaler*) serta evaluasi dengan Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix merupakan praktik standar dalam pemodelan kualitas air berbasis BPNN.

---

## BAB III – METODOLOGI

### 3.1 Tahapan Penelitian
Alur penelitian mengikuti tahapan Data Science:
`Identifikasi Masalah` → `Pengumpulan Data` → `Pemilihan & Referensi Fitur` → `Preprocessing` → `Perancangan Arsitektur BPNN` → `Eksperimen Model` → `Evaluasi & Perbandingan` → `Implementasi Aplikasi` → `Analisis Hasil`.

### 3.2 Sumber Data
- **Sumber:** Kaggle (`mssmartypants/water-quality`, file `waterQuality1.csv`).
- **Jumlah Data Awal:** 7.999 baris dan 21 kolom.
- **Periode/Karakteristik Data:** Data simulasi kualitas air perkotaan berbasis ambang batas standar keamanan air minum (non-deret waktu / *cross-sectional*).

### 3.3 Deskripsi Dataset
Dataset terdiri atas 20 variabel prediktor kontinu (kadar aluminium, amonia, arsenik, barium, kadmium, kloramin, kromium, tembaga, fluorida, bakteri, virus, timbal, nitrat, nitrit, merkuri, perklorat, radium, selenium, perak, uranium) serta 1 variabel target biner `is_safe` (`1` = Aman, `0` = Tidak Aman).

### 3.4 Pemilihan Fitur
Seluruh 20 fitur pada dataset dipertahankan karena masing-masing merepresentasikan parameter kontaminan berbeda yang berdiri sendiri dalam menentukan kelayakan air sesuai standar WHO dan US EPA sebagaimana dijabarkan pada Subbab 2.6.

### 3.5 Preprocessing
Tahapan *preprocessing* yang diterapkan pada data numerik:
1. **Data Cleaning:** Mengonversi tipe data seluruh fitur menjadi `float64` dan `is_safe` menjadi `int`, serta melakukan *clipping* pada **10 nilai negatif** kolom `ammonia` (`-0,01` hingga `-0,08`) ke batas minimum `0,0` karena konsentrasi senyawa kimia tidak mungkin bernilai negatif.
2. **Penanganan Missing Value:** Ditemukan 3 baris bernilai string invalid `#NUM!` pada kolom `ammonia` dan `is_safe` (indeks 7551, 7568, 7890). Nilai tersebut diubah menjadi `NaN` lalu dihapus (`dropna()`), menyisakan **7.996 baris bersih** dengan 0 *missing value*.
3. **Penanganan Data Duplikat:** Pemeriksaan dengan `duplicated()` menunjukkan **0 data duplikat**.
4. **Encoding Data Kategorikal:** Setelah konversi numerik, seluruh 20 variabel prediktor sudah berbentuk angka kontinu (`float64`) dan target `is_safe` sudah biner (`0`/`1`), sehingga *encoding* data kategorikal **tidak diperlukan**.
5. **Penanganan Outlier:** Pemeriksaan metode `1,5 × IQR` mendeteksi outlier statistik pada `aluminium` (1.731 baris), `arsenic` (1.634 baris), dan `nitrites` (2 baris), dengan total 2.640 baris memiliki minimal satu outlier. Outlier tersebut **tidak dihapus** karena merupakan variasi kadar pencemaran nyata yang menentukan status `is_safe = 0`, dan skalanya sudah dinormalkan oleh standardisasi.
6. **Normalisasi / Standardisasi:** Menggunakan `StandardScaler` ($z = (x - \mu)/\sigma$) yang di-*fit* hanya pada data *training* lalu diterapkan ke data *validation* dan *testing* untuk mencegah *data leakage*.

### 3.6 Pembagian Data
Dataset bersih (7.996 baris) dibagi dengan metode **Stratified Split** untuk menjaga proporsi kelas tetap konsisten:
- **Training Set (70%):** 5.597 sampel
- **Validation Set (15%):** 1.199 sampel
- **Testing Set (15%):** 1.200 sampel

### 3.7 Perancangan Arsitektur BPNN
Arsitektur jaringan pada model terbaik (Model 3) adalah:
`Input Layer (20 neuron) → Hidden Layer 1 (64 neuron, ReLU) → Hidden Layer 2 (32 neuron, ReLU) → Hidden Layer 3 (16 neuron, ReLU) → Output Layer (1 neuron, Sigmoid)`

### 3.8 Parameter Model
- **Jumlah Input Neuron:** 20 (sesuai jumlah fitur)
- **Fungsi Aktivasi Hidden Layer:** ReLU (*Rectified Linear Unit*)
- **Jumlah Output Neuron:** 1 (klasifikasi biner)
- **Fungsi Aktivasi Output:** Sigmoid (menghasilkan probabilitas $0 \le \hat{y} \le 1$)
- **Loss Function:** Binary Crossentropy
- **Optimizer:** Adam
- **Epoch:** 100 (seluruh skenario dilatih penuh selama 100 epoch tanpa *Early Stopping*)
- **Batch Size:** 32

### 3.9 Skenario Eksperimen
Dilakukan 4 skenario eksperimen konfigurasi BPNN:
1. **Model 1:** 1 Hidden Layer (`16`), Learning Rate `0.01`, Epoch `100`, Batch Size `32`, tanpa *Class Weight*.
2. **Model 2:** 2 Hidden Layer (`32–16`), Learning Rate `0.01`, Epoch `100`, Batch Size `32`, tanpa *Class Weight*.
3. **Model 3:** 3 Hidden Layer (`64–32–16`), Learning Rate `0.001`, Epoch `100`, Batch Size `32`, tanpa *Class Weight*.
4. **Model 4:** 3 Hidden Layer (`64–32–16`), Learning Rate `0.001`, Epoch `100`, Batch Size `32`, dengan *Balanced Class Weight*.

### 3.10 Metode Evaluasi
Evaluasi kinerja pada 1.200 data *testing* menggunakan metrik:
- **Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, dan **Confusion Matrix**.

### 3.11 Perancangan Aplikasi
Aplikasi dibangun menggunakan **Streamlit** (`app.py`) dengan 4 tab utama:
1. **Klasifikasi Tunggal:** Form input 20 parameter dengan batas ambang referensi, tombol preset sampel aman/tidak aman, hasil klasifikasi beserta probabilitas, dan daftar parameter yang melewati ambang batas.
2. **Klasifikasi Batch (CSV):** Unggah file CSV berisi banyak sampel dan unduh hasil klasifikasi.
3. **Evaluasi & Eksperimen Model:** Tabel perbandingan eksperimen dan visualisasi grafik evaluasi.
4. **Referensi Fitur:** Tabel dokumentasi 20 fitur beserta sumber referensinya.

---

## BAB IV – HASIL DAN PEMBAHASAN

### 4.1 Hasil Data Understanding
Dari 7.996 sampel bersih:
- Kelas `0` (Tidak Aman): **7.084 sampel (88,59%)**
- Kelas `1` (Aman): **912 sampel (11,41%)**

Hal ini menunjukkan dataset mengalami ketidakseimbangan kelas (*class imbalance*) sekitar 8:1. Korelasi linear terkuat terhadap `is_safe` terdapat pada `aluminium` (+0,334), `cadmium` (-0,256), `chloramine` (+0,187), `chromium` (+0,182), dan `arsenic` (-0,123).

![Distribusi Kelas](outputs/class_distribution.png)
![Heatmap Korelasi](outputs/correlation_heatmap.png)

### 4.2 Hasil Preprocessing
- **Data Cleaning & Missing Value:** Penghapusan 3 baris `#NUM!` serta *clipping* 10 nilai negatif pada `ammonia` menghasilkan **7.996 baris bersih** tanpa *missing value*.
- **Data Duplikat & Encoding Kategorikal:** Tidak ditemukan data duplikat (`0` baris), dan seluruh 20 fitur sudah bertipe numerik sehingga *encoding* kategorikal tidak diperlukan.
- **Evaluasi Outlier:** Sebanyak 2.640 baris mengandung outlier statistik (`aluminium` 1.731, `arsenic` 1.634, `nitrites` 2) namun dipertahankan karena merepresentasikan kondisi air tercemar yang valid.
- **Pembagian & Standardisasi:** Data terbagi secara stratifikasi menjadi 5.597 *training*, 1.199 *validation*, dan 1.200 *testing*, serta distandardisasi menggunakan `StandardScaler`.

### 4.3 Hasil Training
Seluruh 4 konfigurasi model dilatih penuh selama **100 epoch** tanpa *Early Stopping* dengan `batch_size = 32` untuk mengamati dinamika kurva konvergensi *training* dan *validation* secara menyeluruh hingga epoch ke-100.

![Kurva Training Model Terbaik](outputs/training_history.png)

### 4.4 Hasil Eksperimen Model
Berikut hasil pengujian pada **1.200 data testing** (1.063 Tidak Aman, 137 Aman):

| Eksperimen | Hidden Layer | Hidden Node | Learning Rate | Epoch | Batch Size | Class Weight | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **Model 1** | 16 | 16 | 0,01 | 100 | 32 | None | 0,9458 | 0,7571 | 0,7737 | 0,7653 | 0,9729 |
| **Model 2** | 32–16 | 48 | 0,01 | 100 | 32 | None | 0,9483 | 0,7483 | **0,8248** | 0,7847 | **0,9769** |
| **Model 3** | 64–32–16 | 112 | 0,001 | 100 | 32 | None | **0,9517** | **0,7842** | 0,7956 | **0,7899** | 0,9702 |
| **Model 4** | 64–32–16 | 112 | 0,001 | 100 | 32 | Balanced | 0,9458 | 0,7535 | 0,7810 | 0,7670 | 0,9743 |

### 4.5 Evaluasi Model & 4.6 Perbandingan Model
Confusion Matrix masing-masing model pada data testing:
- **Model 1:** `TN=1029, FP=34, FN=31, TP=106`
- **Model 2:** `TN=1025, FP=38, FN=24, TP=113`
- **Model 3:** `TN=1033, FP=30, FN=28, TP=109`
- **Model 4:** `TN=1028, FP=35, FN=30, TP=107`

![Confusion Matrices](outputs/confusion_matrices.png)
![ROC Curves](outputs/roc_curves.png)
![Perbandingan Model](outputs/model_comparison.png)

### 4.7 Analisis Hasil
1. **Model 3 (`20–64–32–16–1`, LR `0,001`, tanpa Class Weight, 100 Epoch)** memperoleh kinerja terbaik secara keseluruhan dengan **Accuracy 95,17%**, **Precision 78,42%**, **Recall 79,56%**, **F1-Score 78,99%**, dan **ROC-AUC 0,9702**.
2. Pada pelatihan penuh 100 epoch dengan *learning rate* kecil (`0,001`), arsitektur 3 *hidden layer* (`64–32–16`) pada **Model 3** mampu belajar stabil tanpa membutuhkan penalti *class weight*, menghasilkan keseimbangan Precision dan Recall terbaik (`FP = 30`, `FN = 28`) dibandingkan **Model 4** yang memakai *Balanced Class Weight* (`FP = 35`, `FN = 30`).
3. **Model 2 (`20–32–16–1`, LR `0,01`)** menempati posisi kedua dengan **Accuracy 94,83%**, **F1-Score 78,47%**, **Recall tertinggi 82,48%**, serta **ROC-AUC tertinggi 0,9769**, namun menghasilkan lebih banyak False Positive (`FP = 38`).
4. Dibandingkan Model 1 (1 *hidden layer*, Accuracy `94,58%`, F1-Score `76,53%`), penambahan *hidden layer* pada Model 2 dan Model 3 meningkatkan kemampuan jaringan menangkap hubungan non-linear antar 20 parameter kualitas air.

### 4.8 Implementasi Aplikasi
Model terbaik (`models/best_bpnn_model.keras`) dan `StandardScaler` (`models/scaler.pkl`) diintegrasikan ke dalam aplikasi Streamlit (`app.py`). Aplikasi dijalankan melalui perintah:
```bash
streamlit run app.py
```

### 4.9 Screenshot Aplikasi
*(Lampirkan tangkapan layar tampilan aplikasi Streamlit `app.py` untuk Tab Klasifikasi Tunggal, Klasifikasi Batch CSV, dan Evaluasi Model setelah menjalankan aplikasi di browser lokal).*

### 4.10 Pembahasan
Seluruh tahapan mulai dari pembersihan anomali `#NUM!`, *clipping* nilai negatif, standardisasi tanpa *data leakage*, hingga pemilihan model berbasis *trade-off* Precision-Recall membuktikan bahwa **Model 3** (3 *hidden layer* `64–32–16`, *learning rate* `0,001`, tanpa *Class Weight*, 100 epoch) paling layak diterapkan untuk sistem pendukung keputusan klasifikasi kelayakan air minum.

---

## BAB V – KESIMPULAN

### 5.1 Kesimpulan
1. Proses *preprocessing* pada dataset `mssmartypants/water-quality` berhasil membersihkan 3 baris `#NUM!` dan 10 nilai negatif pada `ammonia`, menghasilkan 7.996 data siap latih dengan pembagian 70% training, 15% validation, dan 15% testing.
2. Dari 4 skenario eksperimen BPNN yang masing-masing dilatih penuh selama 100 epoch, **Model 3** dengan arsitektur `20 → 64 → 32 → 16 → 1` (aktivasi ReLU & Sigmoid, optimizer Adam dengan *learning rate* `0,001`, *batch size* `32`) merupakan model terbaik dengan **Accuracy 95,17%**, **Precision 78,42%**, **Recall 79,56%**, **F1-Score 78,99%**, dan **ROC-AUC 0,9702**.
3. Model terbaik berhasil diimplementasikan ke dalam aplikasi web interaktif berbasis Streamlit (`app.py`) yang mendukung prediksi tunggal, prediksi *batch* CSV, serta peninjauan ambang batas referensi parameter.

### 5.2 Saran / Pengembangan
1. Menambahkan kalibrasi *decision threshold* (misalnya meningkatkan ambang probabilitas dari `0,50` menjadi `0,60` atau `0,65`) apabila sistem menginginkan tingkat keamanan (Precision) yang lebih ketat lagi.
2. Mengombinasikan model BPNN dengan teknik *oversampling* seperti SMOTE atau metode *ensemble* (Random Forest / XGBoost) sebagai pembanding lintas algoritma.
3. Mengintegrasikan aplikasi dengan data sensor kualitas air *real-time* (IoT) dan standar baku mutu nasional (Permenkes RI No. 2 Tahun 2023).

---

## DAFTAR PUSTAKA
1. Kaggle Dataset: *Water Quality* (`mssmartypants/water-quality`). Tersedia pada: https://www.kaggle.com/datasets/mssmartypants/water-quality
2. World Health Organization (WHO). *Guidelines for Drinking-water Quality (GDWQ)*. Geneva: WHO Press.
3. U.S. Environmental Protection Agency (US EPA). *National Primary Drinking Water Regulations (NPDWR)* & *National Secondary Drinking Water Regulations (NSDWR)*.
4. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
5. Haykin, S. (2009). *Neural Networks and Learning Machines* (3rd ed.). Pearson.
6. Penelitian Terkait Aplikasi BPNN/MLP pada Klasifikasi Kualitas Air:
   - *Journal of Information System Research (JOSH)* — Penerapan Algoritma Multilayer Perceptron dalam Klasifikasi Kelayakan Air Minum.
   - *AIMS Environmental Science* — River Water Quality Monitoring and Prediction Using Backpropagation Artificial Neural Network.
