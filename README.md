# Pertemuan 11 — Pengolahan dan Visualisasi Data (NumPy, Pandas, Matplotlib/Seaborn)
**Nama:** Muhammad Fauzi Akbar Rafsanjani

**NPM:** 20241320022

**Program Studi:** Sistem Informasi

**Mata Kuliah:** Pemrograman Modern (Python)

**Materi:** Jawaban Latihan Soal Teori (Modul Bahan Ajar: Pengolahan dan Visualisasi Data Menggunakan NumPy, Pandas, Matplotlib/Seaborn)

---

## A. Soal Teori

### 1. Perbedaan list Python dan NumPy array — dan mengapa operasi vektor NumPy lebih cepat

| Aspek | List Python | NumPy array (ndarray) |
|-------|-------------|----------------------|
| **Tipe data** | **Heterogen**: satu list dapat berisi int, float, string, bahkan objek lain sekaligus (menyimpan *referensi* ke objek Python) | **Homogen**: semua elemen wajib bertipe sama (satu `dtype`, misalnya `int64` atau `float64`) |
| **Performa** | Lambat untuk komputasi numerik berskala besar | Cepat: operasi vektor dapat **10–100x lebih cepat** daripada loop Python eksplisit |
| **Ukuran/memori** | Dinamis, ukuran dapat berubah kapan saja; overhead pointer per elemen | Berukuran tetap (*fixed size*) saat dibuat; data disimpan **kontigu** (berurutan) dalam memori |
| **Operasi aritmatika** | Tidak didukung langsung: `[1,2,3] * 2` menduplikasi list, bukan mengalikan elemen; operasi elemen perlu loop manual atau list comprehension | Didukung penuh secara *element-wise*: `arr * 2` mengalikan setiap elemen; plus fungsi agregasi (`sum`, `mean`, `std`), `ufunc`, boolean indexing, fancy indexing, dan **broadcasting** |

```python
import numpy as np

py_list = [1, 2, 3, 4, 5]
np_arr  = np.array([1, 2, 3, 4, 5])

print(py_list * 2)   # [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]  <- penggandaan list!
print(np_arr * 2)    # [ 2  4  6  8 10]               <- element-wise

print(py_list + 10)  # TypeError: can only concatenate list
print(np_arr + 10)   # [11 12 13 14 15]               <- broadcasting
```

**Mengapa operasi vektor NumPy lebih cepat daripada loop Python:**

1. **Implementasi dalam C**: operasi vektor NumPy dijalankan sebagai loop C terkompilasi di *bawah the hood* — bukan loop Python yang diinterpretasikan baris demi baris. Interpreter Python memanggil satu fungsi C untuk seluruh array.
2. **Tidak ada pemeriksaan tipe per elemen**: list Python menyimpan *referensi* ke objek, sehingga loop Python harus memeriksa tipe dan me-*unwrap* setiap elemen (pointer dereference) satu per satu pada setiap iterasi. NumPy array homogen dengan `dtype` tetap — pemeriksaan tipe cukup sekali, lalu komputasi berjalan pada blok memori mentah.
3. **Lokalitas memori (memory locality)**: data NumPy disimpan kontigu dalam buffer memori berukuran tetap, sehingga aksesnya ramah CPU cache; list Python tersebar sebagai pointer ke objek di lokasi memori acak.
4. **SIMD / vectorized CPU instructions**: fungsi universal NumPy (ufunc) dapat memanfaatkan instruksi SIMD untuk mengolah beberapa elemen dalam satu siklus CPU.

Karena itu, prinsip penting NumPy: **jika Anda menulis `for` loop di atas NumPy array, kemungkinan besar ada cara yang lebih efisien** — gunakan operasi vektor atau ufunc.

---

### 2. Broadcasting dalam NumPy: definisi, contoh, dan aturannya

**Definisi:** *Broadcasting* adalah mekanisme NumPy untuk melakukan operasi antara array **berukuran berbeda**. NumPy secara otomatis *mereplikasi/meregangkan (stretch)* array yang lebih kecil secara **virtual** agar sesuai bentuk array yang lebih besar — **tanpa benar-benar menyalin data di memori**, sehingga operasi tetap hemat memori dan cepat.

**Contoh:**

```python
import numpy as np

# 1) Array + skalar: skalar di-broadcast ke seluruh elemen
arr = np.array([[1, 2, 3],
                [4, 5, 6]])
print(arr + 10)
# [[11 12 13]
#  [14 15 16]]

# 2) Array 2D + array 1D: array 1D di-broadcast ke setiap baris
row = np.array([100, 200, 300])     # shape (3,)
print(arr + row)                    # arr shape (2,3)
# [[101 202 303]
#  [104 205 306]]

# 3) Kasus nyata SI: diskon 11% seluruh harga (array harga + skalar)
harga = np.array([8500000, 2500000, 3200000, 1500000])
pajak = harga * 0.11                # skalar 0.11 di-broadcast
```

**Aturan broadcasting** (diterapkan dari dimensi **paling kanan** ke kiri):

1. Bandingkan *shape* kedua array pada setiap dimensi, dimulai dari **trailing dimension** (paling kanan). Dimensi yang hilang pada salah satu array dianggap berukuran 1.
2. Dua dimensi **kompatibel** jika: (a) **sama persis**, atau (b) **salah satunya berukuran 1**.
3. Jika kompatibel, dimensi berukuran 1 di-*stretch* sebesar dimensi array lainnya (virtual).
4. Jika ada dimensi yang tidak sama **dan** tidak ada yang berukuran 1 → error `ValueError: operands could not be broadcast together`.

Contoh pemeriksaan:

```
arr (2, 3)  +  row (3,)   →  row dianggap (1, 3) → 3 == 3 ✓ → hasil (2, 3)
arr (2, 3)  +  kolom (2, 1) → dim 0: 2==2 ✓, dim 1: 3 vs 1 ✓ → hasil (2, 3)
arr (2, 3)  +  beda (4,)  →  (1, 4): dim 1 → 3 vs 4, keduanya ≠ 1 ✗ → ValueError
```

```python
kolom = np.array([[100], [200]])    # shape (2, 1)
print(arr + kolom)                  # di-broadcast per kolom
# [[101 102 103]
#  [204 205 206]]
```

---

### 3. Perbedaan `.loc[]` dan `.iloc[]` pada Pandas DataFrame

| Aspek | `.loc[]` | `.iloc[]` |
|-------|----------|-----------|
| Basis seleksi | **Label** (nama indeks baris dan nama kolom) | **Posisi integer** (0, 1, 2, ... seperti list Python) |
| Slicing | **Inclusive** di kedua ujung: `df.loc[0:2]` menghasilkan baris label 0, 1, **dan 2** | Eksklusif ujung atas, seperti Python: `df.iloc[0:2]` hanya baris posisi 0 dan 1 |
| Seleksi kolom | Dengan **nama kolom**: `df.loc[:, ["NIM", "IPK"]]` | Dengan **nomor posisi kolom**: `df.iloc[:, 0:2]` |
| Kondisi logika | Bisa langsung: `df.loc[df["IPK"] >= 3.5]` | Perlu mask sebagai array boolean |

```python
import pandas as pd

df = pd.DataFrame({
    "NIM":  ["22001", "22002", "22003", "22004"],
    "Nama": ["Andi", "Budi", "Citra", "Dedi"],
    "IPK":  [3.75, 3.42, 3.88, 3.10],
})

df.loc[0:2, "Nama"]          # baris LABEL 0-2 (3 baris), kolom 'Nama'
df.iloc[0:2, 1:3]            # baris POSISI 0-1, kolom POSISI 1-2
df.loc[df["IPK"] >= 3.5]     # boolean indexing berbasis label
```

**Kapan menggunakan masing-masing:**

- Gunakan **`.loc[]`** ketika data memiliki indeks yang bermakna dan stabil: indeks berbasis NIM/NIP/ID (misalnya `df = df.set_index("NIM")` lalu `df.loc["22001"]`), akses berdasarkan nama kolom yang eksplisit, atau seleksi berbasis kondisi logika. Ini pilihan utama untuk data operasional karena **self-documented** — kode tetap benar walau urutan baris/kolom berubah.
- Gunakan **`.iloc[]`** ketika yang dibutuhkan adalah **posisi fisik** baris/kolom: mengambil baris pertama/terakhir (`df.iloc[-1]`, `df.iloc[0]`), mengambil n baris teratas setelah sorting (`df.sort_values("IPK").iloc[:10]`), atau berjalan pada dataset tanpa indeks bermakna.

**Risiko penggunaan yang salah:**

1. **Kekeliruan off-by-one**: `.loc[0:2]` *inclusive* (3 baris) sedangkan `.iloc[0:2]` eksklusif (2 baris). Mencampur keduanya tanpa sadar menghasilkan jumlah baris berbeda dari harapan — bug halus yang sulit dilacak.
2. **KeyError pada `.loc[]`**: indeks label tidak selalu 0,1,2,... Setelah `df = df[df["IPK"] >= 3.5]` (filter), label baris asli dipertahankan (misalnya 0, 2, 5) — `df.loc[1]` akan KeyError, dan `df.loc[0]` mengambil baris pertama *label* 0, bukan baris pertama hasil filter. Posisi ≠ label.
3. **`SettingWithCopyWarning` / data tidak tersimpan**: memodifikasi hasil *chained indexing* seperti `df[df["Prodi"]=="SI"]["IPK"] = 0` sering tidak mengubah `df` asli (operasi pada *copy*). Cara aman: `df.loc[df["Prodi"]=="SI", "IPK"] = 0` — modifikasi selalu dilakukan dengan `.loc[]` satu langkah.
4. **Akses posisi yang rapuh terhadap perubahan struktur**: `df.iloc[:, 3]` tergantung urutan kolom; jika kolom disisipkan/diurut ulang, yang terambil bisa kolom yang salah — sebaliknya `df.loc[:, "IPK"]` aman.

---

### 4. Pola split-apply-combine pada GroupBy Pandas — dan perbandingannya dengan SQL GROUP BY

**Pola split-apply-combine** adalah cara Pandas mengimplementasikan operasi GroupBy dalam **tiga fase**:

1. **Split**: data dipecah menjadi kelompok-kelompok berdasarkan nilai *grouping key* (misalnya per `Prodi`).
2. **Apply**: fungsi agregasi diterapkan **secara independen pada setiap kelompok** (mean, sum, count, atau fungsi kustom).
3. **Combine**: hasil dari semua kelompok digabung kembali menjadi satu struktur (Series/DataFrame) baru.

```python
import pandas as pd

df = pd.DataFrame({
    "Prodi": ["SI", "SI", "SK", "SI", "SK", "SK", "SI", "SK"],
    "IPK":   [3.75, 3.42, 3.88, 3.10, 3.65, 3.92, 3.55, 3.20],
    "SKS":   [20, 18, 22, 20, 24, 20, 18, 22],
})

# Agregasi tunggal
rata = df.groupby("Prodi")["IPK"].mean()

# Multiple agregasi sekaligus
stats = df.groupby("Prodi")["IPK"].agg(["mean", "median", "std", "count"])

# Kolom berbeda dengan agregasi berbeda
summary = df.groupby("Prodi").agg({
    "IPK": ["mean", "min", "max"],
    "SKS": ["sum", "mean"],
})
```

**Perbandingan dengan klausa `GROUP BY` SQL** — keduanya analog secara konsep (kelompokkan → agregasi per kelompok → satu baris hasil per kelompok):

```sql
-- SQL: rata-rata IPK per prodi
SELECT Prodi, AVG(IPK) AS Rata_IPK, COUNT(*) AS Jumlah
FROM mahasiswa
GROUP BY Prodi;
```

```python
# Pandas: ekuivalen persis
df.groupby("Prodi").agg(
    Rata_IPK=("IPK", "mean"),
    Jumlah=("IPK", "count"),
)
```

| Aspek | SQL GROUP BY | Pandas GroupBy |
|-------|--------------|----------------|
| Hasil | Flat result set (tabel) | Series/DataFrame dengan indeks = grouping key |
| Agregasi | Fungsi standar (AVG, SUM, COUNT, MIN, MAX) | Semua fungsi standar **plus fungsi kustom/lambda** per kolom |
| Kolom berbeda, agregasi berbeda | Butuh query terpisah atau subquery | Satu `agg()` dictionary: `{"IPK": ["mean","max"], "SKS": ["sum"]}` |
| Operasi lanjutan | Terbatas (HAVING) | `transform()` (nilai agregasi dikembalikan ke tiap baris), `filter()` (buang kelompok berdasarkan kriteria), `apply()` (operasi arbitrer per kelompok), multiple grouping keys (`groupby(["Prodi","Semester"])`) |

Keunggulan praktis Pandas: setelah split, kita bisa melakukan hal yang tidak mudah dalam satu query SQL — misalnya `df.groupby("Prodi").filter(lambda g: len(g) >= 10)` untuk menyimpan hanya prodi beranggota ≥ 10, atau `transform("mean")` untuk menambahkan kolom "rata-rata prodi masing-masing mahasiswa" tanpa merge.

---

### 5. Empat tipe join pada `pd.merge()` dan kapan menggunakannya dalam Sistem Informasi

| Tipe `how=` | Perilaku | SQL Ekuivalen |
|-------------|----------|---------------|
| `inner` (default) | Hanya baris dengan key yang ada **di kedua** tabel; baris tanpa pasangan dibuang | `INNER JOIN` |
| `outer` | **Semua** baris dari kedua tabel; sisi tanpa pasangan diisi `NaN` | `FULL OUTER JOIN` |
| `left` | **Semua** baris tabel kiri dipertahankan; baris kanan tanpa pasangan → `NaN` | `LEFT JOIN` |
| `right` | **Semua** baris tabel kanan dipertahankan; baris kiri tanpa pasangan → `NaN` | `RIGHT JOIN` |

```python
mhs = pd.DataFrame({"NIM": ["22001", "22002", "22003"],
                    "Nama": ["Andi", "Budi", "Citra"]})
nilai = pd.DataFrame({"NIM": ["22001", "22002", "22005"],
                      "Nilai": [85, 70, 90]})

pd.merge(mhs, nilai, on="NIM", how="inner")  # 22001, 22002 saja
pd.merge(mhs, nilai, on="NIM", how="left")   # + 22003 (Nilai=NaN)
pd.merge(mhs, nilai, on="NIM", how="right")  # + 22005 (Nama=NaN)
pd.merge(mhs, nilai, on="NIM", how="outer")  # 22001-22003, 22005
```

**Kapan menggunakan masing-masing dalam konteks data operasional SI:**

1. **`inner`** — untuk laporan transaksi yang **hanya valid bila kedua sisi lengkap**: laporan nilai hanya untuk mahasiswa yang benar-benar terdaftar, transaksi yang cocok dengan master produk. Ini menghindari record setengah jadi masuk perhitungan agregasi (rata-rata, total).
2. **`left`** — untuk **master–detail report** yang wajib memuat seluruh entitas master meski tanpa transaksi: daftar *semua* mahasiswa (master) beserta nilainya *jika ada* (detail); mahasiswa tanpa nilai tampil dengan `NaN` — justru ini yang dicari pada audit ("mahasiswa yang belum mengisi KRS" = baris hasil left join dengan `Nilai` NaN).
3. **`right`** — jarang dipakai secara eksplisit karena setara dengan *left join yang dibalik* (`pd.merge(a, b, how="right")` ≡ `pd.merge(b, a, how="left")`). Digunakan saat tabel kanan adalah entitas utama analisis (misalnya semua record nilai yang harus dicocokkan dengan data mahasiswa yang mungkin tidak lengkap).
4. **`outer`** — untuk **rekonsiliasi dan pemeriksaan integritas antar sistem**: menemukan *semua* perbedaan dua arah — mahasiswa tanpa nilai (anomali master) sekaligus nilai tanpa mahasiswa (orphan record dari bug ETL). Baris `NaN` di sisi mana pun adalah daftar *data quality issue* yang harus ditindaklanjuti.

Pilihan `how` yang tepat menjaga **integritas data hasil penggabungan**: `inner` yang terlalu agresif bisa diam-diam membuang data; `outer`/`left` yang mempertahankan `NaN` menuntut penanganan missing values pada tahap cleaning berikutnya.

---

### 6. Tiga strategi penanganan missing values (deletion, imputation, flagging)

Missing values (NaN/None/NaT) disebabkan oleh field yang tidak diisi pengguna, kegagalan sensor, merge dengan key yang tidak cocok, atau bug ETL. Modul menyebut studi bahwa data cleaning (termasuk penanganan missing) memakan **60–80% waktu** analisis. Tiga strategi utama:

**a) Deletion (menghapus)** — `df.dropna()`, `dropna(axis=1)`, `dropna(thresh=n)`

Menghapus baris/kolom yang mengandung missing.

*Kapan digunakan:* ketika missing bersifat **MCAR** (*Missing Completely At Random* — hilangnya benar-benar acak dan tidak berkaitan dengan nilai apa pun), jumlah baris terdampak **kecil** (misalnya < 5% data) sehingga menghapusnya tidak mengurangi kekuatan analisis, atau ketika field kunci (NIM, tanggal transaksi) hilang sehingga baris tidak bisa diproses sama sekali. *Risiko:* menghilangkan informasi berharga jika missing tersebar non-random (MNAR), dan bisa menggeser distribusi data.

**b) Imputation (mengisi estimasi)** — `df.fillna()`

Mengisi missing dengan nilai estimasi: konstanta (`fillna({"Semester": 1})`), statistik kolom (mean/median untuk numerik, modus untuk kategorikal), atau **ffill/bfill** (nilai sebelumnya/berikutnya) khusus data time-series.

*Kapan digunakan:* ketika missing bersifat **MAR** (*Missing At Random* — hilang berkaitan dengan variabel lain yang terobservasi) dan kita ingin **mempertahankan ukuran dataset** (baris mahal untuk diperoleh, atau agregasi butuh denominator penuh). Median lebih tahan outlier daripada mean. *Risiko:* mengurangi varians natural data dan dapat **memperkenalkan bias** jika estimasi salah — selalu laporkan berapa persen data yang diimputasi.

**c) Flagging (menandai)** — buat kolom indikator, pertahankan NaN

Menambahkan kolom penanda (misalnya `df["IPK_missing"] = df["IPK"].isnull()`) dan/atau membiarkan NaN apa adanya untuk dianalisis terpisah.

*Kapan digunakan:* ketika **hilangnya nilai itu sendiri informatif** (**MNAR** — misalnya IPK kosong karena mahasiswa cuti/bermasalah; nilai transaksi kosong karena transaksi gagal), ketika kepatuhan/audit menuntut data asli tidak dimodifikasi, atau sebagai pasangan imputation agar model/laporan tahu baris mana hasil estimasi. Modul menegaskan MNAR memerlukan **pemodelan khusus**, bukan sekadar hapus/isi.

```python
# Deteksi
df.isnull().sum()                       # jumlah missing per kolom

# 1) Deletion
df_bersih = df.dropna()

# 2) Imputation
df["IPK"] = df["IPK"].fillna(df["IPK"].median())
df_ts = df_ts.fillna(method="ffill")    # time-series

# 3) Flagging
df["IPK_missing"] = df["IPK"].isnull()
```

---

### 7. Matplotlib vs Seaborn: level abstraksi, kemudahan, jenis plot, dan kapan menggunakan masing-masing

| Aspek | Matplotlib | Seaborn |
|-------|-----------|---------|
| **Level abstraksi** | **Low-level / foundational**: paradigma object-oriented (Figure → Axes → elemen plot); setiap elemen (warna, label, tick, anotasi) dimanipulasi secara granular dan independen | **High-level**: antarmuka statistik di atas Matplotlib; satu fungsi menghasilkan plot lengkap dengan styling otomatis |
| **Kemudahan** | Lebih verbose — butuh beberapa baris untuk judul, label, grid, legenda | Ringkas; styling, palet warna, legend, dan agregasi internal ditangani otomatis |
| **Integrasi Pandas** | Butuh ekstrak array manual (`df["kolom"].values`) | Menerima DataFrame langsung via `data=`, plot dengan nama kolom (`x="Prodi", y="IPK"`) |
| **Jenis plot** | Umum/fundamental: line, bar, scatter, histogram, boxplot, pie — kontrol penuh atas semuanya | **Statistik khusus**: `histplot`/`kdeplot` (distribusi), `boxplot`/`violinplot`, `regplot` (regresi otomatis), `heatmap` (matriks korelasi), `pairplot` (scatter matrix), `countplot`/`barplot` (kategorikal dengan confidence interval otomatis), `catplot`/`relplot`/`displot` (Figure-level + faceting) |
| **Output default** | Polos, butuh styling manual (atau style preset seperti `seaborn-v0_8-whitegrid`, `ggplot`) | Estetika statistik yang polished secara default |

**Kapan menggunakan masing-masing:**

- **Seaborn** untuk **exploratory data analysis (EDA)** dan laporan analitik cepat: melihat distribusi, korelasi antar variabel, perbandingan antar kategori — satu baris kode per plot, hasil sudah informatif. Misalnya `sns.heatmap(df.corr())` langsung menghasilkan matriks korelasi beranotasi.
- **Matplotlib** ketika dibutuhkan **kontrol granular**: dashboard dengan layout subplots kompleks, anotasi presisi (misalnya panah "Pandemi" pada titik tren), kustomisasi sumbu/warna/ukuran hingga detail terakhir untuk laporan profesional atau publikasi, serta semua plot yang tidak tersedia di Seaborn.
- **Praktik terbaik: gunakan keduanya bersama** — Seaborn untuk menghasilkan plot statistik, Matplotlib untuk menata Figure/Axes dan menyesuaikan detail (`plt.subplots()`, `axes[i].set_title()`, `plt.savefig()`).

---

### 8. Box plot vs violin plot

**Box plot (box-and-whisker)** merangkum distribusi dengan **lima angka ringkasan**:

- **Median** (garis tengah box);
- **Kuartil 1 (Q1)** dan **Kuartil 3 (Q3)** — tepi bawah dan atas box;
- **IQR** (interquartile range = Q3 − Q1) — panjang box, tempat 50% data tengah berada;
- **Whisker** — data dalam rentang ±1.5×IQR dari kuartil;
- **Outlier** — titik di luar whisker.

Informasi: ringkasan posisi dan sebaran yang **sangat ringkas**, cocok untuk membandingkan **median dan rentang antar kelompok** serta mendeteksi outlier.

**Violin plot** menggabungkan box plot dengan **KDE (Kernel Density Estimation)**: bentuk "biola" menunjukkan **estimasi kepadatan probabilitas** di setiap nilai — melebar berarti banyak data di nilai tersebut, menyempit berarti sedikit. Biasanya box plot mini tetap ditampilkan di dalamnya (`inner="box"`), sehingga informasi box plot tidak hilang.

| Informasi | Box plot | Violin plot |
|-----------|----------|-------------|
| Median, kuartil, IQR, outlier | ✓ | ✓ (dengan inner box) |
| Bentuk distribusi (bimodal/skew/multimodal) | ✗ — tersembunyi | ✓ — inti keunggulannya |
| Ukuran data yang dibutuhkan | Kecil pun informatif | Butuh data cukup agar KDE stabil |
| Keterbacaan (untuk audiens umum) | Sangat dikenal | Perlu penjelasan singkat |

**Kapan violin plot lebih informatif:**

1. **Distribusi bimodal/multimodal**: dua kelompok IPK yang berbeda (misalnya kelompok reguler ~3.2 dan cum laude ~3.8) dalam satu prodi menghasilkan violin **berpinggang sempit di tengah** — pola ini sama sekali tidak terlihat pada box plot, karena dua distribusi yang sangat berbeda bentuk dapat memiliki kuartil dan median yang sama persis.
2. **Membandingkan bentuk distribusi antar kategori** (IPK per prodi): violin berdampingan menunjukkan sekaligus *di mana* data menumpuk di tiap kategori, bukan hanya kuartilnya.
3. **Dataset cukup besar** (ratusan baris per kelompok) sehingga estimasi KDE representatif — pada data sangat sedikit, KDE bisa menghasilkan bentuk yang menyesatkan dan box plot lebih jujur.

---

### 9. Kegunaan heatmap korelasi dalam EDA dan interpretasinya

**Kegunaan:** `sns.heatmap(df.corr(), annot=True, cmap="RdBu_r", center=0)` menampilkan **matriks korelasi Pearson** antara semua pasangan variabel numerik sebagai peta warna dengan angka korelasinya. Dalam EDA, heatmap adalah **quick overview of relationship strength**: sekali pandang terlihat variabel mana yang bergerak bersama, mana yang berlawanan, dan mana yang tidak berhubungan — tanpa harus menggambar puluhan scatter plot satu per satu. Modul menyarankan heatmap untuk dataset dengan banyak variabel (pairplot menjadi terlalu besar jika variabel > 8).

**Interpretasi nilai korelasi (rentang −1 s.d. +1):**

- **Positif (+)**: hubungan **searah** — ketika satu variabel naik, variabel lain cenderung naik. Semakin mendekati +1, hubungan linear positifnya makin kuat. Contoh: Jam_Belajar vs IPK (+0.7).
- **Negatif (−)**: hubungan **berlawanan arah** — ketika satu naik, yang lain cenderung turun. Contoh: absensi vs IPK (−0.6); semakin jarang hadir, IPK cenderung menurun.
- **Nol (0)**: **tidak ada hubungan linear** — perubahan satu variabel tidak dapat diprediksi dari variabel lain. Catatan: korelasi 0 tetap mungkin menyembunyikan hubungan non-linear (misalnya hubungan berbentuk U).

Pada `cmap="RdBu_r", center=0`: merah = korelasi positif, biru = negatif, putih ≈ nol — orientasi warna konsisten sehingga pola langsung terbaca.

**Contoh insight yang dapat diperoleh:**

1. **Faktor pendorong kinerja**: heatmap data kinerja mahasiswa menunjukkan `Kehadiran_pct` vs `IPK` = +0.75 dan `Jam_Belajar` vs `IPK` = +0.68 → intervensi kehadiran dan jam belajar berpotensi menaikkan IPK; prioritas program mentoring diberikan pada variabel berkorelasi tertinggi.
2. **Deteksi multikolinearitas**: `Kehadiran` vs `SKS_Lulus` = +0.9 → keduanya mengukur hal yang hampir sama; untuk pemodelan, salah satu dapat dibuang (feature selection) agar model tidak duplikatif.
3. **Variabel yang tidak relevan**: `Semester` vs `IPK` ≈ 0 → semester tidak cocok dijadikan prediktor IPK.
4. **Kualitas data**: korelasi antar kolom yang semua nilainya 1.0 atau NaN bisa menandakan kolom konstan atau masalah input — sinyal untuk kembali ke tahap cleaning.

**Dua kaveat penting:** (1) *correlation does not imply causation* — korelasi tinggi bukan bukti sebab-akibat, bisa ada confounding variable; (2) korelasi Pearson hanya mengukur **hubungan linear**.

---

### 10. Tahapan pipeline pengolahan data end-to-end dan library untuk setiap tahap

Modul mendefinisikan **lima tahap** pipeline data, masing-masing dengan library utama dan operasi kunci:

| # | Tahapan | Library Utama | Operasi Kunci |
|---|---------|---------------|---------------|
| 1 | **Akuisisi data** | Pandas | `pd.read_csv()`, `pd.read_excel()`, `pd.read_json()`, pembacaan database SQL/API |
| 2 | **Pembersihan data (cleaning)** | Pandas | `dropna()`, `fillna()`, `drop_duplicates()`, `astype()`, `pd.to_numeric()`, `pd.to_datetime()` |
| 3 | **Transformasi & agregasi** | Pandas, NumPy | filter (boolean indexing), `sort_values()`, `groupby().agg()`, `merge()`, `pivot_table()` |
| 4 | **Visualisasi** | Matplotlib, Seaborn | line/bar/scatter/histogram, `boxplot`, `heatmap`, `pairplot`, dashboard subplots |
| 5 | **Ekspor hasil** | Pandas | `to_csv()`, `to_excel()`, `to_json()` |

**Contoh konkret — analisis data kinerja mahasiswa (data operasional SI):**

1. **Akuisisi**: `df = pd.read_csv("data_kinerja_mhs.csv")` berisi NIM, Prodi, Semester, Kehadiran_pct, Jam_Belajar, SKS_Lulus, IPK.
2. **Cleaning**: audit `df.isnull().sum()` menemukan 10 IPK kosong → imputasi median `df["IPK"].fillna(df["IPK"].median())`; `df.drop_duplicates(subset=["NIM"])` membuang duplikat; `pd.to_numeric()` memastikan IPK bertipe numerik.
3. **Transformasi & agregasi**: buat kolom turunan `Status = np.where(IPK < 2.5, "Risiko DO", ...)`; agregasi per prodi `df.groupby("Prodi").agg(Rata_IPK=("IPK","mean"), Jumlah_Risiko=("Status", lambda s:(s=="Risiko DO").sum()))` — menghasilkan ringkasan kinerja dan jumlah mahasiswa berisiko drop out per prodi.
4. **Visualisasi**: dashboard 2×2 — box plot IPK per prodi (dengan garis batas risiko 2.5), scatter Kehadiran vs IPK, bar chart status mahasiswa, heatmap korelasi faktor kinerja.
5. **Ekspor & insight**: simpan dashboard `plt.savefig("dashboard_kinerja_mhs.png", dpi=150)` dan ringkasan `summary.to_csv("ringkasan_prodi.csv")` untuk manajemen akademik; insight seperti "prodi X memiliki 15% mahasiswa berisiko DO yang didominasi kehadiran rendah" menjadi dasar keputusan intervensi.

Pola ini (**Akuisisi → Cleaning → Transformasi → Visualisasi → Insight/Ekspor**) bersifat linear untuk analisis batch dan dapat diadaptasi menjadi pipeline real-time dengan orchestrator seperti Apache Airflow atau Prefect. Dalam praktik, tahap cleaning adalah yang paling lama (60–80% waktu), dan setiap tahap wajib memvalidasi output-nya sebelum diteruskan (prinsip *garbage in, garbage out*).

---

## B. Soal Praktik

Kode program jawaban untuk 6 soal praktik tersedia di folder `praktik/`:

| No | File | Deskripsi |
|----|------|-----------|
| 1 | `praktik/praktik_1_distribusi_nilai.py` | Simulasi 10.000 nilai ujian distribusi normal (mean=75, std=10) dengan NumPy, persentase A/B/C/D, histogram Matplotlib |
| 2 | `praktik/praktik_2_analisis_karyawan.py` | DataFrame 50 karyawan, analisis gaji per departemen + masa kerja, bar plot & box plot Seaborn |
| 3 | `praktik/praktik_3_analisis_penjualan.py` | Fungsi `analisis_data(csv_path)`: cleaning, pendapatan per bulan & kategori, dashboard 2×2 |
| 4 | `praktik/praktik_4_analisis_akademik.py` | Merge dua CSV, IPK per mahasiswa, top-10, distribusi IPK per prodi (Seaborn) |
| 5 | `praktik/praktik_5_time_series.py` | Resampling mingguan/bulanan, moving average 7-hari, line plot tren + confidence interval |
| 6 | `praktik/praktik_6_generate_report.py` | Fungsi `generate_report(data_path, output_dir)`: pipeline lengkap + heatmap/pairplot/bar plot + summary text |

Semua program sudah diuji dan dapat dijalankan langsung dengan `python praktik/praktik_N_*.py`. Setiap program membuat file data contohnya sendiri jika belum ada, dan hasil visualisasi disimpan sebagai file PNG.
