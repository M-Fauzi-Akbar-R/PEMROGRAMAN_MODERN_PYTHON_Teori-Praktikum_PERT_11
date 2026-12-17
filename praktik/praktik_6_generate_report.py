"""
Soal Praktik 6 — generate_report(data_path, output_dir): Pipeline Lengkap
==========================================================================
Fungsi generate_report(data_path, output_dir) menjalankan pipeline data
lengkap:
  1. Baca data (CSV)                          -> Pandas
  2. Bersihkan (missing values, duplikat,
     tipe data)                               -> Pandas
  3. Analisis (deskriptif, korelasi,
     grouping)                                -> Pandas + NumPy
  4. Laporan visual (heatmap korelasi,
     pairplot, bar plot agregasi)             -> Seaborn/Matplotlib
  5. Simpan ke output_dir + summary text

Fungsi harus menangani error dan menghasilkan summary text.
"""

import matplotlib
matplotlib.use("Agg")          # backend non-interaktif: grafik disimpan ke file
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns

np.random.seed(42)

FILE_CSV = "data_sistem.csv"


# ----------------------------------------------------------------------
# Data contoh: metrik operasional sistem informasi per hari
# ----------------------------------------------------------------------
def init_file():
    """Membuat file CSV contoh (200 hari metrik operasional) jika belum ada."""
    import os
    if os.path.exists(FILE_CSV):
        return
    n = 200
    df = pd.DataFrame({
        "Tanggal": pd.date_range("2025-06-01", periods=n, freq="D")
                       .strftime("%Y-%m-%d"),
        "Pengunjung": np.random.poisson(500, n),
        "Transaksi": (np.random.poisson(500, n)
                      * np.random.uniform(0.1, 0.35, n)).astype(int),
        "Durasi_Login_menit": np.random.normal(12, 3, n),
        "Kepuasan_1_5": np.clip(np.random.normal(4.2, 0.5, n), 1, 5).round(2),
        "Uptime_pct": np.clip(np.random.normal(99.5, 0.4, n), 95, 100).round(3),
    })
    # Korelasi alami: transaksi proporsional pengunjung, kepuasan turun saat ramai
    df["Transaksi"] = (df["Pengunjung"] * np.random.uniform(0.15, 0.35, n)
                       ).astype(int)
    df["Kepuasan_1_5"] = np.clip(
        5.2 - df["Pengunjung"] / 500 * 0.4 + np.random.normal(0, 0.3, n),
        1, 5).round(2)

    # Tanam masalah data quality untuk demo cleaning
    df.loc[df.sample(12, random_state=1).index, "Pengunjung"] = np.nan
    df.loc[df.sample(8, random_state=2).index, "Kepuasan_1_5"] = np.nan
    duplikat = df.sample(10, random_state=3)
    df = pd.concat([df, duplikat], ignore_index=True)
    df["Durasi_Login_menit"] = df["Durasi_Login_menit"].astype(object)
    df.loc[df.sample(6, random_state=4).index, "Durasi_Login_menit"] = "12,5"
    df.to_csv(FILE_CSV, index=False)
    print(f"[info] File contoh '{FILE_CSV}' dibuat ({len(df)} baris, "
          f"dengan missing/duplikat/tipe salah untuk demo).")


# ----------------------------------------------------------------------
# Fungsi utama sesuai soal
# ----------------------------------------------------------------------
def generate_report(data_path, output_dir):
    """
    Menjalankan pipeline data lengkap dan menghasilkan laporan visual.

    Parameter:
        data_path  : path file CSV sumber
        output_dir : folder tujuan semua output (dibuat otomatis)

    Mengembalikan: True jika berhasil, False jika gagal.
    """
    # ── Validasi awal (fail-fast) ──
    if not os.path.isfile(data_path):
        print(f"[error] File data '{data_path}' tidak ditemukan.")
        return False

    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError as e:
        print(f"[error] Gagal membuat folder output: {e}")
        return False

    print("=" * 64)
    print("  PIPELINE GENERATE REPORT")
    print("=" * 64)
    summary_lines = []

    # ═══ Tahap 1: Akuisisi ═══
    try:
        df = pd.read_csv(data_path)
        print(f"[tahap 1] Data dimuat: {df.shape[0]} baris x {df.shape[1]} kolom")
        summary_lines.append(f"Sumber data        : {data_path}")
        summary_lines.append(f"Ukuran awal        : {df.shape[0]} baris x "
                             f"{df.shape[1]} kolom")
    except (FileNotFoundError, pd.errors.ParserError, OSError) as e:
        print(f"[error] Gagal membaca '{data_path}': {e}")
        return False

    # ═══ Tahap 2: Pembersihan ═══
    try:
        n_sebelum = len(df)
        df = df.drop_duplicates()
        n_dup = n_sebelum - len(df)

        n_missing = int(df.isnull().sum().sum())
        # Numerik: imputasi median; teks: biarkan (kolom Tanggal)
        kolom_numerik = ["Pengunjung", "Transaksi", "Durasi_Login_menit",
                         "Kepuasan_1_5", "Uptime_pct"]
        n_imputasi = 0
        for kol in kolom_numerik:
            if kol in df.columns:
                df[kol] = df[kol].astype(str).str.replace(",", ".").str.strip()
                df[kol] = pd.to_numeric(df[kol], errors="coerce")
                n_isi = int(df[kol].isna().sum())
                if n_isi and df[kol].notna().sum() > 0:
                    df[kol] = df[kol].fillna(df[kol].median())
                    n_imputasi += n_isi

        df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
        df = df.dropna(subset=["Tanggal"]).sort_values("Tanggal")

        print(f"[tahap 2] Cleaning: {n_dup} duplikat dihapus, "
              f"{n_imputasi} missing diimputasi median, tipe data dikoreksi")
        print(f"          Data bersih: {len(df)} baris")
        summary_lines.append(f"Duplikat dihapus    : {n_dup} baris")
        summary_lines.append(f"Missing diimputasi : {n_imputasi} nilai (median)")
        summary_lines.append(f"Ukuran bersih      : {len(df)} baris")
    except (KeyError, ValueError) as e:
        print(f"[error] Cleaning gagal: {e}")
        return False

    # ═══ Tahap 3: Analisis (deskriptif, korelasi, grouping) ═══
    try:
        deskriptif = df[kolom_numerik].describe().round(2)
        corr = df[kolom_numerik].corr().round(2)

        df["Bulan"] = df["Tanggal"].dt.to_period("M").astype(str)
        grouping = df.groupby("Bulan").agg(
            Rata_Pengunjung=("Pengunjung", "mean"),
            Total_Transaksi=("Transaksi", "sum"),
            Rata_Kepuasan=("Kepuasan_1_5", "mean"),
        ).round(2)

        print(f"\n[tahap 3] Statistik deskriptif:\n{deskriptif.to_string()}")
        print(f"\n          Korelasi utama dengan Transaksi:")
        print((corr["Transaksi"].drop("Transaksi").sort_values(ascending=False)
               .to_string()))

        # Insight otomatis untuk summary
        korelasi_tertinggi = corr["Transaksi"].drop("Transaksi").abs().idxmax()
        arah = "positif" if corr.loc[korelasi_tertinggi, "Transaksi"] > 0 \
            else "negatif"
        summary_lines.append(
            f"Insight            : Transaksi berkorelasi {arah} terkuat "
            f"dengan '{korelasi_tertinggi}' "
            f"(r={corr.loc[korelasi_tertinggi, 'Transaksi']:.2f})")
    except (KeyError, ValueError) as e:
        print(f"[error] Analisis gagal: {e}")
        return False

    # ═══ Tahap 4: Laporan visual ═══
    try:
        buat_visual(df, kolom_numerik, corr, grouping, output_dir)
        summary_lines.append("Laporan visual     : heatmap_korelasi.png, "
                             "pairplot.png, bar_agregasi.png")
    except (ValueError, RuntimeError) as e:
        print(f"[warning] Visualisasi gagal: {e} — lanjut ke summary text.")

    # ═══ Tahap 5: Ekspor hasil + summary text ═══
    try:
        deskriptif.to_csv(os.path.join(output_dir, "statistik_deskriptif.csv"))
        grouping.to_csv(os.path.join(output_dir, "agregasi_bulanan.csv"))

        summary_path = os.path.join(output_dir, "summary_report.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("SUMMARY REPORT — DATA SISTEM OPERASIONAL\n")
            f.write("=" * 60 + "\n")
            for baris in summary_lines:
                f.write(baris + "\n")
        print(f"\n[tahap 5] Hasil disimpan ke folder '{output_dir}':")
        for nama in sorted(os.listdir(output_dir)):
            print(f"          - {nama}")
        print(f"[selesai] Pipeline berhasil dijalankan.")
        return True
    except OSError as e:
        print(f"[error] Gagal menyimpan hasil: {e}")
        return False


def buat_visual(df, kolom_numerik, corr, grouping, out_dir):
    """Menghasilkan 3 laporan visual: heatmap, pairplot, bar plot."""
    sns.set_theme(style="whitegrid")

    # 1. Heatmap korelasi
    fig, ax = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Heatmap Korelasi Metrik Operasional",
                 fontweight="bold", fontsize=13)
    fig.savefig(os.path.join(out_dir, "heatmap_korelasi.png"), dpi=150)
    plt.close(fig)

    # 2. Pairplot (scatter matrix semua pasangan variabel numerik)
    g = sns.pairplot(df[kolom_numerik], diag_kind="kde",
                     plot_kws={"alpha": 0.5, "s": 15}, corner=True)
    g.figure.suptitle("Pairplot Metrik Operasional", y=1.02,
                      fontsize=13, fontweight="bold")
    g.figure.savefig(os.path.join(out_dir, "pairplot.png"), dpi=150)
    plt.close(g.figure)

    # 3. Bar plot agregasi bulanan
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].bar(grouping.index, grouping["Total_Transaksi"],
                color="#1B6B7A")
    axes[0].set_title("Total Transaksi per Bulan", fontweight="bold")
    axes[0].set_ylabel("Jumlah Transaksi")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(x=grouping.index, y=grouping["Rata_Pengunjung"],
                hue=grouping.index, palette="viridis", legend=False,
                ax=axes[1])
    axes[1].set_title("Rata-rata Pengunjung per Bulan", fontweight="bold")
    axes[1].set_ylabel("Rata-rata Pengunjung")
    axes[1].tick_params(axis="x", rotation=20)

    fig.suptitle("Agregasi Bulanan Metrik Operasional",
                 fontsize=13, fontweight="bold")
    fig.savefig(os.path.join(out_dir, "bar_agregasi.png"), dpi=150)
    plt.close(fig)
    print("[tahap 4] 3 laporan visual berhasil dibuat.")


def main():
    init_file()
    generate_report(FILE_CSV, "output_report")


if __name__ == "__main__":
    main()
