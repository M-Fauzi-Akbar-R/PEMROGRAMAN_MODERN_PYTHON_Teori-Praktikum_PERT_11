"""
Soal Praktik 3 — analisis_data(csv_path): Dashboard Penjualan 2x2
==================================================================
Fungsi analisis_data(csv_path) yang:
  1. Membaca file CSV berisi data penjualan
  2. Membersihkan missing values dan duplikat
  3. Menghitung total pendapatan per bulan dan per kategori produk
  4. Menghasilkan visualisasi dashboard 2x2 (Matplotlib/Seaborn)
"""

import matplotlib
matplotlib.use("Agg")          # backend non-interaktif: grafik disimpan ke file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FILE_CSV = "data_penjualan.csv"
FILE_DASHBOARD = "dashboard_penjualan.png"

np.random.seed(42)

# ----------------------------------------------------------------------
# Pembuatan data contoh (jika file CSV belum ada)
# ----------------------------------------------------------------------
def init_file():
    """Membuat file CSV contoh berisi data penjualan 6 bulan + 'kotor'."""
    if _exists(FILE_CSV):
        return
    n = 500
    tanggal = pd.date_range("2025-01-01", periods=180, freq="D")
    kategori = np.random.choice(["Elektronik", "ATK", "Furnitur", "Makanan"],
                                n, p=[0.35, 0.3, 0.15, 0.2])
    harga_map = {"Elektronik": 2_500_000, "ATK": 75_000,
                 "Furnitur": 1_500_000, "Makanan": 25_000}
    df = pd.DataFrame({
        "Tanggal": np.random.choice(tanggal, n),
        "Produk": [f"PRD{i:03d}" for i in np.random.randint(1, 21, n)],
        "Kategori": kategori,
        "Jumlah": np.random.randint(1, 6, n),
        "Harga_Satuan": [harga_map[k] for k in kategori],
    })
    # Tanam masalah data quality: missing values dan duplikat
    df.loc[df.sample(15, random_state=1).index, "Jumlah"] = np.nan
    df.loc[df.sample(10, random_state=2).index, "Kategori"] = np.nan
    df.loc[df.sample(8, random_state=3).index, "Harga_Satuan"] = np.nan
    duplikat = df.sample(12, random_state=4)
    df = pd.concat([df, duplikat, duplikat], ignore_index=True)
    df.to_csv(FILE_CSV, index=False)
    print(f"[info] File contoh '{FILE_CSV}' dibuat ({len(df)} baris, "
          f"dengan missing values & duplikat untuk demo cleaning).")


def _exists(path):
    from pathlib import Path
    return Path(path).exists()


# ----------------------------------------------------------------------
# Fungsi utama sesuai soal
# ----------------------------------------------------------------------
def analisis_data(csv_path):
    """
    Pipeline analisis data penjualan end-to-end.

    Parameter: csv_path (path file CSV)
    Mengembalikan tuple (df_bersih, pendapatan_bulanan, pendapatan_kategori)
    atau (None, None, None) jika pembacaan gagal.
    """
    # ═══ Tahap 1: Akuisisi ═══
    try:
        df = pd.read_csv(csv_path, parse_dates=["Tanggal"])
    except FileNotFoundError:
        print(f"[error] File '{csv_path}' tidak ditemukan.")
        return None, None, None
    except pd.errors.ParserError as e:
        print(f"[error] Format CSV tidak valid: {e}")
        return None, None, None

    print(f"\n[info] Data dimuat: {df.shape[0]} baris x {df.shape[1]} kolom")

    # ═══ Tahap 2: Pembersihan ═══
    print("\n--- Data Cleaning ---")
    print(f"Missing values sebelum cleaning:\n{df.isnull().sum().to_string()}")

    n_sebelum = len(df)
    df = df.drop_duplicates()
    print(f"\nDuplikat dihapus: {n_sebelum - len(df)} baris "
          f"(sisa {len(df)} baris)")

    # Missing values: baris tanpa Tanggal/Jumlah/Harga wajib dibuang
    # (tidak bisa dipakai menghitung pendapatan); Kategori kosong -> 'Lainnya'
    df = df.dropna(subset=["Tanggal", "Jumlah", "Harga_Satuan"])
    df["Kategori"] = df["Kategori"].fillna("Lainnya")
    print(f"Baris invalid (Tanggal/Jumlah/Harga kosong) dihapus: "
          f"sisa {len(df)} baris")
    print(f"Kategori kosong diimputasi menjadi 'Lainnya'")

    # Validasi tipe & nilai: Jumlah harus angka positif
    df["Jumlah"] = pd.to_numeric(df["Jumlah"], errors="coerce")
    df["Harga_Satuan"] = pd.to_numeric(df["Harga_Satuan"], errors="coerce")
    df = df[(df["Jumlah"] > 0) & (df["Harga_Satuan"] > 0)]

    # ═══ Tahap 3: Transformasi & Agregasi ═══
    df["Pendapatan"] = df["Jumlah"] * df["Harga_Satuan"]
    df["Bulan"] = df["Tanggal"].dt.to_period("M").astype(str)

    pendapatan_bulanan = df.groupby("Bulan")["Pendapatan"].sum()
    pendapatan_kategori = df.groupby("Kategori")["Pendapatan"].agg(
        Total="sum", Transaksi="count", Rata_per_Transaksi="mean"
    ).sort_values("Total", ascending=False)

    print("\n--- Hasil Agregasi ---")
    print(f"\nTotal pendapatan per bulan:\n{pendapatan_bulanan.to_string()}")
    print(f"\nTotal pendapatan per kategori:\n{pendapatan_kategori.round(0).to_string()}")

    # ═══ Tahap 4: Visualisasi dashboard 2x2 ═══
    buat_dashboard(df, pendapatan_bulanan, pendapatan_kategori)

    return df, pendapatan_bulanan, pendapatan_kategori


def buat_dashboard(df, pendapatan_bulanan, pendapatan_kategori):
    """Membuat dashboard 2x2 dengan Matplotlib/Seaborn."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

    # (1) Tren pendapatan per bulan — line plot
    axes[0, 0].plot(pendapatan_bulanan.index, pendapatan_bulanan.values / 1e6,
                    marker="o", color="#1B6B7A", linewidth=2)
    axes[0, 0].set_title("Total Pendapatan per Bulan", fontweight="bold")
    axes[0, 0].set_xlabel("Bulan")
    axes[0, 0].set_ylabel("Pendapatan (Juta Rp)")
    axes[0, 0].tick_params(axis="x", rotation=30)

    # (2) Total pendapatan per kategori — bar plot
    sns.barplot(
        x=pendapatan_kategori.index, y=pendapatan_kategori["Total"] / 1e6,
        hue=pendapatan_kategori.index, palette="viridis", legend=False,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Total Pendapatan per Kategori Produk",
                         fontweight="bold")
    axes[0, 1].set_xlabel("Kategori")
    axes[0, 1].set_ylabel("Pendapatan (Juta Rp)")

    # (3) Jumlah transaksi per kategori — countplot
    sns.countplot(data=df, x="Kategori", hue="Kategori",
                  palette="Set2", legend=False,
                  order=pendapatan_kategori.index, ax=axes[1, 0])
    axes[1, 0].set_title("Jumlah Transaksi per Kategori", fontweight="bold")
    axes[1, 0].set_xlabel("Kategori")
    axes[1, 0].set_ylabel("Jumlah Transaksi")

    # (4) Distribusi nilai transaksi per kategori — box plot
    sns.boxplot(data=df, x="Kategori", y="Pendapatan", hue="Kategori",
                palette="Set2", legend=False, showfliers=False,
                order=pendapatan_kategori.index, ax=axes[1, 1])
    axes[1, 1].set_title("Distribusi Nilai Transaksi per Kategori "
                         "(tanpa outlier)", fontweight="bold")
    axes[1, 1].set_xlabel("Kategori")
    axes[1, 1].set_ylabel("Pendapatan per Transaksi (Rp)")
    axes[1, 1].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v/1e6:.1f} jt"))
    axes[1, 1].tick_params(axis="x", rotation=20)

    fig.suptitle("Dashboard Analisis Penjualan",
                 fontsize=16, fontweight="bold")
    fig.savefig(FILE_DASHBOARD, dpi=150)
    print(f"\n[info] Dashboard 2x2 disimpan ke '{FILE_DASHBOARD}'")


def main():
    init_file()
    analisis_data(FILE_CSV)


if __name__ == "__main__":
    main()
