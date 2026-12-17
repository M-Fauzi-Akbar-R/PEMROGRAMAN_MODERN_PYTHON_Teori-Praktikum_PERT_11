"""
Soal Praktik 2 — Analisis Data 50 Karyawan (Pandas + Seaborn)
==============================================================
Membuat DataFrame berisi data 50 karyawan (NIP, Nama, Departemen,
Gaji, Tahun_Masuk), lakukan analisis:
  1. Rata-rata gaji per departemen
  2. Karyawan dengan gaji tertinggi
  3. Distribusi masa kerja
Visualisasi: bar plot dan box plot menggunakan Seaborn.
"""

import matplotlib
matplotlib.use("Agg")          # backend non-interaktif: grafik disimpan ke file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

TAHUN_SEKARANG = 2026
np.random.seed(42)

# Nama depan & belakang untuk menghasilkan 50 nama karyawan unik
NAMA_DEPAN = ["Andi", "Budi", "Citra", "Dewi", "Eko", "Fitri", "Gunawan",
              "Hana", "Indra", "Joko", "Kartika", "Lestari", "Maya",
              "Nur", "Okta", "Putri", "Rizki", "Sari", "Taufik", "Umar"]
NAMA_BELAKANG = ["Pratama", "Santoso", "Dewi", "Lestari", "Saputra",
                 "Handayani", "Wibowo", "Puspita", "Gunawan", "Susilo",
                 "Hidayat", "Nugroho", "Wijaya", "Kusuma", "Ramadhan"]
DEPARTEMEN = ["IT", "Finance", "HRD", "Marketing", "Operasional"]


def buat_dataframe_karyawan(n=50):
    """Membuat DataFrame 50 karyawan dengan data sintetis yang wajar."""
    nip_list = [f"19{np.random.randint(80, 99)}{i:04d}" for i in range(1, n + 1)]

    # Kombinasi nama unik
    nama_set = set()
    while len(nama_set) < n:
        nama_set.add(f"{np.random.choice(NAMA_DEPAN)} {np.random.choice(NAMA_BELAKANG)}")
    nama_list = sorted(nama_set)

    df = pd.DataFrame({
        "NIP": nip_list,
        "Nama": nama_list,
        "Departemen": np.random.choice(DEPARTEMEN, n, p=[0.25, 0.20, 0.15, 0.20, 0.20]),
        "Gaji": np.round(np.random.normal(9_000_000, 2_500_000, n) / 100_000) * 100_000,
        "Tahun_Masuk": np.random.randint(2012, 2025, n),
    })
    df["Gaji"] = df["Gaji"].clip(4_000_000, 20_000_000).astype(int)
    # Tambahkan 1 karyawan gaji tinggi (direktur) untuk menarik box plot
    df.loc[df.index[0], "Gaji"] = 22_500_000
    df["Masa_Kerja"] = TAHUN_SEKARANG - df["Tahun_Masuk"]
    return df


def analisis(df):
    """Menjalankan tiga analisis yang diminta soal."""
    print("=" * 64)
    print("  ANALISIS DATA 50 KARYAWAN")
    print("=" * 64)

    # 1. Rata-rata gaji per departemen (split-apply-combine)
    rata_gaji = df.groupby("Departemen")["Gaji"].agg(
        Rata_Gaji="mean", Jumlah="count", Median_Gaji="median"
    ).round(0).sort_values("Rata_Gaji", ascending=False)
    print("\n[1] Rata-rata gaji per departemen:")
    print(rata_gaji.to_string())

    # 2. Karyawan dengan gaji tertinggi (sort_values + iloc)
    tertinggi = df.sort_values("Gaji", ascending=False).iloc[0]
    print(f"\n[2] Karyawan gaji tertinggi: {tertinggi['Nama']} "
          f"({tertinggi['NIP']}, {tertinggi['Departemen']}) "
          f"- Rp {tertinggi['Gaji']:,}")
    top5 = df.nlargest(5, "Gaji")[["NIP", "Nama", "Departemen", "Gaji"]]
    print("\n    Top-5 gaji tertinggi:")
    print(top5.to_string(index=False))

    # 3. Distribusi masa kerja
    print("\n[3] Distribusi masa kerja (tahun):")
    print(df["Masa_Kerja"].describe().round(2).to_string())
    print("\n    Sebaran masa kerja:")
    bin_labels = ["0-2 th", "3-5 th", "6-8 th", "9-11 th", "12+ th"]
    bins = pd.cut(df["Masa_Kerja"], bins=[-1, 2, 5, 8, 11, 100], labels=bin_labels)
    print(bins.value_counts().reindex(bin_labels).to_string())

    return rata_gaji


def visualisasi(df, rata_gaji):
    """Bar plot rata-rata gaji per departemen + box plot distribusi gaji."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    # Bar plot: rata-rata gaji per departemen (hue=x agar tanpa warning)
    sns.barplot(
        data=df, x="Departemen", y="Gaji", hue="Departemen",
        estimator="mean", errorbar=None, palette="viridis",
        legend=False, ax=axes[0],
    )
    axes[0].set_title("Rata-rata Gaji per Departemen",
                      fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Departemen", fontsize=11)
    axes[0].set_ylabel("Rata-rata Gaji (Rp)", fontsize=11)
    axes[0].tick_params(axis="x", rotation=20)
    # Format sumbu y dalam juta
    axes[0].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v/1e6:.0f} jt"))

    # Box plot: distribusi gaji per departemen (menunjukkan median & outlier)
    sns.boxplot(
        data=df, x="Departemen", y="Gaji", hue="Departemen",
        palette="Set2", legend=False, ax=axes[1],
    )
    axes[1].set_title("Distribusi Gaji per Departemen (Box Plot)",
                      fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Departemen", fontsize=11)
    axes[1].set_ylabel("Gaji (Rp)", fontsize=11)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v/1e6:.0f} jt"))

    fig.suptitle("Analisis Gaji 50 Karyawan — Bar Plot & Box Plot (Seaborn)",
                 fontsize=14, fontweight="bold")
    fig.savefig("analisis_karyawan.png", dpi=150)

    # Tambahan: histogram distribusi masa kerja
    fig2, ax2 = plt.subplots(figsize=(8, 5), constrained_layout=True)
    sns.histplot(data=df, x="Masa_Kerja", bins=range(0, 16),
                 color="#1B6B7A", ax=ax2)
    ax2.set_title("Distribusi Masa Kerja Karyawan",
                  fontsize=13, fontweight="bold")
    ax2.set_xlabel("Masa Kerja (tahun)", fontsize=11)
    ax2.set_ylabel("Jumlah Karyawan", fontsize=11)
    fig2.savefig("distribusi_masa_kerja.png", dpi=150)
    print("\n[info] Visualisasi disimpan: 'analisis_karyawan.png', "
          "'distribusi_masa_kerja.png'")


def main():
    df = buat_dataframe_karyawan(50)
    print(f"[info] DataFrame dibuat: {df.shape[0]} baris x {df.shape[1]} kolom")
    rata_gaji = analisis(df)
    visualisasi(df, rata_gaji)


if __name__ == "__main__":
    main()
