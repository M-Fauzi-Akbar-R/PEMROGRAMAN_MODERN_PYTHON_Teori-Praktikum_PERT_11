"""
Soal Praktik 4 — Merge Data Akademik, IPK, dan Top-10 Mahasiswa
================================================================
Diberikan dua file CSV:
  - data_mahasiswa.csv (NIM, Nama, Prodi)
  - data_nilai.csv     (NIM, Kode_MK, Nilai)
Program melakukan:
  1. Merge kedua data berdasarkan NIM
  2. Menghitung IPK per mahasiswa (bobot sama = rata-rata sederhana)
  3. Mengidentifikasi top-10 mahasiswa
  4. Memvisualisasikan distribusi IPK per prodi menggunakan Seaborn
"""

import matplotlib
matplotlib.use("Agg")          # backend non-interaktif: grafik disimpan ke file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FILE_MHS = "data_mahasiswa.csv"
FILE_NILAI = "data_nilai.csv"

np.random.seed(42)

PRODI_LIST = ["Sistem Informasi", "Sistem Komputer", "Teknologi Informasi"]
NAMA_DEPAN = ["Andi", "Budi", "Citra", "Dewi", "Eko", "Fitri", "Gunawan",
              "Hana", "Indra", "Joko", "Kartika", "Lestari", "Maya",
              "Nur", "Okta", "Putri", "Rizki", "Sari", "Taufik", "Umar"]
NAMA_BELAKANG = ["Pratama", "Santoso", "Lestari", "Saputra", "Handayani",
                 "Wibowo", "Puspita", "Gunawan", "Susilo", "Hidayat"]


def init_file():
    """Membuat file CSV contoh (60 mahasiswa, ~350 record nilai)."""
    import os
    if not os.path.exists(FILE_MHS):
        n = 60
        nama_set = set()
        while len(nama_set) < n:
            nama_set.add(f"{np.random.choice(NAMA_DEPAN)} "
                         f"{np.random.choice(NAMA_BELAKANG)}")
        df_mhs = pd.DataFrame({
            "NIM": [f"22{i:03d}" for i in range(1, n + 1)],
            "Nama": sorted(nama_set),
            "Prodi": np.random.choice(PRODI_LIST, n,
                                      p=[0.45, 0.30, 0.25]),
        })
        df_mhs.to_csv(FILE_MHS, index=False)
        print(f"[info] File contoh '{FILE_MHS}' dibuat ({n} mahasiswa).")

    if not os.path.exists(FILE_NILAI):
        baris = []
        kode_mk = ["IF101", "IF102", "IF103", "IF104", "IF105", "IF106"]
        for nim in [f"22{i:03d}" for i in range(1, 61)]:
            for mk in np.random.choice(kode_mk, np.random.randint(4, 7)):
                # Nilai 55-100, cenderung tinggi (distribusi condong kiri)
                nilai = int(np.clip(np.random.normal(80, 9), 55, 100))
                baris.append({"NIM": nim, "Kode_MK": mk, "Nilai": nilai})
        df_nilai = pd.DataFrame(baris)
        # Tanam 1 record dengan NIM ghost (tidak ada di data mahasiswa)
        df_nilai.loc[len(df_nilai)] = {"NIM": "99999",
                                       "Kode_MK": "IF101", "Nilai": 60}
        df_nilai.to_csv(FILE_NILAI, index=False)
        print(f"[info] File contoh '{FILE_NILAI}' dibuat "
              f"({len(df_nilai)} record).")


def baca_dan_merge():
    """Membaca kedua CSV, membersihkan, lalu merge berdasarkan NIM."""
    try:
        df_mhs = pd.read_csv(FILE_MHS, dtype={"NIM": str})
        df_nilai = pd.read_csv(FILE_NILAI, dtype={"NIM": str})
    except FileNotFoundError as e:
        print(f"[error] File tidak ditemukan: {e}")
        return None

    # Cleaning ringan sebelum merge
    n_dup = df_nilai.duplicated(subset=["NIM", "Kode_MK"]).sum()
    df_nilai = df_nilai.drop_duplicates(subset=["NIM", "Kode_MK"])
    df_nilai["Nilai"] = pd.to_numeric(df_nilai["Nilai"], errors="coerce")
    n_invalid = df_nilai["Nilai"].isna().sum()
    df_nilai = df_nilai.dropna(subset=["Nilai"])
    df_nilai = df_nilai[(df_nilai["Nilai"] >= 0) & (df_nilai["Nilai"] <= 100)]
    print(f"[info] Cleaning nilai: {n_dup} duplikat (NIM+Kode_MK) dihapus, "
          f"{n_invalid} nilai invalid dihapus.")

    # LEFT merge: seluruh mahasiswa tetap tampil walau tidak punya nilai
    # (memudahkan deteksi mahasiswa tanpa nilai -> NaN)
    df = pd.merge(df_mhs, df_nilai, on="NIM", how="left")

    # Rekonsiliasi: nilai dengan NIM yang tidak ada di master mahasiswa
    ghost = df_nilai[~df_nilai["NIM"].isin(df_mhs["NIM"])]
    if len(ghost):
        print(f"[warning] {len(ghost)} record nilai tidak punya data "
              f"mahasiswa (NIM: {ghost['NIM'].unique()}) -> tidak ikut dihitung.")
    return df


def hitung_ipk(df):
    """
    Menghitung IPK per mahasiswa dengan bobot sama:
    IPK = rata-rata sederhana semua nilai MK / 25  (skala nilai 0-100 -> 0-4).
    """
    ipk = (
        df.groupby(["NIM", "Nama", "Prodi"], as_index=False)
          .agg(
              Rata_Nilai=("Nilai", "mean"),
              Jumlah_MK=("Nilai", "count"),
          )
    )
    ipk["IPK"] = (ipk["Rata_Nilai"] / 25).round(2)
    # Mahasiswa tanpa satu pun nilai (Rata_Nilai NaN) dikeluarkan dari ranking
    ipk = ipk.dropna(subset=["IPK"])
    return ipk


def tampilkan_hasil(ipk):
    """Menampilkan statistik dan top-10 mahasiswa."""
    print("\n" + "=" * 62)
    print("  STATISTIK IPK MAHASISWA")
    print("=" * 62)
    print(ipk["IPK"].describe().round(3).to_string())

    print("\n" + "=" * 62)
    print("  TOP-10 MAHASISWA BERDASARKAN IPK")
    print("=" * 62)
    top10 = ipk.nlargest(10, "IPK")[
        ["NIM", "Nama", "Prodi", "Jumlah_MK", "Rata_Nilai", "IPK"]
    ].reset_index(drop=True)
    top10.index += 1
    top10["Rata_Nilai"] = top10["Rata_Nilai"].round(2)
    print(top10.to_string())

    print("\n  Rata-rata IPK per prodi:")
    print(ipk.groupby("Prodi")["IPK"].agg(["mean", "median", "count"])
             .round(3).to_string())
    return top10


def visualisasi(ipk):
    """Visualisasi distribusi IPK per prodi (Seaborn)."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

    # Box plot: ringkasan kuartil IPK per prodi
    sns.boxplot(data=ipk, x="Prodi", y="IPK", hue="Prodi",
                palette="Set2", legend=False, ax=axes[0])
    axes[0].set_title("Distribusi IPK per Prodi (Box Plot)",
                      fontweight="bold", fontsize=13)
    axes[0].set_xlabel("Program Studi")
    axes[0].set_ylabel("IPK (skala 0-4)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].axhline(3.5, color="red", linestyle="--", alpha=0.6)
    axes[0].text(0.02, 3.53, "Batas Cum Laude (3.5)", transform=axes[0].get_yaxis_transform(),
                 color="red", fontsize=9)

    # Violin plot: bentuk distribusi IPK per prodi
    sns.violinplot(data=ipk, x="Prodi", y="IPK", hue="Prodi",
                   palette="Set2", legend=False, inner="box", ax=axes[1])
    axes[1].set_title("Distribusi IPK per Prodi (Violin Plot)",
                      fontweight="bold", fontsize=13)
    axes[1].set_xlabel("Program Studi")
    axes[1].set_ylabel("IPK (skala 0-4)")
    axes[1].tick_params(axis="x", rotation=15)

    fig.suptitle("Analisis IPK Mahasiswa — Seaborn",
                 fontsize=15, fontweight="bold")
    fig.savefig("distribusi_ipk_prodi.png", dpi=150)
    print("\n[info] Visualisasi disimpan ke 'distribusi_ipk_prodi.png'")


def main():
    init_file()
    df = baca_dan_merge()
    if df is None:
        return
    ipk = hitung_ipk(df)
    tampilkan_hasil(ipk)
    visualisasi(ipk)


if __name__ == "__main__":
    main()
