"""
Soal Praktik 5 — Analisis Time-Series Transaksi Harian
========================================================
Membaca data transaksi harian (Tanggal, Jumlah_Transaksi, Total_Nilai),
melakukan:
  1. Resampling ke frekuensi mingguan dan bulanan
  2. Menghitung moving average 7-hari
  3. Memvisualisasikan tren dengan line plot beserta confidence interval
"""

import matplotlib
matplotlib.use("Agg")          # backend non-interaktif: grafik disimpan ke file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FILE_CSV = "transaksi_harian.csv"
FILE_PNG = "tren_transaksi.png"

np.random.seed(42)


def init_file():
    """Membuat file CSV contoh: 180 hari transaksi (tren naik + pola mingguan)."""
    import os
    if os.path.exists(FILE_CSV):
        return
    tanggal = pd.date_range("2025-01-01", periods=180, freq="D")

    # Komponen data sintetis: tren naik + musiman mingguan + noise
    t = np.arange(180)
    tren = 150 + t * 0.6                          # tren naik perlahan
    musiman = 30 * np.sin(2 * np.pi * t / 7)      # pola mingguan (weekend naik)
    weekend_boost = np.where(tanggal.day_of_week >= 5, 25, 0)
    jumlah = np.clip(tren + musiman + weekend_boost
                     + np.random.normal(0, 15, 180), 40, None)
    total_nilai = jumlah * np.random.normal(120_000, 15_000, 180)

    df = pd.DataFrame({
        "Tanggal": tanggal.strftime("%Y-%m-%d"),
        "Jumlah_Transaksi": jumlah.round(0).astype(int),
        "Total_Nilai": total_nilai.round(0).astype(int),
    })
    # Tanam beberapa missing values untuk demo cleaning time-series
    df.loc[df.sample(5, random_state=7).index, "Total_Nilai"] = np.nan
    df.to_csv(FILE_CSV, index=False)
    print(f"[info] File contoh '{FILE_CSV}' dibuat "
          f"({len(df)} hari: 2025-01-01 s.d. 2025-06-29).")


def muat_dan_bersihkan():
    """Membaca CSV, konversi tanggal ke DatetimeIndex, tangani missing."""
    try:
        df = pd.read_csv(FILE_CSV, parse_dates=["Tanggal"])
    except FileNotFoundError:
        print(f"[error] File '{FILE_CSV}' tidak ditemukan.")
        return None
    except pd.errors.ParserError as e:
        print(f"[error] Format CSV tidak valid: {e}")
        return None

    n_missing = df["Total_Nilai"].isna().sum()
    if n_missing:
        # Time-series: interpolasi linear lebih tepat daripada mean statis
        df["Total_Nilai"] = df["Total_Nilai"].interpolate(method="linear")
        print(f"[info] {n_missing} missing Total_Nilai diinterpolasi linear.")
    df = df.drop_duplicates(subset=["Tanggal"]).sort_values("Tanggal")

    # DatetimeIndex wajib untuk resampling
    df = df.set_index("Tanggal").asfreq("D")
    df["Jumlah_Transaksi"] = df["Jumlah_Transaksi"].interpolate(method="linear")
    df["Total_Nilai"] = df["Total_Nilai"].interpolate(method="linear")
    print(f"[info] Data siap: {len(df)} hari "
          f"({df.index.min().date()} s.d. {df.index.max().date()}).")
    return df


def resampling(df):
    """Resampling mingguan dan bulanan (rata-rata & total)."""
    mingguan = df.resample("W")["Total_Nilai"].sum() / 1e6
    bulanan = df.resample("ME")["Total_Nilai"].sum() / 1e6

    print("\n--- Resampling Total_Nilai (Juta Rp) ---")
    ringkas = pd.DataFrame({
        "Mingguan (total)": mingguan.round(2).head(6),
    })
    print(ringkas.to_string())
    print(f"  ... (total {len(mingguan)} minggu)")
    print(f"\nBulanan (total):\n{bulanan.round(2).to_string()}")
    return mingguan, bulanan


def moving_average(df):
    """
    Moving average 7-hari beserta confidence interval 95%.
    CI = rata-rata bergerak ± 1.96 * std bergerak / sqrt(7)
    """
    kolom = "Total_Nilai"
    df = df.copy()
    df["MA7"] = df[kolom].rolling(window=7, min_periods=5).mean()
    rolling_std = df[kolom].rolling(window=7, min_periods=5).std()
    df["MA7_CI_bawah"] = df["MA7"] - 1.96 * rolling_std / np.sqrt(7)
    df["MA7_CI_atas"] = df["MA7"] + 1.96 * rolling_std / np.sqrt(7)
    print("\n--- Moving Average 7-Hari (Juta Rp) ---")
    print(df[kolom].rolling(7).mean().dropna().head(8).div(1e6).round(3)
          .to_string())
    return df


def visualisasi_tren(df, bulanan):
    """Line plot tren harian + MA7 + CI band + inset tren bulanan."""
    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 9), constrained_layout=True,
        gridspec_kw={"height_ratios": [3, 1.2]},
    )

    # Panel utama: nilai harian, MA7, dan confidence interval 95%
    ax1.plot(df.index, df["Total_Nilai"] / 1e6, color="#B0BEC5",
             linewidth=0.9, alpha=0.8, label="Harian (aktual)")
    ax1.fill_between(df.index, df["MA7_CI_bawah"] / 1e6,
                     df["MA7_CI_atas"] / 1e6, color="#37DCF2",
                     alpha=0.25, label="CI 95% dari MA7")
    ax1.plot(df.index, df["MA7"] / 1e6, color="#1B6B7A", linewidth=2.4,
             label="Moving Average 7 hari")
    ax1.set_title("Tren Transaksi Harian — Moving Average 7 Hari & "
                  "Confidence Interval 95%", fontweight="bold", fontsize=13)
    ax1.set_xlabel("Tanggal")
    ax1.set_ylabel("Total Nilai (Juta Rp)")
    ax1.legend(loc="upper left", fontsize=10, frameon=True)

    # Panel bawah: tren bulanan hasil resampling
    bulanan.index = bulanan.index.strftime("%b %Y")
    ax2.bar(bulanan.index, bulanan.values, color="#FF9800", width=0.5)
    ax2.set_title("Total Nilai Transaksi per Bulan (Resampling Bulanan)",
                  fontweight="bold", fontsize=12)
    ax2.set_ylabel("Juta Rp")

    fig.savefig(FILE_PNG, dpi=150)
    print(f"\n[info] Visualisasi tren disimpan ke '{FILE_PNG}'")


def main():
    init_file()
    df = muat_dan_bersihkan()
    if df is None:
        return
    resampling(df)
    df = moving_average(df)
    visualisasi_tren(df, df.resample("ME")["Total_Nilai"].sum() / 1e6)


if __name__ == "__main__":
    main()
