"""
Soal Praktik 1 — Simulasi Distribusi Nilai Ujian (NumPy + Histogram)
=====================================================================
Mensimulasikan 10.000 nilai ujian dengan distribusi normal
(mean=75, std=10) menggunakan NumPy, menghitung persentase mahasiswa
per kategori nilai:
    A (>85) | B (70-85] | C (55-70] | D (<=55)
kemudian memvisualisasikan distribusi dengan histogram Matplotlib.
"""

import matplotlib
matplotlib.use("Agg")          # backend non-interaktif: grafik disimpan ke file
import matplotlib.pyplot as plt
import numpy as np

N_SIMULASI = 10_000
MEAN, STD = 75, 10
FILE_PNG = "histogram_nilai.png"

np.random.seed(42)             # reproduksibilitas: hasil simulasi tetap sama


def simulasi_nilai(n, mean, std):
    """Mensimulasikan n nilai ujian berdistribusi normal, dibatasi 0-100."""
    nilai = np.random.normal(loc=mean, scale=std, size=n)
    # Nilai ujian secara fisik dibatasi 0-100 (np.clip = operasi vektor)
    return np.clip(nilai, 0, 100)


def hitung_persentase(nilai):
    """
    Menghitung persentase mahasiswa per kategori nilai menggunakan
    operasi vektor np.select (tanpa loop Python).
    Kategori non-overlap: A > 85; B 70<x<=85; C 55<x<=70; D <= 55.
    """
    kategori = np.select(
        condlist=[nilai > 85, nilai > 70, nilai > 55],
        choicelist=["A", "B", "C"],
        default="D",
    )
    n = len(nilai)
    hasil = {}
    for k in ["A", "B", "C", "D"]:
        jumlah = int((kategori == k).sum())          # boolean indexing (vektor)
        hasil[k] = {"jumlah": jumlah, "persen": jumlah / n * 100}
    return hasil


def tampilkan_statistik(nilai, hasil):
    """Menampilkan statistik simulasi dan distribusi kategori."""
    print("=" * 58)
    print("  SIMULASI 10.000 NILAI UJIAN (NORMAL: mean=75, std=10)")
    print("=" * 58)
    print(f"  Jumlah sampel   : {len(nilai)}")
    print(f"  Rata-rata       : {nilai.mean():.2f}")
    print(f"  Std deviasi     : {nilai.std():.2f}")
    print(f"  Min / Maks      : {nilai.min():.2f} / {nilai.max():.2f}")
    print("-" * 58)
    print(f"  {'Kategori':<10}{'Rentang':<14}{'Jumlah':>10}{'Persen':>12}")
    print("-" * 58)
    rentang = {"A": "> 85", "B": "70 - 85", "C": "55 - 70", "D": "<= 55"}
    total = 0
    for k in ["A", "B", "C", "D"]:
        h = hasil[k]
        total += h["jumlah"]
        print(f"  {k:<10}{rentang[k]:<14}{h['jumlah']:>10}{h['persen']:>11.2f}%")
    print("-" * 58)
    print(f"  {'TOTAL':<10}{'':<14}{total:>10}{'100.00%':>12}")
    print("=" * 58)


def buat_histogram(nilai, hasil):
    """Membuat histogram distribusi nilai + garis batas kategori."""
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)

    ax.hist(nilai, bins=40, color="#1B6B7A", edgecolor="white", alpha=0.9)

    # Garis vertikal batas kategori
    batas = [(55, "C|D", "#F44336"), (70, "B|C", "#FF9800"), (85, "A|B", "#4CAF50")]
    for x, label, warna in batas:
        ax.axvline(x, color=warna, linestyle="--", linewidth=1.5, alpha=0.8)
        ax.text(x, ax.get_ylim()[1] * 0.95, f" {label}",
                color=warna, fontsize=10, fontweight="bold", ha="right")

    # Anotasi persentase di bagian atas
    info = "  ".join(
        f"{k}: {hasil[k]['persen']:.1f}%" for k in ["A", "B", "C", "D"]
    )
    ax.set_title(f"Distribusi 10.000 Nilai Ujian (mean=75, std=10)\n{info}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Nilai Ujian", fontsize=12)
    ax.set_ylabel("Frekuensi", fontsize=12)
    ax.grid(True, alpha=0.3)

    fig.savefig(FILE_PNG, dpi=150)
    print(f"[info] Histogram disimpan ke '{FILE_PNG}'")


def main():
    nilai = simulasi_nilai(N_SIMULASI, MEAN, STD)
    hasil = hitung_persentase(nilai)
    tampilkan_statistik(nilai, hasil)
    buat_histogram(nilai, hasil)


if __name__ == "__main__":
    main()
