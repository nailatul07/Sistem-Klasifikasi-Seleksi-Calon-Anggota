# buat_data.py
# Membuat data pendaftar simulasi untuk studi kasus seleksi anggota FPCI UNEJ.
#
# Kenapa disimulasikan? Data pendaftar asli ada di database MySQL (tabel
# `pendaftaran`) dan berisi data pribadi (nama, NIM, email), jadi tidak kami
# bagikan. Kolom-kolomnya kami sesuaikan dengan form pendaftaran di project
# Laravel kami (divisi pilihan, berkas, status diterima/ditolak).

import numpy as np
import pandas as pd

np.random.seed(42)
jumlah = 300

divisi_list = ["Hubungan Eksternal", "Riset dan Kajian", "Media Kreatif",
               "Acara dan Diplomasi", "Sumber Daya Manusia"]

ipk = np.round(np.random.normal(3.35, 0.30, jumlah).clip(2.5, 4.0), 2)
tes_tulis = np.round(np.random.normal(68, 13, jumlah).clip(20, 100))
wawancara = np.round(np.random.normal(70, 12, jumlah).clip(25, 100))
pengalaman = np.random.choice([0, 1, 2, 3, 4], jumlah, p=[0.30, 0.30, 0.20, 0.12, 0.08])
berkas = np.random.choice([1, 2, 3], jumlah, p=[0.08, 0.17, 0.75])  # dari 3 jenis berkas
divisi = np.random.choice(divisi_list, jumlah)

# Skor "kelayakan" dibuat dari gabungan atribut + sedikit acak,
# supaya hasilnya tidak terlalu sempurna (seperti keputusan panitia sungguhan).
skor = (
    0.30 * (ipk - 2.5) / 1.5 +
    0.25 * (tes_tulis / 100) +
    0.30 * (wawancara / 100) +
    0.08 * (pengalaman / 4) +
    0.07 * (berkas / 3) +
    np.random.normal(0, 0.05, jumlah)
)
batas = np.percentile(skor, 62)   # sekitar 38% pendaftar diterima (kuota terbatas)
status = np.where(skor >= batas, "Diterima", "Ditolak")

df = pd.DataFrame({
    "ipk": ipk,
    "tes_tulis": tes_tulis,
    "wawancara": wawancara,
    "pengalaman_org": pengalaman,
    "berkas_lengkap": berkas,
    "divisi": divisi,
    "status": status,
})
df.insert(0, "id_pendaftar", [f"P{i+1:03d}" for i in range(jumlah)])
df.to_csv("data_pendaftar.csv", index=False)

print(df.head())
print(df["status"].value_counts())
