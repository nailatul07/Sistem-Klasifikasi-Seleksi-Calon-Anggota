# Sistem Klasifikasi Seleksi Calon Anggota FPCI UNEJ

Tugas PBL mata kuliah SPK (D4 TRPL, Politeknik Negeri Banyuwangi).
Kelompok 3 (NEXUS): Arzu Ridho Maulana, Avingka Aulia, Atmaja Eka Prasetya,
Martha Dwi Destya, Siti Nailatul Istiqomah.

Aplikasi ini melanjutkan project website organisasi FPCI UNEJ (Laravel). Modul
pendaftaran di website itu menyimpan status pendaftar (menunggu / diterima / ditolak).
Di sini, status tersebut diprediksi dengan klasifikasi supaya pengurus punya saran
saat menyeleksi.

## Isi folder
| File | Fungsi |
|---|---|
| `buat_data.py` | membuat data pendaftar simulasi (`data_pendaftar.csv`) |
| `latih_model.py` | training, evaluasi, dan menyimpan model ke `model.pkl` |
| `app.py` | aplikasi web Streamlit |
| `requirements.txt` | daftar library |

## Menjalankan di komputer sendiri
```
pip install -r requirements.txt
python buat_data.py
python latih_model.py
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Upload folder ini ke repository GitHub (publik).
2. Buka https://share.streamlit.io, login dengan GitHub, pilih "Create app".
3. Pilih repository, branch `main`, dan file utama `app.py`, lalu Deploy.
4. Salin link aplikasinya ke laporan.

Catatan: data yang dipakai adalah data simulasi karena data pendaftar asli berisi data pribadi.
