# latih_model.py
# Tahap training + testing + simpan model (materi Klasifikasi, Evaluasi, Deployment)
# Dijalankan sekali:  python latih_model.py

import pickle
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

FITUR = ["ipk", "tes_tulis", "wawancara", "pengalaman_org", "berkas_lengkap"]
TARGET = "status"
KELAS_POSITIF = "Diterima"


def muat_data(path="data_pendaftar.csv"):
    return pd.read_csv(path)


def bagi_data(df):
    # 80% training, 20% testing, tidak ada data yang beririsan.
    # stratify supaya proporsi diterima/ditolak di kedua bagian sama.
    return train_test_split(df[FITUR], df[TARGET], test_size=0.2,
                            random_state=42, stratify=df[TARGET])


def hitung_metrik(tp, fn, fp, tn):
    # Rumus manual dari materi evaluasi (dipakai di app dan dicek dengan sklearn)
    total = tp + fn + fp + tn
    akurasi = (tp + tn) / total
    presisi = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    spesifisitas = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * presisi * recall / (presisi + recall) if (presisi + recall) > 0 else 0
    return {
        "Akurasi": akurasi,
        "Error rate": 1 - akurasi,
        "Presisi": presisi,
        "Recall": recall,
        "Spesifisitas": spesifisitas,
        "F1-score": f1,
    }


def ambil_tp_fn_fp_tn(y_asli, y_prediksi):
    # urutan label [Diterima, Ditolak] -> Diterima dianggap positif
    cm = confusion_matrix(y_asli, y_prediksi, labels=[KELAS_POSITIF, "Ditolak"])
    tp, fn = cm[0]
    fp, tn = cm[1]
    return int(tp), int(fn), int(fp), int(tn)


def buat_knn(k=5, metrik="euclidean"):
    # KNN memakai jarak, jadi fitur harus diseragamkan skalanya dulu
    # (IPK 0-4 vs nilai tes 0-100 kalau tidak distandarkan, IPK jadi tidak berpengaruh)
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, metric=metrik))


def cari_k_terbaik(X_train, y_train, rentang=range(1, 16)):
    # k dipilih dari data training saja (cross validation), bukan dari data testing
    hasil = {}
    for k in rentang:
        skor = cross_val_score(buat_knn(k), X_train, y_train, cv=5, scoring="f1_macro")
        hasil[k] = skor.mean()
    k_terbaik = max(hasil, key=hasil.get)
    return k_terbaik, hasil


def buat_kandidat(k):
    # tiga algoritma dari materi klasifikasi yang kami coba
    return {
        f"KNN (k={k})": buat_knn(k),
        "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }


def pilih_model_terbaik(X_train, y_train, k):
    # model dipilih berdasarkan F1-score (cross validation) di data training.
    # Data testing tidak dipakai untuk memilih, supaya hasil ujinya tetap jujur.
    f1_diterima = make_scorer(f1_score, pos_label=KELAS_POSITIF)
    skor = {}
    for nama, m in buat_kandidat(k).items():
        skor[nama] = cross_val_score(m, X_train, y_train, cv=5, scoring=f1_diterima).mean()
    nama_terbaik = max(skor, key=skor.get)
    return nama_terbaik, skor


def latih(df):
    """Latih semua kandidat, pilih yang terbaik. Kembalikan (model, nama, X_test, y_test)."""
    X_train, X_test, y_train, y_test = bagi_data(df)
    k, _ = cari_k_terbaik(X_train, y_train)
    nama, _ = pilih_model_terbaik(X_train, y_train, k)
    model = buat_kandidat(k)[nama]
    model.fit(X_train, y_train)
    return model, nama, X_test, y_test


def simpan_model(model, nama_file="model.pkl"):
    with open(nama_file, "wb") as f:
        pickle.dump(model, f)


def muat_model(nama_file="model.pkl"):
    with open(nama_file, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    df = muat_data()
    X_train, X_test, y_train, y_test = bagi_data(df)
    print("Data training:", len(X_train), "| Data testing:", len(X_test))

    k, hasil_k = cari_k_terbaik(X_train, y_train)
    print("\nF1 macro (cross validation) tiap k untuk KNN:")
    for kk, s_ in hasil_k.items():
        print(f"  k={kk:2d} -> {s_:.3f}")
    print("k terbaik:", k)

    nama_terbaik, skor_cv = pilih_model_terbaik(X_train, y_train, k)
    print("\nF1 (cross validation, data training):")
    for nama, nilai in skor_cv.items():
        print(f"  {nama:15s} {nilai:.3f}")
    print("Model terpilih:", nama_terbaik)

    print("\nHasil semua kandidat pada data testing:")
    for nama, m in buat_kandidat(k).items():
        m.fit(X_train, y_train)
        pred = m.predict(X_test)
        print(f"  {nama:15s} akurasi={accuracy_score(y_test, pred):.3f} "
              f"presisi={precision_score(y_test, pred, pos_label=KELAS_POSITIF):.3f} "
              f"recall={recall_score(y_test, pred, pos_label=KELAS_POSITIF):.3f} "
              f"f1={f1_score(y_test, pred, pos_label=KELAS_POSITIF):.3f}")

    model, nama, X_test, y_test = latih(df)
    pred = model.predict(X_test)
    tp, fn, fp, tn = ambil_tp_fn_fp_tn(y_test, pred)
    print("\nConfusion matrix", nama, "-> TP", tp, "FN", fn, "FP", fp, "TN", tn)
    for n_, nilai in hitung_metrik(tp, fn, fp, tn).items():
        print(f"  {n_:13s}: {nilai:.3f}")
    # cek rumus manual vs sklearn
    print("  (cek sklearn) akurasi:", round(accuracy_score(y_test, pred), 3),
          "f1:", round(f1_score(y_test, pred, pos_label=KELAS_POSITIF), 3))

    simpan_model(model)
    print("\nModel disimpan ke model.pkl")
