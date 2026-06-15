import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(
    "dataset_kemiskinan.csv",
    sep=";"
)

print("Jumlah data :", len(df))
print("\nKolom dataset:")
print(df.columns.tolist())

# =====================================================
# UBAH FORMAT ANGKA
# =====================================================

kolom_numerik = [
    'Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)',
    'Rata-rata Lama Sekolah Penduduk 15+ (Tahun)',
    'Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)',
    'Indeks Pembangunan Manusia',
    'Umur Harapan Hidup (Tahun)',
    'Persentase rumah tangga yang memiliki akses terhadap sanitasi layak',
    'Persentase rumah tangga yang memiliki akses terhadap air minum layak',
    'Tingkat Pengangguran Terbuka'
]

for col in kolom_numerik:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(",", ".", regex=False)
    )

    df[col] = pd.to_numeric(df[col], errors="coerce")

# =====================================================
# HAPUS DATA KOSONG
# =====================================================

df = df.dropna()

print("\nJumlah data setelah cleaning:", len(df))

# =====================================================
# FITUR (X)
# =====================================================

X = df[[
    'Rata-rata Lama Sekolah Penduduk 15+ (Tahun)',
    'Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)',
    'Indeks Pembangunan Manusia',
    'Umur Harapan Hidup (Tahun)',
    'Persentase rumah tangga yang memiliki akses terhadap sanitasi layak',
    'Persentase rumah tangga yang memiliki akses terhadap air minum layak',
    'Tingkat Pengangguran Terbuka'
]]

# =====================================================
# TARGET (Y)
# =====================================================

y = df[
    'Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)'
]

# =====================================================
# SPLIT DATA
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# MODEL RANDOM FOREST
# =====================================================

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# =====================================================
# PREDIKSI
# =====================================================

prediksi = model.predict(X_test)

# =====================================================
# EVALUASI
# =====================================================

mae = mean_absolute_error(y_test, prediksi)
rmse = mean_squared_error(y_test, prediksi) ** 0.5
r2 = r2_score(y_test, prediksi)

print("\n===== HASIL EVALUASI =====")
print("MAE  =", round(mae, 3))
print("RMSE =", round(rmse, 3))
print("R²   =", round(r2, 3))

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

print("\n===== FEATURE IMPORTANCE =====")

importance = pd.DataFrame({
    "Fitur": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)

# =====================================================
# SIMPAN MODEL
# =====================================================

joblib.dump(model, "model_kemiskinan.pkl")

print("\nModel berhasil disimpan!")
print("File: model_kemiskinan.pkl")