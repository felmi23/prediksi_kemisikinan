import streamlit as st
import pandas as pd
import joblib
import altair as alt

# ==================================================
# CONFIG
# ==================================================

st.set_page_config(
    page_title="Dashboard Prediksi Kemiskinan Indonesia",
    page_icon="📊",
    layout="wide"
)




# ==================================================
# LOAD DATA
# ==================================================


df = pd.read_csv(
    "dataset_kemiskinan.csv",
    sep=";"
)

TARGET = "Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)"
PROVINSI = "Provinsi"
WILAYAH = "Kabupaten/Kota"

# ==================================================
# KONVERSI NUMERIK
# ==================================================

kolom_numerik = [
    TARGET,
    "Rata-rata Lama Sekolah Penduduk 15+ (Tahun)",
    "Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)",
    "Indeks Pembangunan Manusia",
    "Umur Harapan Hidup (Tahun)",
    "Persentase rumah tangga yang memiliki akses terhadap sanitasi layak",
    "Persentase rumah tangga yang memiliki akses terhadap air minum layak",
    "Tingkat Pengangguran Terbuka"
]

for col in kolom_numerik:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(",", ".", regex=False)
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna()

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="card">
    <h4>Jumlah Daerah</h4>
    <h2>{len(df)}</h2>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="card">
    <h4>Rata-rata Kemiskinan</h4>
    <h2>{df[TARGET].mean():.2f}%</h2>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="card">
    <h4>Tertinggi</h4>
    <h2>{df[TARGET].max():.2f}%</h2>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="card">
    <h4>Terendah</h4>
    <h2>{df[TARGET].min():.2f}%</h2>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# LOAD MODEL
# ==================================================

try:
    model = joblib.load("model_kemiskinan.pkl")
except:
    st.error("File model_kemiskinan.pkl tidak ditemukan.")
    st.stop()

# ==================================================
# SIDEBAR
# ==================================================

menu = st.sidebar.radio(
    "Menu",
    [
        "Dashboard",
        "Prediksi Daerah",
        "Analisis Faktor",
        "Tentang Sistem"
    ]
)

# ==================================================
# DASHBOARD
# ==================================================

if menu == "Dashboard":

    st.title("📊 Dashboard Prediksi Kemiskinan Indonesia")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Jumlah Daerah",
        len(df)
    )

    col2.metric(
        "Rata-rata Kemiskinan",
        f"{df[TARGET].mean():.2f}%"
    )

    col3.metric(
        "Tertinggi",
        f"{df[TARGET].max():.2f}%"
    )

    col4.metric(
        "Terendah",
        f"{df[TARGET].min():.2f}%"
    )

    st.subheader("Distribusi Tingkat Kemiskinan")

    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X(
            f"{TARGET}:Q",
            bin=alt.Bin(maxbins=30),
            title="Persentase Kemiskinan (%)"
        ),
        y=alt.Y(
            "count()",
            title="Jumlah Daerah"
        )
    )

    st.altair_chart(
        chart,
        use_container_width=True
    )



    st.subheader("Pencarian Daerah")

    keyword = st.text_input(
        "Cari Kabupaten/Kota"
    )

    if keyword:
        hasil_cari = df[
            df["Kabupaten/Kota"]
            .str.contains(
                keyword,
                case=False,
                na=False
            )
        ]

        st.dataframe(
            hasil_cari[
                [
                    "Provinsi",
                    "Kabupaten/Kota",
                    TARGET
                ]
            ]
        )

    st.subheader("Top 10 Daerah Paling Sejahtera")

    top10_sejahtera = (
        df.nsmallest(
            10,
            TARGET
        )[
            [
                "Provinsi",
                "Kabupaten/Kota",
                TARGET
            ]
        ]
    )

    st.dataframe(
        top10_sejahtera,
        use_container_width=True
    )

    st.subheader("Top 10 Daerah Termiskin")

    top10_miskin = (
        df.nlargest(
            10,
            TARGET
        )[
            [
                "Provinsi",
                "Kabupaten/Kota",
                TARGET
            ]
        ]
    )

    st.dataframe(
        top10_miskin,
        use_container_width=True
    )


# ==================================================
# PREDIKSI DAERAH
# ==================================================

elif menu == "Prediksi Daerah":

    st.title("🔍 Prediksi Tingkat Kemiskinan")

    provinsi = st.selectbox(
        "Pilih Provinsi",
        sorted(df[PROVINSI].unique())
    )

    df_prov = df[df[PROVINSI] == provinsi]

    kabupaten = st.selectbox(
        "Pilih Kabupaten/Kota",
        sorted(df_prov[WILAYAH].unique())
    )

    data = df_prov[
        df_prov[WILAYAH] == kabupaten
    ].iloc[0]

    st.subheader("Informasi Daerah")

    st.write(
        f"📚 Lama Sekolah : {data['Rata-rata Lama Sekolah Penduduk 15+ (Tahun)']:.2f} tahun"
    )

    st.write(
        f"💰 Pengeluaran Per Kapita : {data['Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)']:.2f}"
    )

    st.write(
        f"📈 IPM : {data['Indeks Pembangunan Manusia']:.2f}"
    )

    st.write(
        f"❤️ Umur Harapan Hidup : {data['Umur Harapan Hidup (Tahun)']:.2f} tahun"
    )

    st.write(
        f"🚽 Sanitasi Layak : {data['Persentase rumah tangga yang memiliki akses terhadap sanitasi layak']:.2f}%"
    )

    st.write(
        f"🚰 Air Bersih : {data['Persentase rumah tangga yang memiliki akses terhadap air minum layak']:.2f}%"
    )

    st.write(
        f"💼 Pengangguran : {data['Tingkat Pengangguran Terbuka']:.2f}%"
    )

    if st.button("Prediksi"):

        X_pred = pd.DataFrame([[
            data["Rata-rata Lama Sekolah Penduduk 15+ (Tahun)"],
            data["Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)"],
            data["Indeks Pembangunan Manusia"],
            data["Umur Harapan Hidup (Tahun)"],
            data["Persentase rumah tangga yang memiliki akses terhadap sanitasi layak"],
            data["Persentase rumah tangga yang memiliki akses terhadap air minum layak"],
            data["Tingkat Pengangguran Terbuka"]
        ]], columns=[
            "Rata-rata Lama Sekolah Penduduk 15+ (Tahun)",
            "Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)",
            "Indeks Pembangunan Manusia",
            "Umur Harapan Hidup (Tahun)",
            "Persentase rumah tangga yang memiliki akses terhadap sanitasi layak",
            "Persentase rumah tangga yang memiliki akses terhadap air minum layak",
            "Tingkat Pengangguran Terbuka"
        ])

        hasil = model.predict(X_pred)[0]

        st.success(
            f"Prediksi Tingkat Kemiskinan = {hasil:.2f}%"
        )

        if hasil < 5:
            st.success("Kategori: Rendah")
        elif hasil < 10:
            st.warning("Kategori: Sedang")
        else:
            st.error("Kategori: Tinggi")

# ==================================================
# ANALISIS FAKTOR
# ==================================================

elif menu == "Analisis Faktor":

    st.title("📈 Faktor yang Mempengaruhi Kemiskinan")

    importance = pd.DataFrame({
        "Faktor": [
            "Lama Sekolah",
            "Pengeluaran",
            "IPM",
            "Umur Harapan Hidup",
            "Sanitasi",
            "Air Bersih",
            "Pengangguran"
        ],
        "Nilai": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Nilai",
        ascending=False
    )

    chart = alt.Chart(
        importance
    ).mark_bar().encode(
        x="Nilai:Q",
        y=alt.Y(
            "Faktor:N",
            sort="-x"
        ),
        tooltip=["Faktor", "Nilai"]
    )

    st.altair_chart(
        chart,
        use_container_width=True
    )

    st.dataframe(importance)

# ==================================================
# TENTANG SISTEM
# ==================================================

elif menu == "Tentang Sistem":

    st.title("🤖 Human-Centered AI")

    st.markdown("""
### Tujuan Sistem
Memprediksi tingkat kemiskinan Kabupaten/Kota di Indonesia menggunakan Machine Learning.

### Algoritma
Random Forest Regressor

### Variabel Input
- Lama Sekolah
- Pengeluaran Per Kapita
- IPM
- Umur Harapan Hidup
- Sanitasi
- Air Bersih
- Pengangguran

### Output
Prediksi Persentase Penduduk Miskin

### Prinsip Human-Centered AI
✅ Mudah digunakan  
✅ Transparan  
✅ Informatif  
✅ Mendukung pengambilan keputusan
""")