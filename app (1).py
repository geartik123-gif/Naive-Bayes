import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB

# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Prediksi Ketepatan Waktu Mahasiswa",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Prediksi Ketepatan Waktu Mahasiswa")
st.write(
    "Aplikasi klasifikasi status ketepatan waktu mahasiswa "
    "menggunakan metode **Categorical Naive Bayes**."
)

# =========================================================
# 2. DATA TRAINING
# =========================================================
data = {
    "Cuaca": [
        "Cerah", "Hujan", "Cerah", "Hujan", "Hujan", "Cerah",
        "Hujan", "Cerah", "Hujan", "Cerah", "Cerah", "Hujan"
    ],
    "Jarak": [
        "Dekat", "Dekat", "Jauh", "Jauh", "Dekat", "Dekat",
        "Jauh", "Jauh", "Dekat", "Dekat", "Jauh", "Jauh"
    ],
    "Bangun": [
        "Pagi", "Pagi", "Pagi", "Siang", "Siang", "Pagi",
        "Pagi", "Siang", "Pagi", "Siang", "Pagi", "Siang"
    ],
    "Transport": [
        "Jalan Kaki", "Motor", "Motor", "Angkot", "Motor", "Motor",
        "Angkot", "Motor", "Angkot", "Jalan Kaki", "Angkot", "Jalan Kaki"
    ],
    "Status": [
        "Tepat Waktu", "Tepat Waktu", "Tepat Waktu", "Telat",
        "Telat", "Tepat Waktu", "Tepat Waktu", "Telat",
        "Tepat Waktu", "Tepat Waktu", "Telat", "Telat"
    ]
}

df = pd.DataFrame(data)

fitur_cols = ["Cuaca", "Jarak", "Bangun", "Transport"]
target_col = "Status"

# =========================================================
# 3. MEMBANGUN MODEL NAIVE BAYES
# =========================================================
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(df[fitur_cols]).astype(int)

# CategoricalNB dirancang untuk fitur kategorikal yang sudah dikodekan.
model = CategoricalNB(alpha=1)
model.fit(X_encoded, df[target_col])

# =========================================================
# 4. SIDEBAR
# =========================================================
st.sidebar.header("Navigasi")
menu = st.sidebar.radio(
    "Pilih halaman:",
    ["Dashboard", "Data Training", "Tabel Frekuensi", "Prediksi Naive Bayes"]
)

# =========================================================
# 5. DASHBOARD
# =========================================================
if menu == "Dashboard":
    st.header("Dashboard Data Mahasiswa")

    total = len(df)
    tepat = (df["Status"] == "Tepat Waktu").sum()
    telat = (df["Status"] == "Telat").sum()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Mahasiswa", total)
    col2.metric("Tepat Waktu", tepat)
    col3.metric("Telat", telat)

    st.subheader("Distribusi Status Mahasiswa")
    status_count = df["Status"].value_counts().reindex(
        ["Tepat Waktu", "Telat"], fill_value=0
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    status_count.plot(kind="bar", ax=ax)
    ax.set_xlabel("Status")
    ax.set_ylabel("Jumlah Mahasiswa")
    ax.set_title("Jumlah Mahasiswa Berdasarkan Status")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Dataset terdiri dari 12 mahasiswa, dengan 7 mahasiswa tepat waktu "
        "dan 5 mahasiswa terlambat."
    )

# =========================================================
# 6. DATA TRAINING
# =========================================================
elif menu == "Data Training":
    st.header("Data Training")
    st.write("Dataset yang digunakan untuk melatih model Naive Bayes.")
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Informasi Dataset")
    col1, col2 = st.columns(2)
    col1.write(f"Jumlah data: **{len(df)}**")
    col2.write(f"Jumlah fitur: **{len(fitur_cols)}**")

# =========================================================
# 7. TABEL FREKUENSI
# =========================================================
elif menu == "Tabel Frekuensi":
    st.header("Tabel Frekuensi")
    st.write(
        "Tabel berikut menunjukkan jumlah mahasiswa Telat dan Tepat Waktu "
        "pada setiap kategori fitur."
    )

    ringkasan_frekuensi = []

    for fitur in fitur_cols:
        tabel = pd.crosstab(
            df[fitur],
            df[target_col],
            margins=True,
            margins_name="All"
        ).reset_index()

        tabel.insert(0, "Fitur", fitur)
        tabel = tabel.rename(columns={fitur: "Kategori"})
        ringkasan_frekuensi.append(tabel)

    hasil_frekuensi = pd.concat(ringkasan_frekuensi, ignore_index=True)
    hasil_frekuensi = hasil_frekuensi[
        ["Fitur", "Kategori", "Telat", "Tepat Waktu", "All"]
    ]

    st.dataframe(hasil_frekuensi, use_container_width=True, hide_index=True)

# =========================================================
# 8. PREDIKSI NAIVE BAYES
# =========================================================
elif menu == "Prediksi Naive Bayes":
    st.header("Prediksi Status Mahasiswa")
    st.write(
        "Masukkan karakteristik mahasiswa untuk mengetahui prediksi "
        "status ketepatan waktunya."
    )

    with st.form("form_prediksi"):
        col1, col2 = st.columns(2)

        with col1:
            cuaca = st.selectbox("Kondisi Cuaca", ["Cerah", "Hujan"])
            jarak = st.selectbox("Jarak Rumah", ["Dekat", "Jauh"])

        with col2:
            bangun = st.selectbox("Waktu Bangun", ["Pagi", "Siang"])
            transport = st.selectbox(
                "Transportasi",
                ["Angkot", "Jalan Kaki", "Motor"]
            )

        submitted = st.form_submit_button(
            "Prediksi Status",
            use_container_width=True
        )

    if submitted:
        data_input = pd.DataFrame(
            [[cuaca, jarak, bangun, transport]],
            columns=fitur_cols
        )

        input_encoded = encoder.transform(data_input).astype(int)
        prediksi = model.predict(input_encoded)[0]
        probabilitas = model.predict_proba(input_encoded)[0]

        st.subheader("Hasil Prediksi")

        if prediksi == "Tepat Waktu":
            st.success(f"Prediksi Status: **{prediksi}**")
        else:
            st.warning(f"Prediksi Status: **{prediksi}**")

        hasil_probabilitas = pd.DataFrame({
            "Status": model.classes_,
            "Probabilitas": probabilitas,
            "Persentase": [f"{nilai * 100:.2f}%" for nilai in probabilitas]
        })

        st.write("**Probabilitas setiap kelas:**")
        st.dataframe(
            hasil_probabilitas[["Status", "Persentase"]],
            use_container_width=True,
            hide_index=True
        )

        st.write("**Visualisasi probabilitas:**")
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.bar(
            model.classes_,
            probabilitas * 100
        )
        ax.set_xlabel("Status")
        ax.set_ylabel("Probabilitas (%)")
        ax.set_ylim(0, 100)
        ax.set_title("Probabilitas Prediksi Naive Bayes")
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Probabilitas dihitung oleh model Categorical Naive Bayes "
            "dengan Laplace smoothing (alpha=1)."
        )

# =========================================================
# 9. INFORMASI MODEL
# =========================================================
st.sidebar.divider()
st.sidebar.caption("Metode: Categorical Naive Bayes")
st.sidebar.caption("Laplace smoothing: alpha = 1")
st.sidebar.caption("Jumlah data training: 12 mahasiswa")
