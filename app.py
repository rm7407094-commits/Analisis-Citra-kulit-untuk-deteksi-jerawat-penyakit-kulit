
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="SKINCARE AI",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 SKINCARE AI")
st.subheader("Analisis Citra Kulit Berbasis Artificial Intelligence")

st.write(
    "Aplikasi untuk mengklasifikasikan gambar kulit "
    "menggunakan teknologi Machine Learning."
)

st.info(
    "Aplikasi ini merupakan demonstrasi edukasi, "
    "bukan alat diagnosis medis."
)

st.sidebar.title("Menu Utama")

menu = st.sidebar.radio(
    "Pilih Halaman",
    ["Beranda", "Analisis Kulit", "Tentang Aplikasi"]
)

if menu == "Beranda":
    st.header("Selamat Datang")
    st.write(
        "Gunakan aplikasi ini untuk mencoba "
        "klasifikasi citra kulit berbasis AI."
    )

elif menu == "Analisis Kulit":
    st.header("Upload Gambar Kulit")

    file = st.file_uploader(
        "Pilih gambar kulit",
        type=["jpg", "jpeg", "png"]
    )

    if file is not None:
        gambar = Image.open(file).convert("RGB")

        st.image(
            gambar,
            caption="Gambar yang diunggah",
            width=400
        )

        st.success("Gambar berhasil diunggah!")

        st.write(
            "Tahap berikutnya: gambar akan diproses "
            "menggunakan model AI."
        )

elif menu == "Tentang Aplikasi":
    st.header("Tentang SKINCARE AI")

    st.write("""
    SKINCARE AI merupakan aplikasi proyek akhir
    Pemrograman Visual II.

    Teknologi:
    - Python
    - Streamlit
    - TensorFlow
    - MobileNetV2
    - Computer Vision
    """)
