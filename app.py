import io
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image, ImageOps
from sklearn.cluster import MiniBatchKMeans


# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="AI Skin Analyzer",
    page_icon="🔬",
    layout="wide"
)


# =========================================================
# FUNGSI UTILITAS
# =========================================================
def load_image(uploaded_file):
    """Baca citra, perbaiki orientasi EXIF, konversi RGB, resize jika besar."""
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((1280, 1280))
    return np.array(image)


def create_skin_mask(image_rgb):
    """Mask kulit kombinasi YCrCb + HSV + morfologi."""
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    mask_ycrcb = cv2.inRange(
        ycrcb,
        np.array([0, 125, 70], dtype=np.uint8),
        np.array([255, 180, 140], dtype=np.uint8),
    )

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask_hsv_1 = cv2.inRange(
        hsv,
        np.array([0, 15, 30], dtype=np.uint8),
        np.array([25, 255, 255], dtype=np.uint8),
    )
    mask_hsv_2 = cv2.inRange(
        hsv,
        np.array([160, 15, 30], dtype=np.uint8),
        np.array([179, 255, 255], dtype=np.uint8),
    )
    mask_hsv = cv2.bitwise_or(mask_hsv_1, mask_hsv_2)

    skin_mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    skin_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)
    _, skin_mask = cv2.threshold(skin_mask, 127, 255, cv2.THRESH_BINARY)
    return skin_mask


def kmeans_redness_mask(image_rgb, skin_mask, n_clusters=4):
    """Cluster piksel kulit di ruang LAB, pilih cluster paling kemerahan."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    pixels = lab[skin_mask > 0]

    if len(pixels) < 200:
        return np.zeros(skin_mask.shape, dtype=np.uint8), None

    max_samples = 40_000
    if len(pixels) > max_samples:
        rs = np.random.RandomState(42)
        idx = rs.choice(len(pixels), max_samples, replace=False)
        sample_pixels = pixels[idx]
    else:
        sample_pixels = pixels

    n_clusters = max(2, min(n_clusters, len(sample_pixels)))
    model = MiniBatchKMeans(
        n_clusters=n_clusters, random_state=42, batch_size=2048, n_init=5
    )
    model.fit(sample_pixels)
    centers = model.cluster_centers_

    # LAB: L=terang, a=hijau-merah, b=biru-kuning
    redness_scores = centers[:, 1].astype(float)
    valid = np.where(centers[:, 0] > 35)[0]
    reddest = (
        valid[np.argmax(redness_scores[valid])]
        if len(valid) > 0
        else int(np.argmax(redness_scores))
    )

    full_mask = np.zeros(skin_mask.shape, dtype=np.uint8)
    skin_coords = np.where(skin_mask > 0)
    labels = model.predict(pixels)
    red_pixels = labels == reddest
    full_mask[skin_coords[0][red_pixels], skin_coords[1][red_pixels]] = 255

    return full_mask, {"cluster_centers": centers, "reddest_cluster": int(reddest)}


def create_redness_map(image_rgb, skin_mask, sensitivity=60):
    """Peta kemerahan berbasis kanal LAB-a + ambang persentil adaptif."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    a_channel = lab[:, :, 1].astype(np.float32)
    skin_values = a_channel[skin_mask > 0]

    if len(skin_values) < 100:
        empty = np.zeros(skin_mask.shape, dtype=np.uint8)
        return empty, empty, 0.0

    percentile = np.interp(sensitivity, [1, 100], [96, 70])
    threshold_value = float(np.percentile(skin_values, percentile))

    redness_binary = np.zeros_like(skin_mask)
    redness_binary[(a_channel >= threshold_value) & (skin_mask > 0)] = 255

    min_a = float(np.percentile(skin_values, 10))
    max_a = float(np.percentile(skin_values, 99))
    normalized = np.clip((a_channel - min_a) / (max_a - min_a + 1e-6), 0, 1)
    redness_map = (normalized * 255).astype(np.uint8)
    redness_map[skin_mask == 0] = 0
    return redness_binary, redness_map, threshold_value


def clean_candidate_mask(redness_mask, cluster_mask, skin_mask, use_kmeans=True):
    """Gabungkan mask dan bersihkan noise morfologi."""
    candidate = cv2.bitwise_and(redness_mask, cluster_mask) if use_kmeans else redness_mask.copy()
    candidate = cv2.bitwise_and(candidate, skin_mask)

    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, k_small, iterations=1)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, k_large, iterations=1)
    return candidate


def detect_components(image_rgb, candidate_mask, min_area=15, max_area=2500, min_circularity=0.10):
    """Deteksi kandidat lesi dari kontur + filter bentuk."""
    annotated = image_rgb.copy()
    contours, _ = cv2.findContours(candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    num = 1
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = float(4 * np.pi * area / (perimeter * perimeter))
        if circularity < min_circularity:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(h, 1)
        if aspect < 0.2 or aspect > 5.0:
            continue

        m = cv2.moments(contour)
        if m["m00"] != 0:
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
        else:
            cx, cy = x + w // 2, y + h // 2

        diameter = float(np.sqrt(4 * area / np.pi))
        shape_score = float(np.clip(circularity * 100, 0, 100))

        detections.append({
            "id": num,
            "x": cx,
            "y": cy,
            "luas_pixel": round(float(area), 2),
            "diameter_ekuivalen_pixel": round(diameter, 2),
            "circularity": round(circularity, 3),
            "skor_bentuk_persen": round(shape_score, 1),
        })

        cv2.drawContours(annotated, [contour], -1, (255, 60, 60), 2)
        cv2.circle(annotated, (cx, cy), 3, (255, 255, 0), -1)
        cv2.putText(
            annotated, str(num), (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA,
        )
        num += 1

    return annotated, detections


def create_heatmap_overlay(image_rgb, redness_map, alpha=0.45):
    """Overlay heatmap JET di atas citra asli."""
    heatmap_bgr = cv2.applyColorMap(redness_map, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
    overlay[redness_map == 0] = image_rgb[redness_map == 0]
    return overlay


def image_to_png_bytes(image_rgb):
    pil_image = Image.fromarray(image_rgb)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return buffer.getvalue()


def calculate_summary(image_rgb, skin_mask, candidate_mask, detections):
    total = image_rgb.shape[0] * image_rgb.shape[1]
    skin_px = int(np.count_nonzero(skin_mask))
    cand_px = int(np.count_nonzero(candidate_mask))
    return {
        "jumlah_kandidat": len(detections),
        "persentase_area_kulit": 100 * skin_px / total if total > 0 else 0,
        "persentase_area_kemerahan": 100 * cand_px / skin_px if skin_px > 0 else 0,
    }


# =========================================================
# ANTARMUKA STREAMLIT
# =========================================================
st.title("🔬 AI Skin Image Analyzer")
st.caption("Prototipe analisis visual kandidat jerawat/area kemerahan menggunakan computer vision + K-Means clustering.")

st.warning(
    "Aplikasi ini bukan alat diagnosis medis. Deteksi hanya menunjukkan area dengan "
    "karakteristik visual tertentu, bukan memastikan jerawat atau penyakit apa pun."
)

with st.sidebar:
    st.header("⚙️ Pengaturan Analisis")
    input_method = st.radio("Sumber gambar", ["Unggah gambar", "Gunakan kamera"])
    sensitivity = st.slider("Sensitivitas kemerahan", 1, 100, 65,
                            help="Semakin tinggi, semakin banyak area yang dipilih.")
    use_kmeans = st.checkbox("Gunakan penyaringan K-Means", value=True)
    n_clusters = st.slider("Jumlah cluster warna", 2, 7, 4, disabled=not use_kmeans)
    min_area = st.slider("Luas minimum kandidat (pixel)", 3, 300, 15)
    max_area = st.slider("Luas maksimum kandidat (pixel)", 100, 10_000, 2500, step=100)
    min_circularity = st.slider("Circularity minimum", 0.0, 1.0, 0.10, step=0.05)
    heatmap_alpha = st.slider("Transparansi heatmap", 0.1, 0.9, 0.45, step=0.05)
    st.divider()
    st.info(
        "Tips foto:\n"
        "- Pencahayaan merata, tanpa filter\n"
        "- Kamera fokus, hindari bayangan kuat\n"
        "- Jangan unggah gambar yang memuat data pribadi"
    )

uploaded_file = (
    st.file_uploader("Unggah foto kulit", type=["jpg", "jpeg", "png", "webp"])
    if input_method == "Unggah gambar"
    else st.camera_input("Ambil foto")
)

if uploaded_file is not None:
    try:
        image_rgb = load_image(uploaded_file)

        with st.spinner("Menganalisis citra..."):
            skin_mask = create_skin_mask(image_rgb)
            redness_binary, redness_map, threshold_value = create_redness_map(
                image_rgb, skin_mask, sensitivity=sensitivity
            )
            if use_kmeans:
                cluster_mask, _ = kmeans_redness_mask(image_rgb, skin_mask, n_clusters=n_clusters)
            else:
                cluster_mask = np.full(skin_mask.shape, 255, dtype=np.uint8)

            candidate_mask = clean_candidate_mask(
                redness_binary, cluster_mask, skin_mask, use_kmeans=use_kmeans
            )
            annotated_image, detections = detect_components(
                image_rgb, candidate_mask,
                min_area=min_area, max_area=max_area, min_circularity=min_circularity,
            )
            heatmap_overlay = create_heatmap_overlay(image_rgb, redness_map, alpha=heatmap_alpha)
            summary = calculate_summary(image_rgb, skin_mask, candidate_mask, detections)

        st.subheader("📊 Ringkasan Hasil")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Kandidat area", summary["jumlah_kandidat"])
        c2.metric("Area kulit terdeteksi", f'{summary["persentase_area_kulit"]:.1f}%')
        c3.metric("Area kandidat kemerahan", f'{summary["persentase_area_kemerahan"]:.2f}%')
        c4.metric("Ambang LAB-a", f"{threshold_value:.1f}")

        if summary["persentase_area_kulit"] < 5:
            st.error("Area kulit yang terdeteksi sangat sedikit. Perbaiki pencahayaan atau posisi kamera.")

        tab1, tab2, tab3, tab4 = st.tabs(
            ["Hasil Deteksi", "Heatmap", "Tahapan Segmentasi", "Data Kandidat"]
        )

        with tab1:
            col1, col2 = st.columns(2)
            col1.image(image_rgb, caption="Gambar asli", use_container_width=True)
            col2.image(annotated_image, caption="Kandidat area kemerahan (nomor bukan diagnosis).",
                       use_container_width=True)

        with tab2:
            st.image(heatmap_overlay,
                     caption="Heatmap relatif: warna hangat = piksel lebih merah dari area kulit lain.",
                     use_container_width=True)

        with tab3:
            col1, col2, col3 = st.columns(3)
            col1.image(skin_mask, caption="Mask area kulit", use_container_width=True, clamp=True)
            col2.image(cluster_mask, caption="Cluster warna paling kemerahan", use_container_width=True, clamp=True)
            col3.image(candidate_mask, caption="Mask kandidat akhir", use_container_width=True, clamp=True)

        with tab4:
            if detections:
                result_df = pd.DataFrame(detections)
                st.dataframe(result_df, use_container_width=True, hide_index=True)
                st.caption("Ukuran dalam pixel, bukan ukuran fisik (tidak ada objek kalibrasi).")
            else:
                result_df = pd.DataFrame(columns=[
                    "id", "x", "y", "luas_pixel", "diameter_ekuivalen_pixel",
                    "circularity", "skor_bentuk_persen",
                ])
                st.info("Tidak ada kandidat yang memenuhi parameter. Coba naikkan sensitivitas atau turunkan luas minimum.")

        st.subheader("📥 Unduh Hasil")
        d1, d2 = st.columns(2)
        d1.download_button(
            "Unduh data kandidat CSV",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_analisis_kulit.csv",
            mime="text/csv",
        )
        d2.download_button(
            "Unduh gambar hasil PNG",
            data=image_to_png_bytes(annotated_image),
            file_name="hasil_deteksi_kulit.png",
            mime="image/png",
        )

        with st.expander("ℹ️ Cara membaca hasil"):
            st.markdown(
                """
                - **Kandidat area**: area yang lolos filter warna, ukuran, dan bentuk.
                - **Area kulit terdeteksi**: persentase piksel yang dianggap kulit.
                - **Area kandidat kemerahan**: rasio piksel kandidat terhadap piksel kulit.
                - **Circularity** mendekati 1 → bentuk makin menyerupai lingkaran.
                - **Heatmap** menunjukkan kemerahan relatif, bukan tingkat keparahan penyakit.
                - Hasil dipengaruhi pencahayaan, kosmetik, rambut, luka, bayangan, dan latar.
                """
            )

        st.warning(
            "Segera konsultasi ke tenaga medis jika lesi cepat membesar, berdarah, sangat nyeri, "
            "bernanah luas, disertai demam, berubah bentuk/warna, atau tidak membaik."
        )

    except Exception as error:
        st.error(f"Gagal memproses gambar: {error}")
else:
    st.info("Unggah gambar atau ambil foto untuk memulai analisis.")
    st.markdown(
        """
        ### Fitur
        1. Akuisisi gambar: unggah atau kamera.
        2. Segmentasi kulit: HSV + YCrCb.
        3. Analisis kemerahan di ruang warna LAB.
        4. Clustering warna dengan MiniBatch K-Means.
        5. Ekstraksi kandidat via connected components.
        6. Visualisasi kontur + heatmap.
        7. Ekspor hasil ke CSV dan PNG.
        """
    )
