import os
import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image

from utils.preprocessing import preprocess_image
from utils.postprocess import (
    combine_masks,
    apply_face_mask,
    crop_face_bbox,
    crop_face_mask
)
from utils.gags import compute_gags
from utils.visualization import show_results
from models.model_loader import load_models


st.set_page_config(
    page_title="Acne Severity Detection",
    page_icon="🧴",
    layout="wide"
)


def render_insight():
    """Halaman edukasi singkat untuk membantu pengguna memahami penelitian."""
    st.title("Insight Penelitian")
    st.caption(
        "Memahami jerawat, proses analisis citra, dan arti hasil deteksi "
        "dengan bahasa yang lebih sederhana."
    )

    st.info(
        "Aplikasi ini merupakan alat bantu penelitian untuk menganalisis "
        "citra wajah. Hasilnya bukan diagnosis medis dan tidak menggantikan "
        "konsultasi dengan dokter kulit."
    )

    st.subheader("Tentang penelitian ini")
    st.markdown(
        "Penelitian ini menggunakan **computer vision** (kecerdasan buatan "
        "untuk memahami gambar) untuk menemukan area wajah, mengenali jenis "
        "lesi jerawat, lalu menghitung tingkat keparahan menggunakan metode "
        "**Global Acne Grading System (GAGS)**."
    )
    st.markdown(
        "Tujuan utamanya adalah membantu memberikan gambaran yang lebih "
        "terstruktur dari sebuah foto wajah. Sistem tidak menentukan obat, "
        "penyebab pasti, atau keputusan terapi."
    )

    st.subheader("Bagaimana sistem bekerja?")
    steps = [
        ("1. Foto wajah", "Pengguna mengunggah foto wajah berformat JPG atau PNG."),
        ("2. Menemukan area wajah", "PSPNet memisahkan bagian wajah dari latar belakang dan membaginya menjadi area yang dianalisis."),
        ("3. Menemukan lesi", "UNet++ menandai piksel yang diperkirakan termasuk jenis lesi jerawat tertentu."),
        ("4. Menghitung skor", "Proporsi lesi dan bobot jenis lesi digabungkan dengan faktor lokasi wajah."),
        ("5. Menampilkan insight", "Sistem menampilkan jenis lesi yang terdeteksi, skor GAGS, kategori keparahan, dan visualisasi warna."),
    ]
    for title, description in steps:
        st.markdown(f"**{title}**  \n{description}")

    glossary = {
        "Lesi": {
            "meaning": "Perubahan atau kelainan pada kulit. Dalam aplikasi ini, lesi merujuk pada bentuk jerawat yang ditandai oleh model.",
            "image": None,  # Contoh: "assets/lesi.png"
        },
        "Comedo (komedo)": {
            "meaning": "Sumbatan pada pori-pori, yang dapat tampak sebagai komedo terbuka atau tertutup.",
            "image": "assets/comedo.png",
            "width": 20,  # Ganti dengan path gambar kamu
        },
        "Papule (papula)": {
            "meaning": "Benjolan kecil berwarna putih dan terkadang diiringi warna merah.",
            "image": "assets/papule.png",  # Ganti dengan path gambar kamu
            "width": 20,  # Ganti dengan path gambar kamu
        },
        "Pustule (pustula)": {
            "meaning": "Benjolan yang tampak merah meradang.",
            "image": "assets/pustule.png",  # Ganti dengan path gambar kamu
            "width": 20,  # Ganti dengan path gambar kamu
        },
        "Nodule (nodul)": {
            "meaning": "Benjolan yang lebih dalam dan umumnya lebih besar atau lebih nyeri dibandingkan lesi permukaan.",
            "image": "assets/nodule.png",   # Ganti dengan path gambar kamu
            "width": 20,  # Ganti dengan path gambar kamu
        },
        "GAGS": {
            "meaning": "Global Acne Grading System, yaitu pendekatan pembobotan berdasarkan lokasi wajah dan jenis lesi untuk menghasilkan skor keparahan.",
            "image": None,
        },
    }
    for term, content in glossary.items():
        with st.expander(term):
            st.write(content["meaning"])

            if content["image"] and os.path.exists(content["image"]):
                st.image(
                    content["image"],
                    caption=f"Contoh ilustrasi {term}",
                    width=150,
                )
            elif content["image"]:
                st.caption(
                    f"Gambar belum tersedia. Simpan gambar di: {content['image']}"
                )

    st.subheader("Cara Membaca Hasil")

    result_glossary = {
        "Jenis Lesi Terdeteksi": (
            "Daftar jenis lesi yang dikenali pada foto. Jika tidak ada yang "
            "ditampilkan, model tidak menemukan piksel lesi yang cukup sesuai "
            "dengan kelas yang tersedia."
        ),

        "Visualisasi Segmentasi": (
            "Warna pada area wajah adalah penanda dari model, bukan tingkat "
            "keparahan secara langsung. Hasil dapat dipengaruhi pencahayaan, "
            "sudut foto, resolusi, dan kualitas gambar."
        ),

        "GAGS Score": (
            "Angka ringkasan yang dihitung dari proporsi lesi, bobot jenis lesi, "
            "dan faktor lokasi wajah sesuai implementasi penelitian."
        ),

        "Severity": (
            "Kategori keparahan berdasarkan rentang skor pada program, yaitu "
            "Mild, Moderate, Severe, atau Very Severe. Kategori ini merupakan "
            "keluaran sistem penelitian dan bukan diagnosis klinis."
        ),
    }

    for term, meaning in result_glossary.items():
        with st.expander(term):
            st.write(meaning)

    st.subheader("Pallet warna lesi")
    legend = {
        "🟡 Comedo": "Kuning",
        "🔵 Nodule": "Biru",
        "🔴 Papule": "Merah",
        "🟢 Pustule": "Hijau",
    }
    legend_cols = st.columns(4)
    for column, (label, color) in zip(legend_cols, legend.items()):
        column.metric(label, color)

    st.subheader("Posisi Foto yang Direkomendasikan Sistem")
    st.markdown(
        "Posisi pengambilan foto dapat memengaruhi keberhasilan segmentasi "
        "wajah dan deteksi lesi. Gunakan contoh posisi berikut sebagai acuan "
        "saat mengambil foto."
    )

    position_columns = st.columns(2)
    position_images = [
        ("Posisi Wajah Kanan", "assets/posisi_kanan.png"),
        ("Posisi Wajah Kiri", "assets/posisi_kiri.png"),
    ]

    for column, (title, image_path) in zip(position_columns, position_images):
        with column:
            st.markdown(f"**{title}**")
            if os.path.exists(image_path):
                st.image(image_path, use_container_width=True)
            else:
                st.info(
                    f"Tambahkan gambar kamu di `{image_path}` "
                    "untuk menampilkan contoh posisi ini."
                )

    st.markdown("**Panduan agar foto sesuai posisi yang direkomendasikan:**")
    st.markdown(
        "- Pastikan seluruh area wajah terlihat jelas dan tidak terpotong.\n"
        "- Gunakan pencahayaan yang cukup, merata, dan tidak buram.\n"
        "- Hindari menutup wajah dengan tangan, masker, rambut, atau aksesori.\n"
        "- Pertahankan jarak kamera yang konsisten untuk posisi kiri dan kanan.\n"
        "- Jangan menggunakan sudut yang terlalu miring karena dapat mengurangi akurasi segmentasi.\n"
        "- Hasil sistem tetap merupakan informasi pendukung, bukan keputusan pengobatan."
    )


st.sidebar.title("Navigasi")
page = st.sidebar.radio(
    "Pilih halaman",
    ["Analisis Foto", "Insight Penelitian"]
)

if page == "Insight Penelitian":
    render_insight()
    st.stop()


st.title("Deteksi Tingkat Keparahan Jerawat menggunakan GAGS")
st.caption("Unggah foto wajah untuk melihat hasil analisis segmentasi dan skor GAGS.")


# ======================
# LOAD MODELS
# ======================

pspnet, unetpp = load_models()


uploaded = st.file_uploader(
    "Unggah Gambar Wajah",
    type=["jpg", "png"]
)


if uploaded:

    # ======================
    # LOAD IMAGE
    # ======================

    image = Image.open(uploaded).convert("RGB")

    st.image(
        image,
        caption="Input Image"
    )

    image_np = np.array(image)


    # ======================
    # PREPROCESS FOR PSPNET
    # ======================

    img_tensor = preprocess_image(
        image
    )


    # ======================
    # PSPNET FACE LOCALIZATION
    # ======================

    with torch.no_grad():

        face_mask = pspnet(
            img_tensor
        )

    face_mask = torch.argmax(
        face_mask,
        dim=1
    )

    face_mask = face_mask.squeeze().cpu().numpy()


    # ======================
    # RESIZE MASK TO ORIGINAL SIZE
    # ======================

    face_mask = cv2.resize(
        face_mask.astype(np.uint8),
        (
            image_np.shape[1],
            image_np.shape[0]
        ),
        interpolation=cv2.INTER_NEAREST
    )


    # ======================
    # APPLY FACE MASK
    # ======================

    masked_face = apply_face_mask(
        image_np,
        face_mask
    )


    # ======================
    # CROP FACE
    # ======================

    face_crop = crop_face_bbox(
        masked_face,
        face_mask
    )


    # ======================
    # CROP FACE MASK
    # ======================

    face_crop_mask = crop_face_mask(
        face_mask
    )

    # Ini adalah crop asli berdasarkan bbox.
    face_mask_crop = crop_face_mask(
        face_mask
    )


    face_crop_pil = Image.fromarray(
        face_crop
    )


    # ======================
    # PREPROCESS FOR UNET++
    # ======================

    img_tensor_unet = preprocess_image(
        face_crop_pil,
        use_clahe=True
    )


    # ======================
    # UNET++ LESION SEGMENTATION
    # ======================

    with torch.no_grad():

        lesion_mask = unetpp(
            img_tensor_unet
        )

    lesion_mask = torch.argmax(
        lesion_mask,
        dim=1
    )

    lesion_mask = lesion_mask.squeeze().cpu().numpy()


    # ==========================================================
    # RESIZE FACE CROP MASK TO UNET++ OUTPUT SIZE
    # ==========================================================

    face_crop_mask = cv2.resize(
        face_crop_mask.astype(np.uint8),
        (
            lesion_mask.shape[1],
            lesion_mask.shape[0]
        ),
        interpolation=cv2.INTER_NEAREST
    )


    # ======================
    # DETECTED LESION TYPES
    # ======================

    lesion_classes = np.unique(
        lesion_mask
    )


    label_map = {
        1: "Comedo",
        2: "Nodule",
        3: "Papule",
        4: "Pustule"
    }


    label_colors = {
        "Comedo": "#FFFF00",   # kuning
        "Nodule": "#0000FF",   # biru
        "Papule": "#FF0000",   # merah
        "Pustule": "#00C853"   # hijau
    }


    detected = [
        label_map[c]
        for c in lesion_classes
        if c in label_map
    ]


    st.subheader(
        "Detected Acne Lesions"
    )


    if detected:

        for d in detected:

            color = label_colors[d]

            st.markdown(
                f'<span style="color:{color}; font-size:24px;">●</span>'
                f' <span style="font-size:16px;">{d}</span>',
                unsafe_allow_html=True
            )

    else:

        st.write(
            "No acne lesions detected"
        )


    # ======================
    # POSTPROCESS
    # ======================


    combined_mask = combine_masks(
        face_crop_mask,
        lesion_mask
    )


    # ======================
    # GAGS
    # ======================

    score, severity = compute_gags(
        face_crop_mask,
        lesion_mask
    )


    st.write(
        f"GAGS Score: {score:.4f}"
    )

    st.write(
        f"Severity: {severity}"
    )


    # ======================
    # VISUALIZATION
    # ======================

    show_results(
        face_crop_pil,
        lesion_mask
    )
