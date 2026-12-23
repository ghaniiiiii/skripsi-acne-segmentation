import numpy as np


# Faktor lokasi wilayah wajah
# 1 = dagu
# 2 = pipi
# 3 = hidung
# 4 = dahi
AREA_FACTOR = {
    1: 1,
    2: 2,
    3: 1,
    4: 2
}


# Bobot jenis lesi
# 0 = background
# 1 = comedo
# 2 = nodule
# 3 = papule
# 4 = pustule
LESION_WEIGHT = {
    0: 0,
    1: 1,
    2: 4,
    3: 2,
    4: 3
}


def compute_gags(face_mask, lesion_mask):

    face_mask = np.asarray(face_mask)
    lesion_mask = np.asarray(lesion_mask)

    # Pastikan kedua mask berupa 2D
    if face_mask.ndim != 2 or lesion_mask.ndim != 2:
        raise ValueError(
            "face_mask dan lesion_mask harus berupa array 2 dimensi"
        )

    # Pastikan ukuran sama
    if face_mask.shape != lesion_mask.shape:
        raise ValueError(
            "Ukuran face_mask dan lesion_mask harus sama"
        )

    global_score = 0.0

    # Hitung skor pada setiap wilayah wajah
    for area, area_factor in AREA_FACTOR.items():

        # Jumlah piksel wilayah wajah
        area_pixels = np.sum(face_mask == area)

        if area_pixels == 0:
            continue

        area_score = 0.0

        # Hitung kontribusi setiap jenis lesi
        for lesion_class, lesion_weight in LESION_WEIGHT.items():

            lesion_pixels = np.sum(
                (face_mask == area) &
                (lesion_mask == lesion_class)
            )

            # Proporsi lesi terhadap luas wilayah wajah
            lesion_proportion = lesion_pixels / area_pixels

            area_score += (
                lesion_proportion * lesion_weight
            )

        # Kalikan dengan faktor wilayah wajah
        global_score += area_factor * area_score

    # Kategori tingkat keparahan
    if global_score < 0.01:
        severity = "Mild"

    elif global_score < 0.1:
        severity = "Moderate"

    elif global_score < 1:
        severity = "Severe"

    else:
        severity = "Very Severe"

    return global_score, severity