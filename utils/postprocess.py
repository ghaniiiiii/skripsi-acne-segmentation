import numpy as np


def apply_face_mask(image, face_mask):
    """
    Menghilangkan area di luar wajah berdasarkan face mask.

    Parameters
    ----------
    image : np.ndarray
        Citra RGB.
    face_mask : np.ndarray
        Mask wajah dengan label:
        0 = background
        1 = dagu
        2 = pipi
        3 = hidung
        4 = dahi

    Returns
    -------
    np.ndarray
        Citra yang hanya mempertahankan area wajah.
    """
# membuat salinan citra
    masked = image.copy()
# menghilangkan area di luar wajah krn diskrit mask wajah memiliki label 0 untuk background
    masked[face_mask == 0] = 0

    return masked


def crop_face_bbox(image, face_mask):
    """
    Crop citra berdasarkan bounding box seluruh area wajah.
    """
# mencari koordinat piksel yang termasuk area wajah
    ys, xs = np.where(face_mask > 0)

    if len(ys) == 0:
        return image

    y1 = ys.min()
    y2 = ys.max()
    x1 = xs.min()
    x2 = xs.max()

    # +1 agar pixel batas terakhir ikut terambil
    return image[y1:y2 + 1, x1:x2 + 1]


def crop_face_mask(face_mask):
    """
    Crop face mask menggunakan bounding box wajah yang sama
    dengan crop pada citra wajah.
    """

    ys, xs = np.where(face_mask > 0)

    if len(ys) == 0:
        return face_mask

    y1 = ys.min()
    y2 = ys.max()
    x1 = xs.min()
    x2 = xs.max()

    return face_mask[y1:y2 + 1, x1:x2 + 1]


def combine_masks(face_mask, lesion_mask):
    """
    Menggabungkan face region mask dan lesion mask.

    Kedua mask HARUS memiliki ukuran yang sama.

    Parameters
    ----------
    face_mask : np.ndarray
        Mask wajah.
    lesion_mask : np.ndarray
        Mask lesi.

    Returns
    -------
    np.ndarray
        Mask lesi yang hanya berada pada area wajah.
    """

    if face_mask.shape != lesion_mask.shape:
        raise ValueError(
            f"Ukuran mask tidak sama: "
            f"face_mask={face_mask.shape}, "
            f"lesion_mask={lesion_mask.shape}"
        )

    combined = np.zeros_like(lesion_mask)

    face_region = face_mask > 0

    combined[face_region] = lesion_mask[face_region]

    return combined