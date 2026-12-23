import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import cv2

def show_results(image, mask):
    """
    Menampilkan hasil segmentasi dengan overlay
    """

    image = np.array(image)
    mask = np.array(mask)

    # resize mask ke ukuran image asli
    mask = cv2.resize(mask.astype(np.uint8),
                      (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_NEAREST)

    # buat color mask
    color_mask = np.zeros_like(image)

    # Mapping kelas lesi:
    # 1 = comedo, 2 = nodule, 3 = papule, 4 = pustule
    color_mask[mask == 1] = [255, 255, 0]   # comedo → kuning
    color_mask[mask == 2] = [0, 0, 255]     # nodule → biru
    color_mask[mask == 3] = [255, 0, 0]     # papule → merah
    color_mask[mask == 4] = [0, 255, 0]     # pustule → hijau

    overlay = cv2.addWeighted(image, 0.7, color_mask, 0.3, 0)

    fig, ax = plt.subplots(1,2, figsize=(10,5))

    ax[0].imshow(image)
    ax[0].set_title("Face Region after PSPNet")

    ax[1].imshow(overlay)
    ax[1].set_title("Segmentation Result")

    for a in ax:
        a.axis("off")

    st.pyplot(fig)
