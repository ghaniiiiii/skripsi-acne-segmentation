import cv2
import numpy as np
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms import InterpolationMode

IMG_SIZE = (448, 448)

resize = T.Resize(IMG_SIZE, interpolation=InterpolationMode.BICUBIC)

to_normalized_tensor = T.Compose([
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def hsv_clahe_rgb(img):
    """Menerapkan CLAHE pada channel V (HSV), lalu mengembalikan citra RGB."""
    hsv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2HSV)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
    return Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


def preprocess_image(img, use_clahe=False):
    """
    Menyiapkan citra RGB sebagai input model.

    use_clahe harus sama dengan preprocessing saat pelatihan:
    PSPNet dilatih tanpa CLAHE, UNet++ dilatih dengan HSV + CLAHE.
    """
    img = resize(img)
    if use_clahe:
        img = hsv_clahe_rgb(img)
    return to_normalized_tensor(img).unsqueeze(0)
