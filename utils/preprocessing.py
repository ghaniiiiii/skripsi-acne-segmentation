import torchvision.transforms as T

transform = T.Compose([
    T.Resize((448,448)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

def preprocess_image(img):
    img = transform(img).unsqueeze(0)
    return img