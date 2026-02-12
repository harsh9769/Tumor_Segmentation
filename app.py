import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
from model import UNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 256

model = UNet().to(DEVICE)
model.load_state_dict(torch.load("brain_segmentation_model.pth", map_location=DEVICE))
model.eval()

st.title("🧠 Brain Tumor Segmentation")

uploaded_file = st.file_uploader("Upload MRI Image", type=["png", "jpg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    img_resized = cv2.resize(image_np, (IMG_SIZE, IMG_SIZE))
    img_tensor = torch.tensor(img_resized).permute(2,0,1).unsqueeze(0).float()/255
    img_tensor = img_tensor.to(DEVICE)

    with torch.no_grad():
        pred = model(img_tensor)

    mask = pred.squeeze().cpu().numpy()
    mask = (mask > 0.5).astype(np.uint8)

    mask_resized = cv2.resize(mask, (image_np.shape[1], image_np.shape[0]))

    tumor_area = np.sum(mask_resized)
    total_pixels = mask_resized.size
    percent = (tumor_area / total_pixels) * 100

    overlay = image_np.copy()
    overlay[mask_resized == 1] = [255, 0, 0]

    final = cv2.addWeighted(image_np, 0.7, overlay, 0.3, 0)

    st.image(image_np, caption="Original MRI")
    st.image(mask_resized*255, caption="Predicted Mask")
    st.image(final, caption="Segmented Overlay")

    if tumor_area == 0:
        st.success("No Tumor Detected")
    else:
        st.warning(f"Tumor Area: {tumor_area} pixels")
        st.warning(f"Percentage Affected: {percent:.2f}%")
