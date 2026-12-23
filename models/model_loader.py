from models.unetpp import UNetPlusPlus
from models.pspnet import PSPNet
import streamlit as st
import torch

@st.cache_resource
def load_models():

    # PSPNET
    pspnet = PSPNet(num_classes=5)
    pspnet.load_state_dict(
        torch.load("models/pspnet.pth", map_location="cpu"),
        strict=False
    )
    pspnet.eval()

    # UNET++
    unetpp = UNetPlusPlus()
    unetpp.load_state_dict(
        torch.load("models/unetpp.pth", map_location="cpu")
    )
    unetpp.eval()

    return pspnet, unetpp