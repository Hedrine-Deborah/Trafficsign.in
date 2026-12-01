"""Traffic Sign Detection for Smart Transportation (Streamlit version)."""
import io

import numpy as np
import streamlit as st
from gtts import gTTS
from huggingface_hub import hf_hub_download
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Traffic Sign Detection", page_icon="🚦")

MODEL_REPO = "Nughm3/yolov8-traffic-signs"
MODEL_FILE = "traffic-signs.pt"


@st.cache_resource
def load_model():
    return YOLO(hf_hub_download(MODEL_REPO, MODEL_FILE))


model = load_model()

custom = {
    "stop": "Stop sign ahead, stop the vehicle",
    "u turn": "U turn ahead",
    "do not u turn": "No U turn ahead",
    "do not enter": "Do not enter",
    "no parking": "No parking zone ahead",
    "no waiting": "No waiting zone ahead",
    "parking sign": "Parking area ahead",
    "pedestrian crossing": "Pedestrian crossing ahead, slow down",
    "round about": "Roundabout ahead",
    "bump": "Speed bump ahead, slow down",
    "warning": "Warning sign ahead, drive carefully",
}
for s in [20, 30, 40, 50, 60, 70, 80, 90, 100, 120]:
    custom[f"speed limit {s}"] = f"Speed limit {s}"


def make_alert(name):
    clean = name.replace("_", " ").replace("-", " ").lower()
    return custom.get(clean, clean + " ahead")


st.title("🚦 Traffic Sign Detection for Smart Transportation")
st.write("Upload a road image. The app detects traffic signs and gives a text and voice alert.")

conf = st.slider("Confidence threshold", 0.1, 0.9, 0.4)
file = st.file_uploader("Upload road image", type=["jpg", "jpeg", "png"])

if file is not None:
    img = np.array(Image.open(file).convert("RGB"))
    with st.spinner("Detecting signs..."):
        r = model.predict(img[:, :, ::-1], conf=conf, imgsz=640)[0]
    annotated = r.plot()[:, :, ::-1]

    msgs = []
    for b in r.boxes:
        m = make_alert(r.names[int(b.cls)])
        if m not in msgs:
            msgs.append(m)
    text = ". ".join(msgs) if msgs else "No signs detected"

    st.image(annotated, caption="Detected signs", use_container_width=True)
    st.subheader("Driver alerts")
    st.success(text)

    try:
        buf = io.BytesIO()
        gTTS(text=text, lang="en").write_to_fp(buf)
        st.audio(buf.getvalue(), format="audio/mp3")
    except Exception:
        st.info("Voice alert unavailable right now.")
