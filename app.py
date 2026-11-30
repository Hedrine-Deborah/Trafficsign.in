"""Traffic Sign Detection for Smart Transportation.

Upload a road image. A pretrained YOLOv8 model finds the traffic signs,
and the app shows a text alert and plays a voice alert for the driver.
"""
import tempfile

import gradio as gr
from gtts import gTTS
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# Pretrained model by Nughm3 on Hugging Face (21 sign classes).
# It is downloaded on the first run and cached afterwards.
MODEL_REPO = "Nughm3/yolov8-traffic-signs"
MODEL_FILE = "traffic-signs.pt"
model = YOLO(hf_hub_download(MODEL_REPO, MODEL_FILE))

# Alert message for each sign (keys are the cleaned model labels).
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
    """Turn a model label such as 'no_waiting' into a driver message."""
    clean = name.replace("_", " ").replace("-", " ").lower()
    return custom.get(clean, clean + " ahead")


def detect(img, conf):
    """Run detection and return the annotated image, alert text and audio."""
    r = model.predict(img[:, :, ::-1], conf=conf, imgsz=640)[0]
    msgs = []
    for b in r.boxes:
        m = make_alert(r.names[int(b.cls)])
        if m not in msgs:  # show each message once
            msgs.append(m)
    text = ". ".join(msgs) if msgs else "No signs detected"
    audio_path = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False).name
    gTTS(text=text, lang="en").save(audio_path)
    return r.plot()[:, :, ::-1], text, audio_path


demo = gr.Interface(
    detect,
    [gr.Image(type="numpy", label="Upload road image"),
     gr.Slider(0.1, 0.9, value=0.4, label="Confidence threshold")],
    [gr.Image(label="Detected signs"),
     gr.Textbox(label="Driver alerts"),
     gr.Audio(label="Voice alert", autoplay=True)],
    title="Traffic Sign Detection for Smart Transportation",
)

if __name__ == "__main__":
    demo.launch()
