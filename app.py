import threading

import av
import streamlit as st
from streamlit_webrtc import webrtc_streamer
from ultralytics import YOLOE

DEFAULT = ("human hand, ballpoint pen, pencil, book, eyeglasses, "
           "water bottle, mobile phone")

st.title("Real-Time Object Detector")
text = st.text_input("Objects to detect (comma separated)", DEFAULT)
conf = st.slider("Confidence", 0.05, 0.9, 0.2, 0.05)
classes = tuple(c.strip() for c in text.split(",") if c.strip())
if not classes:
    st.stop()

@st.cache_resource(max_entries=1)
def load_model(names):
    model = YOLOE("yoloe-26s-seg.pt")
    model.set_classes(list(names))
    return model, threading.Lock()

with st.spinner("Loading model..."):
    model, lock = load_model(classes)

def process(frame):
    img = frame.to_ndarray(format="bgr24")
    with lock:
        result = model.predict(img, conf=conf, imgsz=640, verbose=False)[0]
    return av.VideoFrame.from_ndarray(result.plot(), format="bgr24")

webrtc_streamer(
    key="detector",
    video_frame_callback=process,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)
