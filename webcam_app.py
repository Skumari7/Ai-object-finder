import gradio as gr
from ultralytics import YOLO

CLASSES = ["hand", "pen", "book", "glass", "bottle", "phone", "eyeglasses"]
model = YOLO("yolov8s-worldv2.pt")
model.set_classes(CLASSES)

def live(frame, conf):
    if frame is None:
        return None
    r = model.predict(frame[..., ::-1], conf=conf, imgsz=640, verbose=False)[0]
    return r.plot()[..., ::-1]

with gr.Blocks() as demo:
    gr.Markdown("# Live Object Finder")
    conf = gr.Slider(0.05, 0.9, value=0.25, label="Confidence")
    cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Camera")
    out = gr.Image(label="Result")
    cam.stream(live, [cam, conf], out, time_limit=60, stream_every=0.5)

demo.launch(share=True, debug=True)
