import gradio as gr
from collections import Counter
from ultralytics import YOLO

cache = {"classes": None, "model": None}

def get_model(classes):
    if cache["classes"] != classes:
        m = YOLO("yolov8s-worldv2.pt")
        m.set_classes(classes)
        cache.update(classes=classes, model=m)
    return cache["model"]

def detect(image, text, conf):
    if image is None:
        return None, "Upload a photo first"
    classes = [c.strip().lower() for c in text.split(",") if c.strip()]
    if not classes:
        return None, "Enter what to look for"
    r = get_model(classes).predict(image, conf=conf, verbose=False)[0]
    counts = Counter(r.names[int(c)] for c in r.boxes.cls.tolist())
    summary = "\n".join(f"{k}: {v}" for k, v in counts.items())
    return r.plot()[..., ::-1], summary or "Nothing found, try a lower confidence"

gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="pil", label="Photo"),
        gr.Textbox(value="person, car, chair, flower pot", label="What to look for (comma separated)"),
        gr.Slider(0.01, 0.9, value=0.25, step=0.01, label="Confidence"),
    ],
    outputs=[gr.Image(label="Result"), gr.Textbox(label="Detections")],
    title="AI Object Finder",
).launch(share=True)
