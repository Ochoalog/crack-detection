from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")

model.train(
    data="src/data.yaml",
    epochs=3,
    imgsz=640,
    batch=4
)