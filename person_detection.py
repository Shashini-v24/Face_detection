from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source="images/img4.jpeg",
    classes=[0],
    save=True
)

print("Person detection completed!")