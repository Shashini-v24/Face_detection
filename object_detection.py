from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict(
    source="images/img1.jpeg",
    conf=0.5,
    save=True
)

print("Object detection completed!")