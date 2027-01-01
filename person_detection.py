from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source=0,
    classes=[0],
    save=True
)

print("Person detection completed!")
