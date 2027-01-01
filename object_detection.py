from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict(
    source="images/img1.jpeg",
    show = True,
    conf=0.5,
    stream = True
)

print("Object detection completed!")
