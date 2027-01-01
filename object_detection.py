from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict(
    source=0,
    show = True,
    conf=0.5,
    stream = True
)

print("Object detection completed!")
