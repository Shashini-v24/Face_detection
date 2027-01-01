from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.track(
    source=0,
    show=True,
    conf=0.5,
    tracker="bytetrack.yaml"
)

print("Object tracking completed!")