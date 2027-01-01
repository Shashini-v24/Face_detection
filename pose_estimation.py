from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")

results = model.predict(
    source=0,
    show=True,
    conf=0.5
)

print("Webcam pose estimation completed!")