import cv2
import math
from ultralytics import YOLO

# Load pose estimation model
model = YOLO("yolo11n-pose.pt")

# Open webcam
cap = cv2.VideoCapture(0)


# Calculate angle between three body points
def calculate_angle(a, b, c):

    angle = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )

    return abs(angle) if abs(angle) <= 180 else 360 - abs(angle)


while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)

    for result in results:

        if result.keypoints is None or len(result.keypoints.xy) == 0:
            continue

        points = result.keypoints.xy[0].cpu().numpy()

        # Get important body landmarks
        left_shoulder = points[5]
        right_shoulder = points[6]

        left_wrist = points[9]
        right_wrist = points[10]

        left_hip = points[11]
        left_knee = points[13]
        left_ankle = points[15]

        right_hip = points[12]
        right_knee = points[14]
        right_ankle = points[16]

        # Check whether both arms are raised
        arms_raised = (
            left_wrist[1] < left_shoulder[1] and
            right_wrist[1] < right_shoulder[1]
        )

        # Calculate knee angles
        left_angle = calculate_angle(
            left_hip, left_knee, left_ankle
        )

        right_angle = calculate_angle(
            right_hip, right_knee, right_ankle
        )

        average_angle = (left_angle + right_angle) / 2

        # Classify the pose
        if arms_raised:
            pose = "Both Arms Raised"

        elif average_angle < 120:
            pose = "Sitting"

        elif average_angle > 150:
            pose = "Standing"

        else:
            pose = "Pose Unclear"

        # Display pose name
        cv2.putText(
            frame,
            "Pose: " + pose,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    # Display webcam
    cv2.imshow("Pose Classification", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()