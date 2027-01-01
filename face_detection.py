import cv2

face_detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

webcam = cv2.VideoCapture(0)
while True:
    workingCorrectly, video = webcam.read()
    blacknwhite = cv2.cvtColor(video, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(blacknwhite)
    for (x, y, w, h) in faces:
        cv2.rectangle(video,(x, y),(x + w, y + h),(0, 0, 255),2 )
    print("Number of faces detected:", len(faces))
    cv2.imshow("Face Detection", video)
    key = cv2.waitKey(1)
    if key == 27:
        quit()


# image = cv2.imread("./images/img4.jpeg")
# if image is None:
#     print("Image not found!")
#     exit()

# gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# faces = face_detector.detectMultiScale(gray_image,scaleFactor=1.1,minNeighbors=5)

# for (x, y, w, h) in faces:
#     cv2.rectangle(image,(x, y),(x + w, y + h),(0, 255, 0),2 )


# print("Number of faces detected:", len(faces))

# cv2.imshow("Face Detection", image)

# cv2.waitKey(0)
# cv2.destroyAllWindows()