import cv2

# Step 1: Read input image
img = cv2.imread("input1.jpg")

if img is None:
    raise SystemExit("Cannot open input1.jpg")

# Step 2: Convert image into grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Step 3: Load Haar Cascade
path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(path)

# Step 4: Detect faces
faces = detector.detectMultiScale(gray, 1.1, 5)

# Step 5: Draw rectangle around faces
for (x, y, w, h) in faces:
    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

# Step 6: Print number of faces
print("Faces detected:", len(faces))

# Step 7: Save output image
cv2.imwrite("face_output.jpg", img)

# Step 8: Display output
cv2.imshow("Face Detection", img)

cv2.waitKey(0)
cv2.destroyAllWindows()