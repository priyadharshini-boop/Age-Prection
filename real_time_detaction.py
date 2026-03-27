import cv2
import numpy as np
import tensorflow as tf

# -------------------------------
# 1️⃣ Load the trained model
# -------------------------------
model = tf.keras.models.load_model("age_model.h5")
print("✅ Model loaded successfully!")

# -------------------------------
# 2️⃣ Load Haar Cascade for face detection  
# -------------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# -------------------------------
# 3️⃣ Start webcam
# -------------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Draw rectangle around the face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Crop face region
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (128, 128))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=0)

        # Predict age
        predicted_age = model.predict(face, verbose=0)[0][0]

        # Display the predicted age
        cv2.putText(frame, f"Age: {int(predicted_age)}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    cv2.imshow("Real-Time Age Detection", frame)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# 4️⃣ Cleanup
# -------------------------------
cap.release()
cv2.destroyAllWindows()
