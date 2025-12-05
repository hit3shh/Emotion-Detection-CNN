import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("emotion_model.h5")

labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

face_classifier = cv2.CascadeClassifier("haarcascade_frontalface_default.xml") # cascade classifier for face detection
cap = cv2.VideoCapture(0)  # 0 for default camera #video capture object  # we can use 1 or 2 for external cameras

while True:
    ret,frame = cap.read()
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    
    faces = face_classifier.detectMultiScale(gray,1.3,5)
    
    for (x,y,w,h) in faces:
        roi = gray[y:y+h,x:x+w]  # region of interest  #cropping the face from the frame
        roi = cv2.resize(roi,(48,48))  # resizing the image to 48x48 pixels
        roi = roi.astype('float')/255.0  # normalizing the image  # converting pixel values between 0 and 1
        roi = np.reshape(roi,(1,48,48,1))  # reshaping the image to (1,48,48,1) for model input
        
        pred = model.predict(roi)[0]  # predicting the emotion
        emotion = labels[np.argmax(pred)]  # getting the label of the predicted emotion
        
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,255),2)  # drawing rectangle around the face
        cv2.putText(frame,emotion,(x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,255),2)  # putting the label of the emotion above the rectangle
        
    cv2.imshow('Emotion Detector',frame)  # displaying the frame with detected face and emotion label
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()  # releasing the video capture object
cv2.destroyAllWindows()  # destroying all the windows opened by OpenCV



#summary:-

# 1st run train.py to train and save the model as emotion_model.h5
# then run this realtime.py for real-time emotion detection using webcam
# Make sure to have haarcascade_frontalface_default.xml in the same directory for face detection
# Press 'q' to quit the real-time emotion detection window
# Ensure you have OpenCV and TensorFlow installed in your Python environment
