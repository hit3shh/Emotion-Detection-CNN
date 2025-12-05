# 🎭 Emotion Detection Using CNN

A deep-learning–powered **Facial Emotion Recognition** system built using a **Convolutional Neural Network (CNN)** and **OpenCV**.  
This project detects emotions such as **Happy, Sad, Angry, Neutral, Surprise, Fear, Disgust** from images or real-time webcam input.

---

## 📸 Demo (Add Screenshot)
Replace the image link below after uploading your screenshot:

![Emotion Detection Demo](images/demo.png)

---

## 📁 Folder Structure

```
Emotion-Detection-CNN/
│── data/
│   ├── train/
│   ├── test/
│── emotion_model.h5
│── haarcascade_frontalface_default.xml
│── train.py
│── realtime.py
│── requirements.txt
│── README.md
```

---

## 🧠 Model Architecture

- Convolution layers with ReLU activation  
- MaxPooling layers  
- Flatten layer  
- Dense fully connected layers  
- Softmax output layer for emotion classification  

(Optional) Add your model summary here:
```
model.summary()
```

---

## 📊 Dataset Information

This project uses labeled images for the following emotions:

- Angry  
- Happy  
- Sad  
- Neutral  
- Surprise  
- Fear  
- Disgust  

Dataset structure:
```
data/train/
data/test/
```

You may use FER-2013, JAFFE, CK+ or your own dataset.

---

## 🔧 Training Details

- Framework: TensorFlow / Keras  
- Optimizer: Adam  
- Loss Function: Categorical Crossentropy  
- Image Size: 48 × 48  
- Epochs: 25 (adjustable)  
- Batch Size: 32  
- Model File: `emotion_model.h5`

---

## 🔄 How It Works

1. Haarcascade detects the face  
2. Face region is cropped & resized to `48x48`  
3. Image is passed to CNN  
4. CNN outputs emotion probabilities  
5. Highest probability = predicted emotion  

---

## 🚀 Features

- Real-time emotion detection  
- Simple CNN architecture  
- Detects multiple human emotions  
- Easy to retrain using your own dataset  
- Built with OpenCV + TensorFlow  

---

## 🛠 Installation

### Clone this repository
```
git clone https://github.com/hit3shh/Emotion-Detection-CNN.git
cd Emotion-Detection-CNN
```

### Install dependencies
```
pip install -r requirements.txt
```

---

## ▶️ Usage

### Run real-time detection
```
python realtime.py
```

### Train the model
```
python train.py
```

---

## 🚀 Future Improvements

- Use MobileNetV2 / EfficientNet for better accuracy  
- Add Streamlit or Flask web app  
- Improve dataset size & quality  
- Add emotion intensity scoring  
- Convert model to TFLite for mobile deployment  

---

## 🤝 Contributing

Pull requests are welcome.  
For major changes, please open an issue to discuss your idea.

---

## 🧑‍💻 Author

**Hiteshh**  
AI/ML Engineer | Deep Learning Enthusiast

---

## 📜 License

This project is licensed under the **MIT License**.
