# 🛑 Traffic Sign Recognition using CNN

This project uses a Convolutional Neural Network (CNN) in Python to recognize traffic signs from the German Traffic Sign Recognition Benchmark (GTSRB) dataset.

## 📷 Example Prediction
[Prediction Screenshot](prediction_screenshot.png)

## 🧠 Model Details
- CNN built with TensorFlow/Keras
- Trained on 43 classes of traffic signs
- Uses the GTSRB dataset (https://benchmark.ini.rub.de/gtsrb_dataset.html)

## 📁 Folder Structure
```
traffic-sign-recognition/
├── GTSRB/                     # Extracted dataset folder
├── train_model.py             # Train the CNN model
├── predict.py                 # Predict single image class
├── requirements.txt           # Project dependencies
├── traffic_model.h5           # Saved trained model
└── test_sign.jpg              # Your test image
```

## 🚀 How to Run

### 1. Install Requirements
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train_model.py
```

### 3. Predict an Image
Place your test image as `test_sign.jpg` in the root folder, then run:
```bash
python predict.py
```

### 4. Output Example
```
Predicted Traffic Sign Class: 14
Traffic Sign Name: Stop
```

## ✅ Future Improvements
- Web interface using Streamlit
- Confusion matrix & accuracy dashboard
- Real-time webcam predictions

---
Created by Kevin using Python and Keras