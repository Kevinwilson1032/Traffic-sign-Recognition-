import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.callbacks import ModelCheckpoint

DATA_PATH = 'GTSRB/Final_Training/Images'
NUM_CLASSES = 43
IMG_HEIGHT = 30
IMG_WIDTH = 30

def load_data():
    images = []
    labels = []
    for i in range(NUM_CLASSES):
        class_path = os.path.join(DATA_PATH, format(i, '05d'))
        for img_name in os.listdir(class_path):
            if img_name.endswith('.ppm'):
                img = cv2.imread(os.path.join(class_path, img_name))
                img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                images.append(img)
                labels.append(i)
    return np.array(images), np.array(labels)

X, y = load_data()
X = X / 255.0
y = to_categorical(y, NUM_CLASSES)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

checkpoint = ModelCheckpoint('traffic_model.h5', save_best_only=True)
model.fit(X_train, y_train, epochs=10, validation_data=(X_val, y_val), callbacks=[checkpoint])