from PIL import Image
import tensorflow as tf
import cv2
import os
import matplotlib.pyplot as plt

Data_Path = 'dataset/'
num_classes = len(os.listdir(Data_Path))
class_mode = "binary" if num_classes == 2 else 'categorical'


def predict_img(img_path):
    if not os.path.exists(img_path):
        print("no path")
        return
    try:
        img = Image.open(img_path)
        img.verify()
    except(OSError, IOError):
        print('corrupted')
        return
    model = tf.keras.models.load_model('image_classifier.h5')
    img = cv2.imread(img_path)
    if img is None:
        print('unreadable')
        return
    img = cv2.resize(img, (128, 128,))
    img = img / 255
    img = tf.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_names = os.listdir(Data_Path)
    if class_mode == 'binary':
        predicted_class = class_names[int(bool(prediction[0] > 0.5))]
    else:
        predicted_class = class_names[tf.argmax(prediction, axis=-1).numpy()[0]]
    print('А под маской оказался:', predicted_class)

predict_img('.png')
