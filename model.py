from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
import os

Data_Path = 'dataset/'
num_classes = len(os.listdir(Data_Path))

# Разные генераторы для train и validation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2  # 20% на валидацию
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# ВАЖНО: разные subset для train и validation!
train_data = train_datagen.flow_from_directory(
    Data_Path,
    target_size=(128, 128),
    batch_size=16,  # уменьшил batch size
    class_mode='categorical',
    subset='training',  # ТРЕНИРОВОЧНЫЕ данные
    shuffle=True
)

val_data = val_datagen.flow_from_directory(
    Data_Path,
    target_size=(128, 128),
    batch_size=16,
    class_mode='categorical',
    subset='validation',  # ВАЛИДАЦИОННЫЕ данные
    shuffle=False
)

# Проверяем, что нет пересечений
train_files = set(train_data.filenames)
val_files = set(val_data.filenames)
print(f"Train files: {len(train_files)}, Val files: {len(val_files)}")
print(f"Common files: {len(train_files.intersection(val_files))}")

# Transfer Learning с замороженными весами
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(128, 128, 3)
)
base_model.trainable = False  # Не обучаем базовые слои

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callback для ранней остановки
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# Обучаем
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=[early_stop],
    verbose=1
)

# Тестируем на валидационных данных
test_loss, test_accuracy = model.evaluate(val_data)
print(f'Реальная точность на валидации: {test_accuracy:.4f}')

# Проверяем предсказания на нескольких примерах
print("\nПроверка предсказаний:")
val_data.reset()  # Сбрасываем генератор
X_batch, y_batch = next(val_data)
predictions = model.predict(X_batch)

print("Предсказанные классы:", np.argmax(predictions, axis=1)[:10])
print("Реальные классы:", np.argmax(y_batch, axis=1)[:10])