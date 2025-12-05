import tensorflow as tf
from tensorflow.keras import layers, models # type: ignore

IMG_SIZE = 48   # pixels 48*48
BATCH = 64      # 64 images together for training

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/train",
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH,
    shuffle=True)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/test",
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH,
    shuffle=True)

norm = layers.Rescaling(1./255)  #../255 to normalize pixel values between 0 and 1   # pixels 0-255 converted to 0-1
train_ds = train_ds.map(lambda x, y: (norm(x), y))    # x is image and y is label
test_ds = test_ds.map(lambda x, y: (norm(x), y))  

model = models.Sequential([
    layers.Conv2D(64, (3,3), activation='relu', padding='same', input_shape=(48,48,1)), #conv2d used for image data
    layers.BatchNormalization(),
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),  # 64 filters of size 3x3
    layers.BatchNormalization(), # normalizes the activations of the previous layer at each batch
    layers.MaxPooling2D(2,2),   # maxpooling is used for downsampling..  # keep important features from feature map
    layers.Dropout(0.25),   # dropout to prevent overfitting  # only 75% of neurons are used in each iteration

    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),
    layers.Dropout(0.25),

    layers.Conv2D(256, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(256, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),
    layers.Dropout(0.25),

    layers.Flatten(),  # used to convert 2D matrix to 1D vector # fully connected layer # combine all layers
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(7, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])  # adam is an optimization algorithm # sparse_categorical_crossentropy is used for multi-class classification

history = model.fit(train_ds, validation_data=test_ds, epochs=20) # train_ds used for training the model for 20 epochs # validation_data is used to evaluate the model after each epoch

model.save("emotion_model.h5")
print("Model saved as emotion_model.h5")






