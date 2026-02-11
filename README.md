import tensorflow as tf
from tensorflow.keras import layers, models, Input
from tensorflow.keras.optimizers import Adam
import numpy as np
import matplotlib.pyplot as plt
import os

import kagglehub

# Download latest version
path = kagglehub.dataset_download("tanlikesmath/the-oxfordiiit-pet-dataset")

print("Path to dataset files:", path)

def double_conv_block(x, n_filters):
    # Two 3x3 convolutions + ReLU + BatchNorm
    x = layers.Conv2D(n_filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(n_filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return x

def downsample_block(x, n_filters):
    f = double_conv_block(x, n_filters)
    p = layers.MaxPool2D(2)(f)
    return f, p

def upsample_block(x, conv_features, n_filters):
    # Upsample + concatenate skip connection
    x = layers.Conv2DTranspose(n_filters, 3, 2, padding="same")(x)
    x = layers.concatenate([x, conv_features])
    x = double_conv_block(x, n_filters)
    return x
def build_unet(input_shape=(128, 128, 1)):   # grayscale medical images often 1 channel
    inputs = Input(input_shape)
    # Encoder (downsampling)
    f1, p1 = downsample_block(inputs, 64)
    f2, p2 = downsample_block(p1,    128)
    f3, p3 = downsample_block(p2,    256)
    f4, p4 = downsample_block(p3,    512)

    # Bottleneck
    bottleneck = double_conv_block(p4, 1024)

    # Decoder (upsampling)
    u6 = upsample_block(bottleneck, f4, 512)
    u7 = upsample_block(u6,         f3, 256)
    u8 = upsample_block(u7,         f2, 128)
    u9 = upsample_block(u8,         f1, 64)

    # Output – 1 channel binary mask (sigmoid)
    outputs = layers.Conv2D(1, 1, padding="same", activation="sigmoid")(u9)

    model = models.Model(inputs, outputs, name="U-Net")
    return model

def dice_loss(y_true, y_pred):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + 1) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + 1)

# Create model
model = build_unet(input_shape=(128, 128, 1))
model.summary()

# Compile – Dice loss is very common in medical segmentation
model.compile(optimizer=Adam(learning_rate=1e-4),
              loss=dice_loss,
              metrics=['accuracy', tf.keras.metrics.MeanIoU(num_classes=2)])

print("U-Net model ready ✓")

# For demo – create dummy data (random shapes)
def generate_dummy_data(num_samples=100, size=128):
    images = np.random.rand(num_samples, size, size, 1).astype(np.float32)
    masks  = (images > 0.6).astype(np.float32)  # simple threshold mask
    return images, masks

x_train, y_train = generate_dummy_data(200)
x_val,   y_val   = generate_dummy_data(40)

print("Dummy data generated (replace with real pet images + masks)")



print("\nTraining U-Net...")
history = model.fit(x_train, y_train,
                    validation_data=(x_val, y_val),
                    epochs=20,
                    batch_size=8,
                    verbose=1)

                    def show_prediction(idx=0):
    pred = model.predict(x_val[idx:idx+1])[0]
    pred = (pred > 0.5).astype(np.float32)

    plt.figure(figsize=(12, 4))
    plt.subplot(1,3,1); plt.imshow(x_val[idx,:,:,0], cmap='gray'); plt.title("Input Image")
    plt.subplot(1,3,2); plt.imshow(y_val[idx,:,:,0], cmap='gray'); plt.title("Ground Truth Mask")
    plt.subplot(1,3,3); plt.imshow(pred[:,:,0], cmap='gray'); plt.title("Predicted Mask")
    plt.show()

show_prediction(5)

print("Practical 3 – U-Net segmentation completed!")
print("Homework: Replace dummy data with real medical dataset from Kaggle.")

import cv2
import numpy as np
import matplotlib.pyplot as plt

img_path = "/content/brain_tumor.jpg"   # put your real image name here

img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("Image not found. Check file path.")

img = cv2.resize(img, (128, 128))
img = img.astype(np.float32) / 255.0

# (128,128) → (128,128,1)
img = np.expand_dims(img, axis=-1)

# (128,128,1) → (1,128,128,1)
img_input = np.expand_dims(img, axis=0)

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.title("Input image")
plt.imshow(img.squeeze(), cmap="gray")
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Predicted mask")
plt.imshow(pred_mask[0].squeeze(), cmap="gray")
plt.axis("off")

plt.show()
