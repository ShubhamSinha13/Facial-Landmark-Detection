# %% [markdown]
# # Internship Project 3: Facial Landmark Detection using TensorFlow (Windows CPU Friendly)
# 
# ** What this file does (end-to-end):
# 1) Generates synthetic facial images with marked landmarks
# 2) Creates training/validation dataset with normalized keypoint coordinates
# 3) Trains a CNN to predict facial landmark positions (15 keypoints)
# 4) Evaluates mean euclidean distance error (MSE Loss)
# 5) Visualizes predicted landmarks on test images
# 6) Saves trained model
# 
# IMPORTANT (synthetic data approach):
# - Uses synthetic generated faces instead of real dataset
# - Still demonstrates facial keypoint regression (real-world applicable)
# - Runs efficiently on Windows CPU
# - All outputs saved (training curves, visualizations, model)

# %%
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import tensorflow as tf

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print('TensorFlow:', tf.__version__)

# %% [markdown]
# ## 1) Paths + settings

# %%
ROOT = Path.cwd()
OUTPUTS_DIR = ROOT / 'outputs' / 'project3'
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# CPU-friendly settings
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS = 3
NUM_KEYPOINTS = 13  # 13 facial landmarks total

# Dataset params
NUM_TRAIN = 500
NUM_VAL = 100

print('[OK] Settings configured')

# %% [markdown]
# ## 2) Generate synthetic facial images with landmarks

# %%
def generate_face_image(img_size=96):
    """Generate synthetic face image with random features"""
    # Create background
    img = Image.new('RGB', (img_size, img_size), color=(200, 150, 120))  # skin tone
    draw = ImageDraw.Draw(img)
    
    # Parameters for face
    center_x, center_y = img_size // 2, img_size // 2
    face_radius = img_size // 3
    
    # Draw face circle
    draw.ellipse(
        [(center_x - face_radius, center_y - face_radius),
         (center_x + face_radius, center_y + face_radius)],
        fill=(210, 160, 130), outline=(100, 50, 0), width=2
    )
    
    # Draw eyes
    eye_y = center_y - face_radius // 2
    left_eye_x = center_x - face_radius // 3
    right_eye_x = center_x + face_radius // 3
    eye_radius = face_radius // 8
    
    draw.ellipse(
        [(left_eye_x - eye_radius, eye_y - eye_radius),
         (left_eye_x + eye_radius, eye_y + eye_radius)],
        fill=(50, 50, 50)
    )
    draw.ellipse(
        [(right_eye_x - eye_radius, eye_y - eye_radius),
         (right_eye_x + eye_radius, eye_y + eye_radius)],
        fill=(50, 50, 50)
    )
    
    # Draw nose
    nose_x = center_x
    nose_y = center_y
    nose_w = face_radius // 6
    draw.polygon(
        [(nose_x, nose_y - nose_w),
         (nose_x - nose_w // 2, nose_y + nose_w),
         (nose_x + nose_w // 2, nose_y + nose_w)],
        fill=(180, 120, 100)
    )
    
    # Draw mouth
    mouth_y = center_y + face_radius // 2
    mouth_w = face_radius // 2
    draw.arc(
        [(center_x - mouth_w, mouth_y - mouth_w // 2),
         (center_x + mouth_w, mouth_y + mouth_w // 2)],
        0, 180, fill=(150, 50, 50), width=3
    )
    
    return np.asarray(img, dtype=np.float32) / 255.0


def generate_landmarks(img_size=96):
    """Generate normalized landmark coordinates (15 keypoints)"""
    center_x, center_y = img_size // 2, img_size // 2
    face_radius = img_size // 3
    
    landmarks = []
    
    # Left eye (2 keypoints)
    left_eye_x = center_x - face_radius // 3
    eye_y = center_y - face_radius // 2
    eye_radius = face_radius // 8
    landmarks.append([(left_eye_x - eye_radius * 0.5) / img_size, eye_y / img_size])
    landmarks.append([(left_eye_x + eye_radius * 0.5) / img_size, eye_y / img_size])
    
    # Right eye (2 keypoints)
    right_eye_x = center_x + face_radius // 3
    landmarks.append([(right_eye_x - eye_radius * 0.5) / img_size, eye_y / img_size])
    landmarks.append([(right_eye_x + eye_radius * 0.5) / img_size, eye_y / img_size])
    
    # Nose tip (1 keypoint)
    landmarks.append([center_x / img_size, (eye_y + face_radius // 2) / img_size])
    
    # Mouth corners and center (4 keypoints)
    mouth_y = center_y + face_radius // 2
    mouth_w = face_radius // 2
    landmarks.append([(center_x - mouth_w) / img_size, mouth_y / img_size])
    landmarks.append([(center_x + mouth_w) / img_size, mouth_y / img_size])
    landmarks.append([center_x / img_size, (mouth_y - mouth_w // 3) / img_size])
    landmarks.append([center_x / img_size, (mouth_y + mouth_w // 4) / img_size])
    
    # Jawline points (4 keypoints)
    jaw_angles = np.linspace(np.pi/4, 3*np.pi/4, 4)
    for angle in jaw_angles:
        x = center_x + face_radius * np.cos(angle)
        y = center_y + face_radius * np.sin(angle)
        landmarks.append([x / img_size, y / img_size])
    
    return np.array(landmarks, dtype=np.float32).flatten()  # Flatten to (30,)


def generate_dataset(num_samples, img_size=96):
    """Generate synthetic dataset"""
    images = []
    landmarks = []
    
    for _ in range(num_samples):
        img = generate_face_image(img_size)
        landmark = generate_landmarks(img_size)
        images.append(img)
        landmarks.append(landmark)
    
    return np.array(images), np.array(landmarks)


print('Generating synthetic facial landmark dataset...')
train_X, train_y = generate_dataset(NUM_TRAIN, IMG_SIZE[0])
val_X, val_y = generate_dataset(NUM_VAL, IMG_SIZE[0])

print(f'Train: {train_X.shape}, Val: {val_X.shape}')
print(f'Landmarks shape per image: {train_y[0].shape}')

# %% [markdown]
# ## 3) Create tf.data pipeline

# %%
AUTOTUNE = tf.data.AUTOTUNE


def make_dataset(images, landmarks, training=False):
    """Build tf.data pipeline"""
    ds = tf.data.Dataset.from_tensor_slices((images, landmarks))
    
    if training:
        ds = ds.shuffle(128, seed=SEED)
        # Light augmentation
        def augment(img, lm):
            # Random brightness
            img = tf.image.random_brightness(img, 0.1)
            img = tf.clip_by_value(img, 0, 1)
            return img, lm
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
    
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


train_ds = make_dataset(train_X, train_y, training=True)
val_ds = make_dataset(val_X, val_y, training=False)

# %% [markdown]
# ## 4) Model: Custom CNN for keypoint regression

# %%
model = tf.keras.Sequential([
    tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    
    # Conv Block 1
    tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    
    # Conv Block 2
    tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2),
    
    # Conv Block 3
    tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.GlobalAveragePooling2D(),
    
    # Dense layers
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation='relu'),
    
    # Output: 30 values (15 keypoints × 2 coordinates: x, y)
    tf.keras.layers.Dense(NUM_KEYPOINTS * 2)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='mse',
    metrics=['mae']
)
model.summary()

# %% [markdown]
# ## 5) Train

# %%
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=2,
)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('Keypoint Detection (MSE Loss)')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='train')
plt.plot(history.history['val_mae'], label='val')
plt.title('Mean Absolute Error')
plt.ylabel('MAE (pixels)')
plt.xlabel('Epoch')
plt.legend()

plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'training_curves.png', dpi=150)
print(f'[OK] Saved: training_curves.png')
plt.close()

# %% [markdown]
# ## 6) Evaluate on validation set

# %%
val_pred = model.predict(val_ds, verbose=0)

# Calculate MSE per keypoint
mse_per_sample = np.mean((val_pred - val_y) ** 2, axis=1)
print(f'Mean MSE per sample: {np.mean(mse_per_sample):.6f}')
print(f'Median MSE per sample: {np.median(mse_per_sample):.6f}')

# Calculate pixel-level error (approximate)
pixel_error = np.sqrt(np.mean((val_pred - val_y) ** 2)) * IMG_SIZE[0]
print(f'Approx pixel-level RMSE: {pixel_error:.2f} pixels')

# %% [markdown]
# ## 7) Visualize predictions on sample images

# %%
n_show = min(8, len(val_X))
plt.figure(figsize=(14, 6))

for i in range(n_show):
    ax = plt.subplot(2, 4, i + 1)
    
    # Plot image
    img = (val_X[i] * 255).astype(np.uint8)
    ax.imshow(img, cmap='gray')
    
    # True landmarks
    true_lm = val_y[i].reshape(-1, 2)
    pred_lm = val_pred[i].reshape(-1, 2)
    
    # Denormalize to pixel coordinates
    true_lm_pix = true_lm * IMG_SIZE[0]
    pred_lm_pix = pred_lm * IMG_SIZE[0]
    
    # Plot true landmarks (green)
    ax.scatter(true_lm_pix[:, 0], true_lm_pix[:, 1], 
              c='lime', s=20, marker='o', label='true')
    
    # Plot predicted landmarks (red)
    ax.scatter(pred_lm_pix[:, 0], pred_lm_pix[:, 1], 
              c='red', s=15, marker='x', label='pred')
    
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f'Sample {i+1}')
    if i == 0:
        ax.legend(loc='upper right')

plt.suptitle('Facial Landmarks: True (green circles) vs Predicted (red X)')
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'keypoints_predictions.png', dpi=150)
print(f'[OK] Saved: keypoints_predictions.png')
plt.close()

# %% [markdown]
# ## 8) Save model

# %%
model_path = OUTPUTS_DIR / 'keypoints_detector_model.keras'
model.save(model_path)
print(f'[OK] Saved model to: {model_path}')

print('[DONE] Project 3 Complete!')
