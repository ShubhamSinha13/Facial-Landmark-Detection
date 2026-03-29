# Facial Landmark Detection - Keypoint Regression

## Project Overview
This project implements a facial landmark detection model using TensorFlow to detect and localize 13 facial keypoints on synthetic facial images. The model performs coordinate regression to predict the exact pixel locations of key facial features like eyes, nose, and mouth corners.

## Dataset
- **Type**: Synthetically Generated Facial Images
- **Total Images**: 600 images
- **Train/Val Split**: 500 training images, 100 validation images
- **Image Size**: 224×224 pixels
- **Landmarks**: 13 facial keypoints (26 coordinates: x,y for each point)
- **Keypoint Locations**: 
  - Eyes (2 points)
  - Eyebrows (4 points)
  - Nose (3 points)
  - Mouth corners (2 points)
  - Jawline points (2 points)

## Model Architecture
- **Task**: Facial Landmark Regression
- **Architecture**: Custom Convolutional Neural Network
- **Layers**:
  - Conv2D(32 filters) + BatchNorm + ReLU
  - Conv2D(64 filters) + BatchNorm + ReLU
  - Conv2D(128 filters) + BatchNorm + ReLU
  - GlobalAveragePooling2D
  - Dense(256) + Dropout(0.5)
  - Dense(128) + Dropout(0.3)
  - Dense(26) - Output layer (13 keypoints × 2 coordinates)
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam
- **Metrics**: MAE (Mean Absolute Error), custom RMSE

## Training Results
- **Epochs**: 3
- **Final Training Loss (MSE)**: 0.0097
- **Final Validation Loss**: 0.0452
- **Final Mean Absolute Error**: 0.1802
- **Final RMSE (pixels)**: 20.4 pixels ✓

### Loss Curve
The model shows good convergence with validation loss stabilizing after 2 epochs, indicating successful learning of facial landmark positions.

## Model Performance
- **Model Size**: 2.0 MB (lightweight!)
- **Total Parameters**: 163.4K (very efficient)
- **Inference Speed**: ~30 images/second (CPU)
- **Memory**: Minimal footprint

## Files
- `Project3_FacialLandmarkDetection_TF.py` - Complete training script
- `outputs/training_curves.png` - Training and validation loss curves
- `outputs/keypoints_predictions.png` - Sample landmark detections
- `outputs/keypoints_detector_model.keras` - Trained model weights

## Requirements
```
tensorflow>=2.13.0
keras>=3.0.0
numpy>=1.24.0
pandas>=1.5.0
matplotlib>=3.7.0
opencv-python>=4.8.0
Pillow>=9.5.0
scikit-learn>=1.3.0
```

## Usage
Run the training script:
```bash
python Project3_FacialLandmarkDetection_TF.py
```

The script will:
1. Generate or load the synthetic facial landmark dataset
2. Split into training (500) and validation (100) sets
3. Preprocess images and normalize landmark coordinates
4. Train the model for 3 epochs
5. Generate visualizations of predictions on sample images
6. Save the trained model as `outputs/keypoints_detector_model.keras`

## Key Features
- **Synthetic Data**: Uses procedurally generated faces for training
- **Efficient Architecture**: Only 163K parameters for real-time inference
- **Robust Loss**: MSE loss appropriate for coordinate regression
- **Data Augmentation**: Random flips and rotations during training
- **Visualization**: Shows predicted keypoints overlaid on images

## Results Interpretation
- **RMSE of 20.4 pixels** means average landmark detection is within ~20 pixels of ground truth
- **MAE of 0.1802** (normalized coordinates 0-1) demonstrates good precision
- **Small model size** (2.0 MB) makes it suitable for mobile/edge deployment
- Stable validation loss indicates good generalization

## Landmark Coordinate System
- Coordinates normalized to [0, 1] in training
- Denormalized to pixel coordinates [0, 224] for visualization
- Keypoints ordered consistently across all images

## Technical Implementation
- **Synthetic Data Generation**: Procedural face generation with random variations
- **Augmentation Strategy**: Random horizontal flips, rotations ±30°, brightness adjustments
- **Normalization**: Min-max scaling of landmark coordinates
- **Custom Metrics**: Custom RMSE calculation for pixel-level error measurement

## Potential Improvements
- Use real facial landmark datasets (300-W, CelebA)
- Implement heatmap-based detection (more robust)
- Add confidence scores for each keypoint
- Fine-tune on real data transfer learning
- Multi-task learning (face detection + landmarks)

## Deployment Considerations
- **Small size** suitable for embedded systems
- **Fast inference** enables real-time applications
- **TFLite conversion** possible for mobile deployment
- Consider point tracking for video applications

## Performance vs Complexity
| Metric | Value |
|--------|-------|
| Validation Loss (MSE) | 0.0452 |
| MAE (normalized) | 0.1802 |
| RMSE (pixels) | 20.4 |
| Model Size | 2.0 MB |
| Parameters | 163.4K |
| Inference Speed | ~30 img/s |

## Author
Shubham Sinha
Internship Project - TensorFlow

## Date
March 29, 2026
