"""
Emotion Recognition from Speech Audio using Deep Learning
=========================================================
This notebook demonstrates building an emotion recognition system using synthetic MFCC features.
We use a 1D CNN architecture, which is effective for sequential audio feature data.

Author: Deep Learning Engineer
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Dense, Dropout, Flatten, BatchNormalization, Input
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)
print("-" * 60)

# =============================================================================
# STEP 1: SYNTHETIC DATA GENERATION & PREPROCESSING
# =============================================================================
"""
In real-world scenarios, MFCC features are extracted from audio files using libraries
like librosa. MFCCs capture the spectral characteristics of audio that are crucial
for speech and emotion recognition tasks.

Here we generate synthetic MFCC-like features:
- 1000 samples total
- 40 time steps (representing ~1 second of audio at typical frame rates)
- 13 MFCC coefficients (standard number capturing essential spectral information)
"""

# Configuration
NUM_SAMPLES = 1000
TIME_STEPS = 40       # Number of frames in each audio segment
NUM_FEATURES = 13     # Number of MFCC coefficients per frame
EMOTIONS = ['Happy', 'Sad', 'Angry', 'Neutral']
NUM_CLASSES = len(EMOTIONS)

print("Generating synthetic MFCC dataset...")
print(f"  - Samples: {NUM_SAMPLES}")
print(f"  - Time steps: {TIME_STEPS}")
print(f"  - MFCC features: {NUM_FEATURES}")
print(f"  - Emotion classes: {EMOTIONS}")

# Generate synthetic MFCC features with slight class-specific patterns
# This simulates how different emotions have different acoustic signatures
X_data = []
y_data = []

samples_per_class = NUM_SAMPLES // NUM_CLASSES

for idx, emotion in enumerate(EMOTIONS):
    # Each emotion gets a slightly different distribution to make the task learnable
    # Real MFCCs would have more complex, meaningful patterns
    base_mean = idx * 0.5  # Different baseline for each emotion
    base_std = 0.8 + idx * 0.1  # Slight variance differences
    
    for _ in range(samples_per_class):
        # Generate MFCC-like features with temporal structure
        sample = np.random.normal(loc=base_mean, scale=base_std, size=(TIME_STEPS, NUM_FEATURES))
        
        # Add some temporal dynamics (emotions have characteristic energy patterns)
        temporal_envelope = np.linspace(0.5 + idx * 0.1, 1.0 - idx * 0.05, TIME_STEPS)
        sample = sample * temporal_envelope[:, np.newaxis]
        
        X_data.append(sample)
        y_data.append(emotion)

X_data = np.array(X_data, dtype=np.float32)
y_data = np.array(y_data)

print(f"\nGenerated data shape: {X_data.shape}")
print(f"Labels shape: {y_data.shape}")

# -----------------------------------------------------------------------------
# Label Encoding: Convert string labels to integers
# -----------------------------------------------------------------------------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_data)

print(f"\nLabel mapping: {dict(zip(label_encoder.classes_, range(NUM_CLASSES)))}")

# -----------------------------------------------------------------------------
# One-Hot Encoding: Convert integer labels to categorical vectors
# Required for categorical crossentropy loss
# -----------------------------------------------------------------------------
y_onehot = to_categorical(y_encoded, num_classes=NUM_CLASSES)

print(f"One-hot encoded shape: {y_onehot.shape}")

# -----------------------------------------------------------------------------
# Train-Test Split: 80% training, 20% testing
# Stratified split ensures balanced class distribution in both sets
# -----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_onehot, 
    test_size=0.2, 
    random_state=42, 
    stratify=y_encoded
)

# Store integer labels for evaluation metrics
y_test_labels = np.argmax(y_test, axis=1)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# =============================================================================
# STEP 2: MODEL ARCHITECTURE - 1D CONVOLUTIONAL NEURAL NETWORK
# =============================================================================
"""
1D CNNs are excellent for sequential data like audio features because:
1. They can learn local temporal patterns through convolutional filters
2. They're computationally efficient compared to RNNs
3. They can capture hierarchical features through stacked layers

Architecture Overview:
- Conv1D layers: Extract temporal patterns from MFCC sequences
- BatchNormalization: Stabilizes training and enables higher learning rates
- MaxPooling1D: Reduces dimensionality while retaining important features
- Dropout: Prevents overfitting by randomly deactivating neurons
- Dense layers: Learn high-level representations for classification
"""

print("\n" + "=" * 60)
print("Building 1D CNN Model Architecture")
print("=" * 60)

model = Sequential([
    # Input layer explicitly defines the expected input shape
    Input(shape=(TIME_STEPS, NUM_FEATURES)),
    
    # First Convolutional Block
    # 64 filters learn 64 different temporal patterns
    # Kernel size 3 captures local dependencies across 3 time frames
    # ReLU activation introduces non-linearity
    Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),  # Normalizes activations for stable training
    MaxPooling1D(pool_size=2),  # Reduces sequence length by half
    Dropout(0.3),  # 30% dropout to prevent overfitting
    
    # Second Convolutional Block
    # 128 filters capture more complex, higher-level patterns
    Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.3),
    
    # Third Convolutional Block
    # Deepest layer learns the most abstract temporal representations
    Conv1D(filters=256, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.4),  # Higher dropout in deeper layers
    
    # Flatten: Convert 3D feature maps to 1D vector for dense layers
    Flatten(),
    
    # Fully Connected Layers
    # Dense layer combines all learned features for final classification
    Dense(128, activation='relu'),
    Dropout(0.5),  # Strong regularization before output
    
    # Output Layer
    # 4 neurons for 4 emotion classes
    # Softmax converts outputs to probability distribution
    Dense(NUM_CLASSES, activation='softmax')
])

# Compile the model
# - Categorical crossentropy: Standard loss for multi-class classification
# - Adam optimizer: Adaptive learning rate for efficient convergence
# - Accuracy metric: Easy-to-interpret performance measure
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
model.summary()

# =============================================================================
# STEP 3: MODEL TRAINING
# =============================================================================
"""
Training Configuration:
- 20 epochs: Sufficient for synthetic data; real data may need more
- Batch size 32: Good balance between gradient stability and speed
- Validation split 20%: Monitor for overfitting during training
- Early stopping: Halt training if validation loss stops improving
"""

print("\n" + "=" * 60)
print("Training the Model")
print("=" * 60)

# Early stopping prevents overfitting by monitoring validation loss
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,  # Stop if no improvement for 5 epochs
    restore_best_weights=True  # Use weights from best epoch
)

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,  # 20% of training data for validation
    callbacks=[early_stop],
    verbose=1
)

print("\nTraining completed!")

# =============================================================================
# STEP 4: MODEL EVALUATION
# =============================================================================
"""
Evaluation Metrics:
- Accuracy: Overall correctness (good for balanced datasets)
- Precision: Of predicted positives, how many are correct
- Recall: Of actual positives, how many were identified
- F1-Score: Harmonic mean of precision and recall
"""

print("\n" + "=" * 60)
print("Model Evaluation on Test Set")
print("=" * 60)

# Evaluate on test set
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")

# Generate predictions
y_pred_proba = model.predict(X_test, verbose=0)
y_pred_labels = np.argmax(y_pred_proba, axis=1)

# Classification Report
print("\n" + "-" * 60)
print("Classification Report")
print("-" * 60)
print(classification_report(
    y_test_labels, 
    y_pred_labels, 
    target_names=EMOTIONS,
    digits=4
))

# =============================================================================
# STEP 5: VISUALIZATION
# =============================================================================
"""
Two key visualizations:
1. Training curves: Show learning progress and detect overfitting
2. Confusion matrix: Reveal which emotions are confused with each other
"""

print("\n" + "=" * 60)
print("Generating Visualizations")
print("=" * 60)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Emotion Recognition Model - Training Analysis', fontsize=14, fontweight='bold')

# -----------------------------------------------------------------------------
# Plot 1: Training & Validation Accuracy
# -----------------------------------------------------------------------------
ax1 = axes[0, 0]
ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2, marker='o', markersize=4)
ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2, marker='s', markersize=4)
ax1.set_title('Model Accuracy Over Epochs', fontsize=12, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)
ax1.set_ylim([0, 1.05])

# -----------------------------------------------------------------------------
# Plot 2: Training & Validation Loss
# -----------------------------------------------------------------------------
ax2 = axes[0, 1]
ax2.plot(history.history['loss'], label='Training Loss', linewidth=2, marker='o', markersize=4, color='coral')
ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2, marker='s', markersize=4, color='teal')
ax2.set_title('Model Loss Over Epochs', fontsize=12, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

# -----------------------------------------------------------------------------
# Plot 3: Confusion Matrix
# -----------------------------------------------------------------------------
ax3 = axes[1, 0]
cm = confusion_matrix(y_test_labels, y_pred_labels)
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    xticklabels=EMOTIONS,
    yticklabels=EMOTIONS,
    ax=ax3,
    cbar_kws={'label': 'Count'}
)
ax3.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
ax3.set_xlabel('Predicted Emotion')
ax3.set_ylabel('True Emotion')

# -----------------------------------------------------------------------------
# Plot 4: Normalized Confusion Matrix (Percentage)
# Shows recall for each class
# -----------------------------------------------------------------------------
ax4 = axes[1, 1]
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(
    cm_normalized, 
    annot=True, 
    fmt='.2%', 
    cmap='Greens',
    xticklabels=EMOTIONS,
    yticklabels=EMOTIONS,
    ax=ax4,
    cbar_kws={'label': 'Percentage'}
)
ax4.set_title('Normalized Confusion Matrix (Recall per Class)', fontsize=12, fontweight='bold')
ax4.set_xlabel('Predicted Emotion')
ax4.set_ylabel('True Emotion')

plt.tight_layout()
plt.show()

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"""
Model Architecture: 1D CNN with 3 convolutional blocks
  - Conv1D layers: 64 → 128 → 256 filters
  - Regularization: BatchNorm + Dropout (30-50%)
  - Output: Softmax over {NUM_CLASSES} emotion classes

Training Configuration:
  - Optimizer: Adam
  - Loss: Categorical Crossentropy
  - Epochs trained: {len(history.history['accuracy'])}
  
Final Performance:
  - Test Accuracy: {test_accuracy * 100:.2f}%
  - Test Loss: {test_loss:.4f}

Note: This model was trained on synthetic data. For real-world 
emotion recognition, use actual speech datasets (RAVDESS, TESS, 
IEMOCAP) and extract MFCCs using librosa.
""")
