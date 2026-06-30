# Emotion Recognition from Speech - CodeAlpha Internship

##  Project Overview
This repository contains the source code for **Task 2: Emotion Recognition from Speech**, completed as part of the Machine Learning Internship at CodeAlpha. [cite_start]The objective of this project is to recognize human emotions from speech audio using deep learning and signal processing techniques[cite: 33, 34].

##  Objective
[cite_start]To predict categorical emotions (e.g., Happy, Sad, Angry, Neutral) by analyzing acoustic features[cite: 33, 34]. The project utilizes deep learning sequence models to capture the temporal dynamics of speech audio.

##  Technical Approach
* **Data:** A synthetic dataset of Mel-Frequency Cepstral Coefficients (MFCCs) was generated to simulate the spectral features typically extracted from datasets like RAVDESS or TESS[cite: 36, 37].
* **Model Architecture:** A 1D Convolutional Neural Network (CNN) built with TensorFlow/Keras, specifically chosen for its efficiency in handling sequential feature data[cite: 36].
* **Techniques Used:** Label encoding, one-hot encoding, Batch Normalization, Dropout for regularization, and Early Stopping to prevent overfitting.

## Evaluation Metrics
The model's performance was evaluated and visualized using:
* Overall Accuracy and Loss
* Precision, Recall, and F1-Score (per class)
* Confusion Matrix (Standard and Normalized)
* Training vs. Validation Learning Curves

## How to Run the Project
1. Clone this repository to your local machine.
2. Ensure you have the required libraries installed: `pip install tensorflow numpy scikit-learn matplotlib seaborn`
3. Run the Python script or Jupyter Notebook. The script will automatically generate the synthetic MFCC dataset, build the 1D CNN, train the model, and display the evaluation visualizations.
