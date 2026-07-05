# Violence Detection Using Optical Flow and Attention-Based Neural Network
## Overview

This project presents a lightweight video violence detection system that classifies surveillance videos as Violence or Non-Violence using motion-based features extracted from video frames. Instead of relying on computationally expensive deep CNNs or Transformers, the system uses Optical Flow, Motion Centroid Analysis, and an Attention-Based Neural Network to achieve efficient and accurate classification.

The model was developed using the RWF-2000 dataset and achieved a test accuracy of 83.25%.

## Features
Violence vs Non-Violence classification
Optical Flow-based motion analysis
Motion centroid extraction
Attention mechanism for adaptive feature weighting
Lightweight neural network architecture
Real-world surveillance dataset (RWF-2000)
Frame-wise prediction for near real-time detection
Performance evaluation using Accuracy, Precision, Recall, F1-score, and Confusion Matrix

## Dataset: RWF-2000 (Real World Fighting Dataset)

The dataset contains real-world surveillance videos categorized into:

Violence
Non-Violence

### Directory structure:

Link: https://drive.google.com/drive/folders/1l48EhW_sDhxZBg8KgwUueNabRFFL12oo?usp=sharing

RWF-2000/

  Train/
  
    Violence/ 
    
    NonViolence/
    
  Test/
  
    Violence/
    
    NonViolence/

    
## Project Pipeline

Input Video > Frame Extraction > Optical Flow (Farneback) > Motion Feature Extraction > Motion Centroid Extraction > Feature Normalization > Attention-Based Neural Network > Violence / Non-Violence Prediction


Demo: https://drive.google.com/file/d/1UIsfHtmoSyonygCBZWgIDESuzpZY74TJ/view?usp=sharing
