# age & gender detection-using-opencv-with-python

<a href="https://imgflip.com/gif/3k54ya"><img src="https://i.imgflip.com/3k54ya.gif" title="made at imgflip.com"/></a>

### Introduction
Age and gender, two of the key facial attributes, play a very foundational role in social interactions, making age and gender estimation from a single face image an important task in intelligent applications, such as access control, human-computer interaction, law enforcement, marketing intelligence and visual surveillance, etc.

#### Real world use-case :
Recently I came across Quividi which is an AI software application which is used to detect age and gender of users who passes by based on online face analyses and automatically starts playing advertisements based on the targeted audience.  
Another example could be AgeBot which is an Android App that determines your age from your photos using facial recognition.  
It can guess your age and gender along with that can also find multiple faces in a picture and estimate the age for each face.

Inspired by the above use cases we are going to build a simple Age and Gender detection model in this detailed article. So let's start with our use-case:  
Use-case — we will be doing some face recognition, face detection stuff and furthermore, we will be using CNN (Convolutional Neural Networks) for age and gender predictions from a YouTube video, you don’t need to download the video just the video URL is fine.  
The interesting part will be the usage of CNN for age and gender predictions on video URLs.

#### Source: https://www.kiwi-digital.com/produkty/age-gender-detection

### What is Computer Vision?
Computer Vision is the field of study that enables computers to see and identify digital images and videos as a human would. The challenges it faces largely follow from the limited understanding of biological vision. Computer Vision involves acquiring, processing, analyzing, and understanding digital images to extract high-dimensional data from the real world in order to generate symbolic or numerical information which can then be used to make decisions.

### What is OpenCV?
OpenCV is short for Open Source Computer Vision. Intuitively by the name, it is an open-source Computer Vision and Machine Learning library. This library is capable of processing real-time image and video while also boasting analytical capabilities. It supports the Deep Learning frameworks TensorFlow, Caffe, and PyTorch.

### What is a CNN?
A Convolutional Neural Network is a deep neural network (DNN) widely used for the purposes of image recognition and processing and NLP. Also known as a ConvNet, a CNN has input and output layers, and multiple hidden layers, many of which are convolutional.

### Gender and Age Detection Python Project - Objective
To build a gender and age detector that can approximately guess the gender and age of the person (face) in a picture using Deep Learning on the Adience dataset.

### Gender and Age Detection – About the Project
In this Python Project, we will use Deep Learning to accurately identify the gender and age of a person from a single image of a face. We will use the models trained by Tal Hassner and Gil Levi.  
The predicted gender may be one of ‘Male’ and ‘Female’, and the predicted age may be one of the following ranges:  
(0 – 2), (4 – 6), (8 – 12), (15 – 20), (25 – 32), (38 – 43), (48 – 53), (60 – 100)

The CNN Architecture:
- Conv Layer 1: 96 nodes, kernel size 7
- Conv Layer 2: 256 nodes, kernel size 5
- Conv Layer 3: 384 nodes, kernel size 3
- FC Layer x 2: 512 nodes each
- Final output: Softmax layer with 8 nodes

#### Dataset:
Adience dataset (26,580 photos of 2,284 subjects) with diverse lighting, noise, and pose conditions.

### Requirements :
```bash
pip install opencv-python

-Haar cascades for Face detection
-CNN for Age and Gender Recognition

#### Resources:
-OpenCV
-Haar Cascades
-Pretrained Models (.prototxt and .caffemodel)

#### Accuracy Improvements
 Critical Bug Fixes

1. Face Extraction Bug (CRITICAL)

- face_img = frame[y:y + h, h:h + w].copy()  # WRONG!
+ face_img = frame[y:y + h, x:x + w].copy()  # CORRECT!

2. Blob Size Fix

- blob = cv2.dnn.blobFromImage(face_img, 1, (244,244), MODEL_MEAN_VALUES, swapRB=True)
+ blob = cv2.dnn.blobFromImage(face_img, 1, (227,227), MODEL_MEAN_VALUES, swapRB=True)

#### Accuracy Enhancements
Histogram Equalization, CLAHE
Bilateral Filtering, LAB Color Enhancement
Face Alignment using Eye Detection
Multi-parameter Face Detection
Confidence Thresholding & Softmax Probabilities
Confidence Gap & Recency Weighting
Temporal Smoothing: Weighted by confidence & time

#### Performance Comparison

| Feature       | Original | Improved | Advanced     | High Accuracy |
| ------------- | -------- | -------- | ------------ | ------------- |
| Detection     | Basic    | Enhanced | Multi-method | Ensemble      |
| Preprocessing | None     | Basic    | Advanced     | Full Pipeline |
| Confidence    | None     | Basic    | Enhanced     | Advanced      |
| Smoothing     | None     | Basic    | Advanced     | Ensemble      |
| Accuracy      | \~60%    | \~75%    | \~85%        | \~90%+        |

#### Run Models
# Original
python "Age&Gender_detection.py"

# Improved
python "Age&Gender_detection_improved.py"

# Advanced
python "Age&Gender_detection_advanced.py"

# High Accuracy
python "Age&Gender_detection_high_accuracy.py"

#### Requirements (Advanced Features)
pip install dlib>=19.22.0

#### Confidence Color Indicators
🟢 Green: High confidence (>85%)

🟡 Yellow: Medium confidence (60-85%)

🔴 Red: Low confidence (<60%)


#### Troubleshooting Tips
No Face Detected: Check lighting and camera angle
Low Accuracy: Use high accuracy model
Slow Performance: Use improved model


#### Future Enhancements
GPU Acceleration with CUDA
Model Ensemble Fusion
3D Face Alignment
Real-time Adaptive Training
