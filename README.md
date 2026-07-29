# Computer Vision Image Processing Library

A modular Computer Vision project built using **Python**, **OpenCV**, and **NumPy**. The project implements eight image processing and computer vision tasks through a reusable library architecture.

## Project Overview

This project demonstrates a modular approach to image processing by implementing all core algorithms inside a single reusable Python module (`computer_vision.py`). Each task imports the shared library, making the project clean, maintainable, and easy to extend.

The project covers classical computer vision techniques including image enhancement, feature matching, panorama stitching, stereo vision, and HDR imaging.

---

##  Features

- Modular and reusable architecture
- Built with OpenCV and NumPy
- Automatic image enhancement
- Document restoration
- Panorama generation
- Object recognition using SIFT
- Stereo depth estimation
- HDR image creation

---
---

# Tasks

## Task 1 – Selective Object Enhancement

Detects specific colored objects (red and yellow) and enhances them while blurring the background.

**Techniques**
- HSV Color Segmentation
- Morphological Operations
- Gaussian Blur
- Unsharp Masking

---

## Task 2 – X-Ray Image Enhancement

Compares three different sharpening pipelines for medical X-ray images.

### Pipelines

- CLAHE + Unsharp Mask
- Frequency Domain Enhancement (FFT)
- Gaussian + Sobel Enhancement

---

## Task 3 – Intelligent Auto Image Enhancement

Automatically analyzes image brightness and contrast before selecting the best enhancement technique.

Features include:

- Automatic brightness analysis
- Adaptive Gamma Correction
- CLAHE
- Contrast Enhancement

---

## Task 4 – Document Cleaning System

Restores degraded scanned documents using multiple preprocessing stages.

Pipeline:

- Background Removal
- Denoising
- CLAHE
- Adaptive Thresholding
- Connected Component Analysis

---

## Task 5 – Panorama Image Stitching

Generates a seamless panorama from two overlapping images.

Pipeline:

- Exposure Matching
- SIFT Feature Detection
- Feature Matching
- Homography Estimation
- Image Warping
- Seam Blending

---

## Task 6 – Transformed Object Recognition

Recognizes an object inside a scene despite rotation, scaling, and translation.

Techniques:

- SIFT
- Lowe Ratio Test
- RANSAC
- Homography

---

## Task 7 – Depth Approximation

Estimates relative scene depth from stereo image pairs.

Pipeline:

- Image Preprocessing
- Semi-Global Block Matching (SGBM)
- Disparity Map Generation
- Median Filtering
- MAGMA Color Mapping

---

## Task 8 – High Dynamic Range (HDR) Imaging

Creates an HDR image by combining multiple exposure images.

Pipeline:

- HDR Merging
- Reinhard Tone Mapping
- White Balance Correction
- Gamma Correction
- Image Sharpening

---

# Technologies Used

- Python 3
- OpenCV
- NumPy
- Jupyter Notebook

---

---

# Results

The project successfully demonstrates:

- Modular software design
- Reusable image processing functions
- Classical computer vision algorithms
- Automatic image enhancement
- Robust feature matching
- Panorama generation
- Stereo vision depth estimation
- HDR image synthesis

---

# Future Improvements

- Deep learning-based image enhancement
- Multi-image panorama stitching
- GPU acceleration
- Real-time video processing
- GUI application using PyQt or Streamlit

---



