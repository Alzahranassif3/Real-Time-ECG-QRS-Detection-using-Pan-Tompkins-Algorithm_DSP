# Real-Time ECG QRS Detection (Pan-Tompkins Algorithm)

## 📖 Overview
This project implements a real-time QRS detection system for ECG signals using the Pan-Tompkins algorithm.

The system processes ECG signals through multiple DSP stages to accurately detect heartbeats (QRS complexes), even under noisy conditions.

## ⚙️ Technologies Used
- Digital Signal Processing (DSP)
- Python
- MIT-BIH Arrhythmia Database

## 🧩 Processing Pipeline
The algorithm consists of multiple stages:

1. Bandpass Filtering (5–15 Hz)
   - Removes noise and baseline wander

2. Differentiation
   - Enhances slope information of QRS complex

3. Squaring
   - Amplifies dominant peaks and suppresses noise

4. Moving Window Integration
   - Extracts waveform features (width + slope)

5. Adaptive Thresholding
   - Detects peaks dynamically based on signal conditions

## 🚀 Advanced Features
- Dual-threshold detection mechanism
- Search-back technique for missed beats
- LMS-based adaptive thresholding (enhanced version)
- Real-time implementation
- Noise-robust detection

## 📊 Results
- Achieved ~99.3% detection accuracy on MIT-BIH dataset
- Successfully detected QRS complexes under varying noise conditions
- Improved robustness using adaptive thresholding

## 📈 DSP Analysis
- Frequency response analysis
- Pole-zero plots
- Group delay analysis
- Filter design evaluation
