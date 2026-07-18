<p align="center">
  <img src="assets/banner.png" alt="FreshScan-Pro Banner" width="100%">
</p>

<h1 align="center">🍎 FreshScan-Pro</h1>

<h3 align="center">
AI-Powered Fruit & Vegetable Freshness Detection using Deep Learning
</h3>

<p align="center">
An intelligent computer vision application that classifies fruits and vegetables as <b>Fresh</b> or <b>Rotten</b> using EfficientNetB0, while providing nutrition facts, storage recommendations, food safety guidance, and AI-powered explanations.
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

</p>

<p align="center">

![Model](https://img.shields.io/badge/Model-EfficientNetB0-2E7D32?style=for-the-badge)
![Transfer Learning](https://img.shields.io/badge/Transfer-Learning-success?style=for-the-badge)
![Accuracy](https://img.shields.io/badge/Validation_Accuracy-97.92%25-brightgreen?style=for-the-badge)
![Classes](https://img.shields.io/badge/Classes-28-blue?style=for-the-badge)

</p>

---

# 🌟 Why FreshScan-Pro?

FreshScan-Pro is an **end-to-end AI-powered computer vision application** designed to identify whether a fruit or vegetable is **Fresh** or **Rotten** from a single image.

Unlike traditional image classification projects, FreshScan-Pro goes beyond prediction by generating meaningful insights that help users make informed decisions about food quality.

The application combines **Transfer Learning**, **Fine-Tuning**, and a user-friendly **Streamlit interface** to deliver accurate real-time predictions with additional contextual information.

---

# ✨ Key Highlights

| Feature | Description |
|----------|-------------|
| 🧠 Deep Learning | Built using EfficientNetB0 with Transfer Learning |
| 🎯 High Accuracy | Achieved **97.92% Validation Accuracy** |
| 🍎 28 Classes | Detects 14 Fruits & Vegetables in Fresh and Rotten categories |
| ⚡ Real-Time Prediction | Instant inference through Streamlit |
| 🥗 Nutrition Insights | Displays nutritional information after prediction |
| 📦 Storage Recommendations | Suggests proper storage methods |
| ⚠️ Food Safety Guidance | Advises whether produce is safe to consume |
| 💡 AI Explanation | Explains prediction results in an easy-to-understand way |

---

# 📑 Table of Contents

- Project Overview
- Application Preview
- Model Architecture
- Model Performance
- Technology Stack
- Dataset
- Installation
- Usage
- Project Structure
- Future Roadmap
- Author
- License

---

# 🖥️ Application Preview

FreshScan-Pro provides a clean and intuitive interface where users can upload an image and receive an AI-powered freshness assessment within seconds.

---

## 🏠 Home Screen

<p align="center">
<img src="assets/home.png" alt="Home Screen" width="90%">
</p>

The homepage allows users to upload an image of a fruit or vegetable for instant freshness analysis.

---

## 🍏 Prediction Results

<table align="center">
<tr>
<td align="center">

### Fresh Produce

<img src="assets/fresh_prediction.png" width="95%">

</td>

<td align="center">

### Rotten Produce

<img src="assets/rotten_prediction.png" width="95%">

</td>
</tr>
</table>

After prediction, the application displays:

- ✅ Fresh / Rotten Classification
- 📊 Confidence Score
- 🥗 Nutrition Information
- 📦 Storage Recommendations
- ⚠️ Food Safety Guidance
- 💡 AI-generated Explanation

---

## ⚡ Real-Time Inference

<p align="center">
<img src="assets/demo.png" alt="Demo" width="90%">
</p>

The Streamlit application performs real-time inference using the trained EfficientNetB0 model and provides results within seconds.

---

# 🧠 System Architecture

<p align="center">
<img src="assets/architecture.png" alt="Architecture Diagram" width="100%">
</p>

FreshScan-Pro follows an end-to-end deep learning pipeline:

1. Image Upload
2. Image Preprocessing
3. Data Augmentation
4. Feature Extraction using EfficientNetB0
5. Global Average Pooling
6. Fine-Tuning
7. Classification Layer
8. Fresh/Rotten Prediction
9. AI-Powered Recommendation Engine

The model leverages **Transfer Learning** with EfficientNetB0, followed by **Fine-Tuning** of the final layers to improve feature extraction and overall classification performance.

---

# 📊 Model Performance

The final model was trained using Transfer Learning and Fine-Tuning to maximize classification accuracy while maintaining strong generalization on unseen validation images.

| Metric | Value |
|---------|-------|
| Base Model | EfficientNetB0 |
| Input Size | 224 × 224 |
| Dataset Classes | 28 |
| Epochs | 20 |
| Optimizer | Adam (Learning Rate = 0.0001) |
| Loss Function | Sparse Categorical Crossentropy |
| Validation Accuracy | **97.92%** |
| Validation Loss | **0.0643** |

### 🚀 Training Techniques

- ✅ Transfer Learning
- ✅ Fine-Tuning
- ✅ Data Augmentation
- ✅ Early Stopping
- ✅ Model Checkpointing
- ✅ ReduceLROnPlateau
- ✅ Learning Rate Scheduling

These techniques helped the model achieve high validation accuracy while reducing overfitting and improving robustness.

---

# 💻 Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python 3.10+ |
| Deep Learning Framework | TensorFlow, Keras |
| Base Model | EfficientNetB0 |
| Computer Vision | Transfer Learning, Fine-Tuning |
| Frontend | Streamlit |
| Image Processing | Pillow, NumPy |
| Data Visualization | Matplotlib |
| Model Optimization | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |
| Version Control | Git & GitHub |
| Development Environment | VS Code |

---

# 📂 Dataset

FreshScan-Pro was trained using the **Fruit Quality Dataset** available on Kaggle.

### Dataset Information

- 🍎 14 Fruits & Vegetables
- 🍏 Fresh and Rotten Categories
- 📦 Total Classes: **28**
- 🖼️ Image Size: **224 × 224**

The dataset includes images of multiple fruits and vegetables in both fresh and spoiled conditions, enabling the model to learn visual characteristics associated with food quality.

> **Dataset Source:**  
> https://www.kaggle.com/datasets/zlatan599/fruitquality1

> **Note:**  
> The dataset is **not included** in this repository due to its size. Please download it from Kaggle and place it inside the `dataset/` directory before training the model.

---

# ⚙️ Installation

## Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/FreshScan-Pro.git
cd FreshScan-Pro
```

## Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate the environment:

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Application

Since the trained model is included in this repository, you can launch the application directly without retraining.

Start the Streamlit application:

```bash
streamlit run app.py
```

Then open your browser and visit:

```
http://localhost:8501
```

Upload an image of a fruit or vegetable and let FreshScan-Pro analyze its freshness in real time.

---

# 📁 Project Structure

```text
FreshScan-Pro/
│
├── assets/
│   ├── banner.png
│   ├── architecture.png
│   ├── home.png
│   ├── fresh_prediction.png
│   ├── rotten_prediction.png
│   └── demo.png
│
├── dataset/
│
├── models/
│   └── best_model_v2.keras
│
├── app.py
├── train.py
├── fine_tune.py
├── evaluate.py
├── food_info.py
├── requirements.txt
├── LICENSE
├── README.md
└── .gitignore
```

---

# 🛣️ Future Roadmap

The project has been designed with scalability in mind. Planned future enhancements include:

- 📱 Mobile Application (Android & iOS)
- ☁️ Cloud Deployment using AWS / Azure / GCP
- 🎥 Real-Time Detection using Webcam
- 📦 Batch Image Prediction
- 🌍 Multi-language Support
- 🛒 Grocery Store Quality Monitoring
- 🤖 Object Detection for Multiple Fruits in a Single Image
- 📊 Analytics Dashboard for Freshness Trends

---

# 👩‍💻 Author

## P. Krutika

**B.Tech – Computer Science & Engineering (Data Science)**  
**Institute of Technical Education and Research (ITER), SOA University**

### Connect with me

- GitHub: https://github.com/pkrutika03
- LinkedIn: https://www.linkedin.com/in/pkrutika

---

# 📜 License

This project is licensed under the **MIT License**.

Feel free to use, modify, and distribute this project for educational and research purposes.

See the **LICENSE** file for more details.

---

# 🙏 Acknowledgements

Special thanks to:

- TensorFlow & Keras Team
- Streamlit
- Kaggle
- EfficientNet Research Team
- Open Source Community

The Fruit Quality Dataset used in this project is publicly available on Kaggle and belongs to its respective creator.

---

# ⭐ If You Like This Project

If you found this project useful or interesting:

⭐ Star this repository

🍴 Fork it

💡 Share your feedback

Contributions and suggestions are always welcome!

---

<p align="center">

## 🍎 FreshScan-Pro

### Smart Freshness Detection. Powered by AI.

Made with ❤️ using Python, TensorFlow and Streamlit.

</p>