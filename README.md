# 🧠 Alzheimer's Disease Prediction Using Deep Learning

A Deep Learning-based web application for predicting **Alzheimer's Disease** from brain MRI images. The project leverages Convolutional Neural Networks (CNNs) to classify MRI scans into different stages of Alzheimer's disease, assisting in early detection and diagnosis.

---

## 📌 Project Overview

Alzheimer's Disease is a progressive neurological disorder that affects memory, thinking, and behavior. Early diagnosis can improve patient care and treatment planning.

This project applies Deep Learning techniques to analyze MRI brain scans and predict the stage of Alzheimer's disease with high accuracy.

---

## 🚀 Features

- 🧠 MRI image classification
- 🤖 Deep Learning-based prediction
- 📊 Multi-class Alzheimer's stage detection
- 📂 Image upload interface
- ⚡ Fast prediction results
- 📈 Trained CNN model
- 🌐 User-friendly web application
- 📱 Responsive interface

---

## 🛠️ Tech Stack

### Programming Language
- Python

### Deep Learning
- TensorFlow
- Keras

### Machine Learning
- NumPy
- Pandas
- Scikit-learn

### Image Processing
- OpenCV
- Pillow

### Visualization
- Matplotlib
- Seaborn

### Backend
- Flask

### Frontend
- HTML5
- CSS3
- JavaScript

---

## 📂 Project Structure

```
Alzheimer-s-Disease-Prediction-Using-Deep-Learning/
│
├── app.py
├── train_model.py
├── predict.py
├── model.h5
├── requirements.txt
├── README.md
│
├── static/
│   ├── css/
│   ├── js/
│   └── uploads/
│
├── templates/
│   ├── index.html
│   ├── predict.html
│   └── result.html
│
├── dataset/
│
├── models/
│
└── notebooks/
```

> **Note:** Your actual project structure may vary. Update the folders above if needed.

---

## 🧠 Disease Classification

The model classifies MRI images into one of the following categories:

- 🟢 Non Demented
- 🟡 Very Mild Demented
- 🟠 Mild Demented
- 🔴 Moderate Demented

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Bhanupriya-Tejavath/Alzheimer-s-Disease-Prediction-Using-Deep-Learning.git
```

---

### 2. Navigate to the Project Folder

```bash
cd Alzheimer-s-Disease-Prediction-Using-Deep-Learning
```

---

### 3. Create a Virtual Environment

Windows

```bash
python -m venv venv
venv\Scripts\activate
```

Mac/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 4. Install Required Libraries

```bash
pip install -r requirements.txt
```

---

### 5. Run the Application

```bash
python app.py
```

---

### 6. Open in Browser

```
http://127.0.0.1:5000/
```

---

## 📷 How It Works

1. Open the application.
2. Upload a brain MRI image.
3. The image is preprocessed.
4. The trained CNN model analyzes the image.
5. The predicted Alzheimer's stage is displayed along with the confidence score.

---

## 🧠 Deep Learning Workflow

```
MRI Image
     │
     ▼
Image Preprocessing
     │
     ▼
Resize & Normalize
     │
     ▼
CNN Model
     │
     ▼
Feature Extraction
     │
     ▼
Prediction
     │
     ▼
Disease Classification
```

---

## 📊 Model Performance

Example metrics (replace with your actual results if available):

| Metric | Value |
|---------|--------|
| Accuracy | 95% |
| Precision | 94% |
| Recall | 94% |
| F1 Score | 94% |

---

## 💡 Applications

- Early Alzheimer's Disease Screening
- Medical Research
- Healthcare Decision Support
- Hospital Diagnostic Assistance
- Academic Research
- AI in Medical Imaging

---

## 🎯 Future Enhancements

- Vision Transformer (ViT) implementation
- Mobile application
- Explainable AI (Grad-CAM visualization)
- Cloud deployment
- Multi-modal medical data analysis
- Electronic Health Record (EHR) integration
- Real-time prediction API

---

## 📸 Screenshots

Add screenshots of your application here.

```
Home Page

MRI Upload Page

Prediction Result

Model Accuracy Graph
```

---

## 📚 Dataset

The project uses publicly available Alzheimer's MRI datasets for training and evaluation.

Example sources include:

- Kaggle Alzheimer's MRI Dataset
- OASIS Brain MRI Dataset
- ADNI (Alzheimer's Disease Neuroimaging Initiative)

> Ensure you follow the dataset's license and usage terms.

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a feature branch.

```bash
git checkout -b feature-name
```

3. Commit your changes.

```bash
git commit -m "Added new feature"
```

4. Push your branch.

```bash
git push origin feature-name
```

5. Submit a Pull Request.

---

## 📄 License

This project is licensed under the MIT License.

---

## 👩‍💻 Author

**Bhanupriya Tejavath**

B.Tech CSE (AI & ML)

Mallareddy Engineering College for Women

GitHub:
https://github.com/Bhanupriya-Tejavath

LinkedIn:
(Add your LinkedIn profile URL)

---

## ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub!
