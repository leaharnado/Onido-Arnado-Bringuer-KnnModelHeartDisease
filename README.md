# ❤️ Heart Disease Prediction System using KNN and FastAPI

## 📌 Project Overview

The Heart Disease Prediction System is a Machine Learning-based web application designed to predict the possibility of heart disease using patient medical information. The system uses the K-Nearest Neighbors (KNN) algorithm to analyze health-related data and provide prediction results in real time.

This project was developed to demonstrate how Artificial Intelligence and Machine Learning can be applied in the healthcare field to support early disease detection and decision-making. The application combines a FastAPI backend, a trained machine learning model, and an interactive HTML frontend interface.

---

## 🚀 Features

The system includes the following features:

- Predicts possible heart disease based on patient information
- Uses the K-Nearest Neighbors (KNN) Machine Learning algorithm
- Interactive and responsive HTML user interface
- FastAPI backend for API handling
- Real-time prediction results
- Model saving using Pickle
- Data preprocessing and scaling using StandardScaler

---

## 🛠 Technologies Used

This project was built using the following technologies:

- Python for backend development
- FastAPI for API creation
- HTML, CSS, and JavaScript for frontend development
- Scikit-learn for Machine Learning
- Pandas for data handling and preprocessing
- Pickle for saving the trained model
- Uvicorn as the ASGI server

---

## 📂 Project Structure

The project contains the following important files and folders:

- `app.py` – FastAPI backend application
- `training_model.py` – Machine Learning model training script
- `index.html` – Frontend user interface
- `requirements.txt` – Python dependencies
- `Data/heart.csv` – Heart disease dataset
- `Model/heart_knn_model.pkl` – Saved trained model

---

## 🧠 Machine Learning Algorithm

The system uses the K-Nearest Neighbors (KNN) algorithm for classification. KNN works by identifying the nearest data points to determine whether a patient is likely to have heart disease or not.

The model tests multiple K values and automatically selects the best-performing K value based on accuracy results.

---

## 📊 Dataset Features

The dataset contains medical-related information such as:

- Age
- Sex
- Chest pain type
- Blood pressure
- Cholesterol level
- Fasting blood sugar
- ECG results
- Maximum heart rate
- Exercise-induced angina
- ST depression
- Slope value
- Number of major vessels
- Thalassemia

These features are used by the machine learning model to generate predictions.

---

## ⚙️ Installation Guide

To run the project locally, follow these steps:

1. Clone or download the repository.
2. Open the project folder in Visual Studio Code.
3. Create a virtual environment using:

```bash
python -m venv venv

🎬 **Watch the demo video: https://drive.google.com/file/d/1VMelTU7tQpUztw4V6EDHTbrRGjAHSytT/view?usp=drive_link
