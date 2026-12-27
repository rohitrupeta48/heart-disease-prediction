# Heart Disease Prediction App

A minimalist Flask web application that predicts heart-disease risk from
clinical measurements. The interface uses Bootstrap 5 and a responsive,
custom design.

> **Educational use only:** This application is not a medical diagnostic tool.
> Predictions must not replace advice from a qualified healthcare professional.

## Features

- Responsive Bootstrap 5 interface
- Server-side input validation
- Preprocessing with the saved `StandardScaler`
- SVM-based heart-disease prediction
- Clear positive and negative result states
- Persistent form values after submission
- Minimal, accessible styling

## Model Files

The application expects these files in the project root:

| File | Purpose |
| --- | --- |
| `SVM_heart.pkl` | Trained SVM classifier |
| `scaler.pkl` | Fitted `StandardScaler` |
| `columns.pkl` | Ordered model feature columns |

The model uses 15 features:

- Age
- Sex
- Resting blood pressure
- Cholesterol
- Fasting blood sugar over 120 mg/dL
- Maximum heart rate
- Exercise-induced angina
- ST depression (`Oldpeak`)
- Chest pain type
- Resting ECG
- ST slope

Categorical values are encoded in the application before prediction.

## Project Structure

```text
heart-disease-flask/
├── app.py
├── requirements.txt
├── SVM_heart.pkl
├── scaler.pkl
├── columns.pkl
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## Local Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
```

### 2. Activate it

macOS or Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
flask --app app run
```

Open <http://127.0.0.1:5000> in a browser.

## How It Works

1. The Flask route receives the form values.
2. Numeric values are validated and converted to finite numbers.
3. Categorical values are converted to the model's encoded representation.
4. Age, resting blood pressure, cholesterol, maximum heart rate, and
   `Oldpeak` are transformed using `scaler.pkl`.
5. The ordered feature set is passed to `SVM_heart.pkl`.
6. The app displays either a positive or negative prediction result.

## Dependencies

- Flask
- pandas
- scikit-learn
- joblib

The Bootstrap stylesheet is loaded from the Bootstrap CDN, so an internet
connection is required for the hosted stylesheet.
