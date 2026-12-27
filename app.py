from pathlib import Path
import math

from flask import Flask, render_template, request
from joblib import load
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)


def load_pickle(filename):
    return load(BASE_DIR / filename)


model = load_pickle("SVM_heart.pkl")
scaler = load_pickle("scaler.pkl")
columns = load_pickle("columns.pkl")


def parse_number(form, name, label):
    value = form.get(name, "").strip()
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"{label} must be a number.")
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def parse_choice(form, name, label, choices):
    value = form.get(name)
    if value not in choices:
        raise ValueError(f"Please select a valid {label}.")
    return value


def build_features(form):
    age = parse_number(form, "age", "Age")
    sex = parse_choice(form, "sex", "sex", {"0", "1"})
    resting_bp = parse_number(form, "resting_bp", "Resting blood pressure")
    cholesterol = parse_number(form, "cholesterol", "Cholesterol")
    fasting_bs = parse_choice(
        form, "fasting_bs", "fasting blood sugar", {"0", "1"}
    )
    max_hr = parse_number(form, "max_hr", "Maximum heart rate")
    exercise_angina = parse_choice(
        form, "exercise_angina", "exercise-induced angina", {"0", "1"}
    )
    oldpeak = parse_number(form, "oldpeak", "ST depression")
    chest_pain = parse_choice(
        form, "chest_pain", "chest pain type", {"ASY", "ATA", "NAP", "TA"}
    )
    resting_ecg = parse_choice(
        form, "resting_ecg", "resting ECG", {"LVH", "Normal", "ST"}
    )
    st_slope = parse_choice(
        form, "st_slope", "ST slope", {"Down", "Flat", "Up"}
    )

    values = {
        "Age": age,
        "is_Female": int(sex),
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": int(fasting_bs),
        "MaxHR": max_hr,
        "ExerciseAngina": int(exercise_angina),
        "Oldpeak": oldpeak,
        "ChestPainType_ATA": int(chest_pain == "ATA"),
        "ChestPainType_NAP": int(chest_pain == "NAP"),
        "ChestPainType_TA": int(chest_pain == "TA"),
        "RestingECG_Normal": int(resting_ecg == "Normal"),
        "RestingECG_ST": int(resting_ecg == "ST"),
        "ST_Slope_Flat": int(st_slope == "Flat"),
        "ST_Slope_Up": int(st_slope == "Up"),
    }

    scaled = scaler.transform(
        pd.DataFrame(
            [[age, resting_bp, cholesterol, max_hr, oldpeak]],
            columns=scaler.feature_names_in_,
        )
    )
    (
        values["Age"],
        values["RestingBP"],
        values["Cholesterol"],
        values["MaxHR"],
        values["Oldpeak"],
    ) = scaled[0]

    return pd.DataFrame([values], columns=columns)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            features = build_features(request.form)
            prediction = int(model.predict(features)[0])
        except ValueError as exc:
            error = str(exc)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        form=request.form,
    )


if __name__ == "__main__":
    app.run(debug=True)
