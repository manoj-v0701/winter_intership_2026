import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Global variables
model = None
data = None
feature_columns = []
target_column = "Outcome"

# -----------------------------
# Upload and analyse CSV
# -----------------------------
def upload_csv():

    global data, model, feature_columns

    file_path = filedialog.askopenfilename(
        filetypes=[("CSV Files", "*.csv")]
    )

    if not file_path:
        return

    try:
        data = pd.read_csv(file_path)
        model = None

        messagebox.showinfo(
            "Success",
            "CSV file uploaded successfully!"
        )

        analyse_data()

    except Exception as e:
        messagebox.showerror("Error", str(e))


# -----------------------------
# Analyse dataset
# -----------------------------
def analyse_data():

    global data

    if data is None:
        return

    output_text.delete("1.0", tk.END)

    output_text.insert(
        tk.END,
        "DIABETES DATASET ANALYSIS\n"
    )

    output_text.insert(
        tk.END,
        "\nDataset Shape: " + str(data.shape)
    )

    output_text.insert(
        tk.END,
        "\n\nColumn Names:\n" + str(list(data.columns))
    )

    output_text.insert(
        tk.END,
        "\n\nMissing Values:\n" + str(data.isnull().sum())
    )

    output_text.insert(
        tk.END,
        "\n\nDataset Statistics:\n" +
        str(data.describe())
    )

    if target_column in data.columns:
        output_text.insert(
            tk.END,
            "\n\nDiabetes Count:\n" +
            str(data[target_column].value_counts())
        )


# -----------------------------
# Show graph
# -----------------------------
def show_graph():

    if data is None:
        messagebox.showwarning(
            "Warning", "Upload CSV first"
        )
        return

    if target_column not in data.columns:
        messagebox.showerror(
            "Error", "Target column not found"
        )
        return

    counts = data[target_column].value_counts().sort_index()

    plt.figure(figsize=(7, 5))
    counts.plot(kind="bar")

    plt.title("Diabetes Patient Analysis")
    plt.xlabel("Outcome (0 = No, 1 = Yes)")
    plt.ylabel("Number of Patients")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


# -----------------------------
# Train ML model
# -----------------------------
def train_model():

    global model, feature_columns

    if data is None:
        messagebox.showwarning(
            "Warning", "Upload CSV first"
        )
        return

    if target_column not in data.columns:
        messagebox.showerror(
            "Error",
            "Change target_column to your CSV target column."
        )
        return

    try:
        # Convert columns to numeric
        df = data.copy()

        y = pd.to_numeric(
            df[target_column], errors="coerce"
        )

        X = df.drop(columns=[target_column])
        X = X.apply(pd.to_numeric, errors="coerce")

        # Remove rows with missing target values
        valid = y.notna()
        X = X.loc[valid]
        y = y.loc[valid]

        # Remove rows with invalid target labels
        valid = y.isin([0, 1])
        X = X.loc[valid]
        y = y.loc[valid]

        # Remove columns containing no usable data
        X = X.dropna(axis=1, how="all")

        feature_columns = list(X.columns)

        if len(feature_columns) == 0:
            raise ValueError("No usable feature columns found.")

        if y.nunique() != 2:
            raise ValueError("Dataset must contain both target classes 0 and 1.")

        if y.value_counts().min() < 2:
            raise ValueError("Need at least two samples in each class.")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        # Build ML pipeline
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000))
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        output_text.insert(
            tk.END,
            "\n\nMODEL TRAINING COMPLETED"
        )

        output_text.insert(
            tk.END,
            f"\nAccuracy: {accuracy * 100:.2f}%"
        )

        output_text.insert(
            tk.END,
            "\n\nConfusion Matrix:\n" +
            str(confusion_matrix(y_test, predictions))
        )

        messagebox.showinfo(
            "Training Completed",
            f"Model Accuracy: {accuracy * 100:.2f}%"
        )

    except Exception as e:
        model = None
        messagebox.showerror("Training Error", str(e))


# -----------------------------
# Predict diabetes
# -----------------------------
def predict_diabetes():

    if model is None:
        messagebox.showwarning(
            "Warning", "Train the model first"
        )
        return

    try:
        values = []

        for entry in entries:
            value = entry.get().strip()

            if value == "":
                raise ValueError("Fill all input fields.")

            values.append(float(value))

        patient = pd.DataFrame(
            [values],
            columns=feature_columns
        )

        prediction = model.predict(patient)[0]

        probability = model.predict_proba(patient)[0]

        positive_index = list(model.classes_).index(1)

        risk = probability[positive_index] * 100

        if prediction == 1:
            result = "Diabetes Predicted: YES"
        else:
            result = "Diabetes Predicted: NO"

        messagebox.showinfo(
            "Prediction Result",
            f"{result}\nEstimated model probability: {risk:.2f}%"
        )

    except Exception as e:
        messagebox.showerror("Input Error", str(e))


# -----------------------------
# GUI design
# -----------------------------
root = tk.Tk()

root.title("Diabetes Prediction System")
root.geometry("850x750")
root.configure(bg="#eaf2f8")

title = tk.Label(
    root,
    text="DIABETES PREDICTION SYSTEM",
    font=("Arial", 20, "bold"),
    bg="#eaf2f8",
    fg="#154360"
)

title.pack(pady=15)

upload_button = tk.Button(
    root,
    text="Upload CSV Dataset",
    command=upload_csv,
    width=25,
    bg="#2874a6",
    fg="white"
)

upload_button.pack(pady=5)

analyse_button = tk.Button(
    root,
    text="Analyse Dataset",
    command=analyse_data,
    width=25
)

analyse_button.pack(pady=5)

graph_button = tk.Button(
    root,
    text="Show Diabetes Graph",
    command=show_graph,
    width=25
)

graph_button.pack(pady=5)

train_button = tk.Button(
    root,
    text="Train Machine Learning Model",
    command=train_model,
    width=25,
    bg="#239b56",
    fg="white"
)

train_button.pack(pady=5)

# Patient input section
input_title = tk.Label(
    root,
    text="Enter Patient Details",
    font=("Arial", 15, "bold"),
    bg="#eaf2f8"
)

input_title.pack(pady=10)

entries = []

# Default fields for Pima Indians Diabetes dataset
default_features = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

for feature in default_features:

    frame = tk.Frame(root, bg="#eaf2f8")
    frame.pack(pady=2)

    label = tk.Label(
        frame,
        text=feature,
        width=25,
        anchor="w",
        bg="#eaf2f8"
    )

    label.pack(side="left")

    entry = tk.Entry(frame, width=20)
    entry.pack(side="left")

    entries.append(entry)


def update_prediction_fields():

    global entries

    for widget in input_frame.winfo_children():
        widget.destroy()

    entries.clear()

    if not feature_columns:
        return

    for feature in feature_columns:

        frame = tk.Frame(input_frame, bg="#eaf2f8")
        frame.pack(pady=2)

        tk.Label(
            frame,
            text=feature,
            width=30,
            anchor="w",
            bg="#eaf2f8"
        ).pack(side="left")

        entry = tk.Entry(frame, width=20)
        entry.pack(side="left")

        entries.append(entry)


input_frame = tk.Frame(root, bg="#eaf2f8")
input_frame.pack()

predict_button = tk.Button(
    root,
    text="Predict Diabetes",
    command=predict_diabetes,
    width=25,
    bg="#cb4335",
    fg="white"
)

predict_button.pack(pady=15)

output_text = tk.Text(
    root,
    height=12,
    width=95
)

output_text.pack(pady=10)

root.mainloop()