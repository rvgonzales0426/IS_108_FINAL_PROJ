import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import matplotlib.pyplot as plt

# TensorFlow is optional; if it's not installed, ANN will be skipped.
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    TENSORFLOW_AVAILABLE = True
except Exception:
    Sequential = None
    Dense = None
    Dropout = None
    TENSORFLOW_AVAILABLE = False

# Global variables
df_train = None
df_test = None
target_col = None

X_train_df = None
y_train = None

preprocessor = None
y_label_map = None
final_model = None


APP_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = APP_DIR.parent
DEFAULT_DATASET_DIR = WORKSPACE_DIR / "Loan Dataset"


def _make_one_hot_encoder():
    # scikit-learn changed `sparse` -> `sparse_output` in newer versions.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

def load_file():
    global df_train, df_test

    initial_dir = str(DEFAULT_DATASET_DIR) if DEFAULT_DATASET_DIR.exists() else None
    file_path = filedialog.askopenfilename(
        initialdir=initial_dir,
        filetypes=[("CSV Files", "*.csv")],
    )
    if file_path:
        loaded = pd.read_csv(file_path)

        # Heuristic: treat as training data if it contains the default target.
        # Otherwise, treat as test/unlabeled data.
        if "Loan_Status" in loaded.columns:
            df_train = loaded
            dataset_kind = "TRAIN"
        else:
            df_test = loaded
            dataset_kind = "TEST"

        text.delete("1.0", tk.END)
        text.insert(tk.END, f"Loaded {dataset_kind} dataset: {Path(file_path).name}\n")
        text.insert(tk.END, f"Shape: {loaded.shape}\n\n")
        text.insert(tk.END, str(loaded.head()))

        # Helpful default for this specific loan dataset
        if "Loan_Status" in loaded.columns:
            target_entry.delete(0, tk.END)
            target_entry.insert(0, "Loan_Status")

def preprocess_data():
    global df_train, X_train_df, y_train, preprocessor, target_col, y_label_map

    if df_train is None:
        messagebox.showerror("Error", "Load the TRAIN dataset first (the one with Loan_Status)!")
        return

    target = target_entry.get().strip() or "Loan_Status"

    if target not in df_train.columns:
        messagebox.showerror("Error", "Invalid target column!")
        return

    target_col = target

    X_train_df = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]

    # Drop identifier columns that shouldn't be used for prediction.
    for id_col in ["Loan_ID"]:
        if id_col in X_train_df.columns:
            X_train_df = X_train_df.drop(columns=[id_col])

    # Encode target (loan dataset uses Y/N)
    y_label_map = None
    if y_train.dtype == "object" or str(y_train.dtype).startswith("string"):
        y_as_str = y_train.astype(str)
        unique_vals = set(y_as_str.dropna().unique().tolist())
        if unique_vals.issubset({"Y", "N"}):
            y_train = y_as_str.map({"N": 0, "Y": 1}).astype(int)
            y_label_map = {0: "Rejected", 1: "Approved"}
        else:
            le = LabelEncoder()
            y_train = le.fit_transform(y_as_str)
            y_label_map = {i: cls for i, cls in enumerate(le.classes_)}
    else:
        # Numeric targets assumed already encoded
        y_train = y_train.fillna(0)

    # Fit preprocessing pipeline
    preprocessor = _build_preprocessor(X_train_df)
    preprocessor.fit(X_train_df)

    text.insert(tk.END, "\n\nPreprocessing completed.\n")
    text.insert(tk.END, f"Target: {target_col}\n")
    text.insert(tk.END, f"Features used: {X_train_df.shape[1]}\n")
    if df_test is not None:
        text.insert(tk.END, f"Test dataset loaded: {df_test.shape} (will be used for prediction)\n")



def train_models():
    global X_train_df, y_train, preprocessor, final_model

    if X_train_df is None or y_train is None or preprocessor is None:
        messagebox.showerror("Error", "Preprocess data first!")
        return

    X_processed = preprocessor.transform(X_train_df)

    X_train, X_test, y_train_split, y_test = train_test_split(
        X_processed,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train if len(np.unique(y_train)) > 1 else None,
    )

    results = []

    # KNN
    best_k = 1
    best_acc = 0
    for k in range(1, 11):
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train_split)
        pred = knn.predict(X_test)
        acc = accuracy_score(y_test, pred)

        if acc > best_acc:
            best_acc = acc
            best_k = k
    knn = KNeighborsClassifier(n_neighbors=best_k)
    knn.fit(X_train, y_train_split)
    knn_pred = knn.predict(X_test)

    # SVM
    svm = SVC(class_weight='balanced')
    svm.fit(X_train, y_train_split)
    svm_pred = svm.predict(X_test)

    # ANN
    ann = None
    ann_pred = None
    if TENSORFLOW_AVAILABLE:
        ann = Sequential()
        ann.add(Dense(64, activation='relu', input_dim=X_train.shape[1]))
        ann.add(Dropout(0.3))

        ann.add(Dense(32, activation='relu'))
        ann.add(Dropout(0.2))

        ann.add(Dense(16, activation='relu'))
        ann.add(Dense(8, activation='relu'))
        ann.add(Dense(1, activation='sigmoid'))

        ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        ann.fit(X_train, y_train_split, epochs=60, batch_size=32, verbose=0)

        ann_pred = (ann.predict(X_test, verbose=0).reshape(-1) > 0.5).astype(int)

    def evaluate(name, y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        results.append((name, acc, prec, rec, f1))
        return confusion_matrix(y_true, y_pred)

    cm_knn = evaluate("KNN", y_test, knn_pred)
    cm_svm = evaluate("SVM", y_test, svm_pred)
    cm_ann = None
    if ann_pred is not None:
        cm_ann = evaluate("ANN", y_test, ann_pred)
    else:
        text.insert(tk.END, "\nANN skipped (TensorFlow not installed).\n")

    text.insert(tk.END, "\n\nModel Results:\n")
    for r in results:
        text.insert(tk.END, f"{r[0]} -> Acc:{r[1]:.2f}, Prec:{r[2]:.2f}, Rec:{r[3]:.2f}, F1:{r[4]:.2f}\n")

# ✅ 1. FIND BEST MODEL
    best_model = max(results, key=lambda x: x[4])
    best_name = best_model[0]

    global final_model

    if best_name == "KNN":
        final_model = knn
    elif best_name == "SVM":
        final_model = svm
    else:
        final_model = ann

    text.insert(tk.END, f"\nBest Model (based on F1 Score): {best_name}\n")

    if best_name == "KNN":
        best_cm = cm_knn
    elif best_name == "SVM":
        best_cm = cm_svm
    else:
        best_cm = cm_ann

# Show values
    tn, fp, fn, tp = best_cm.ravel()

    
    text.insert(tk.END, f"\nConfusion Matrix ({best_name}):\n")
    text.insert(tk.END, f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}\n")
   
#  3. SHOW COMPARISON CHART
    plot_comparison(results)


def plot_comparison(results):
    models = [r[0] for r in results]
    accuracy = [r[1] for r in results]
    precision = [r[2] for r in results]
    recall = [r[3] for r in results]
    f1 = [r[4] for r in results]

    x = np.arange(len(models))
    width = 0.2 

    plt.figure()
    plt.bar(x - 1.5 * width, accuracy, width, label='Accuracy')
    plt.bar(x - 0.5 * width, precision, width, label='Precision')
    plt.bar(x + 0.5 * width, recall, width, label='Recall')
    plt.bar(x + 1.5 * width, f1, width, label='F1 Score')

    plt.xticks(x, models)
    plt.title("Model Performance Comparison")
    plt.xlabel("Models")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(axis='y')

    plt.show()

def predict_sample():
    global final_model, preprocessor, X_train_df, df_test, y_label_map

    if final_model is None:
        messagebox.showerror("Error", "Train models first!")
        return

    if preprocessor is None or X_train_df is None:
        messagebox.showerror("Error", "Preprocess data first!")
        return

    # Prefer predicting from the loaded TEST dataset (no labels)
    if df_test is not None:
        X_to_predict = df_test.copy()
        if "Loan_ID" in X_to_predict.columns:
            X_to_predict = X_to_predict.drop(columns=["Loan_ID"])
        sample_df = X_to_predict.head(1)
    else:
        sample_df = X_train_df.head(1)

    sample = preprocessor.transform(sample_df)

    if TENSORFLOW_AVAILABLE and Sequential is not None and isinstance(final_model, Sequential):
        pred = (final_model.predict(sample, verbose=0).reshape(-1) > 0.5).astype(int)
    else:
        pred = final_model.predict(sample)

    pred_value = int(np.array(pred).reshape(-1)[0])

    if y_label_map and pred_value in y_label_map:
        result = y_label_map[pred_value]
    else:
        result = str(pred_value)

    messagebox.showinfo("Prediction Result", f"Prediction: {result}")


def main():
    global root, frame, load_btn, target_entry, preprocess_btn, train_btn, predict_btn, text

    root = tk.Tk()
    root.title("Loan Approval Prediction App")
    root.geometry("800x600")

    frame = tk.Frame(root)
    frame.pack(pady=10)

    load_btn = tk.Button(frame, text="Load CSV", command=load_file)
    load_btn.grid(row=0, column=0, padx=5)

    tk.Label(frame, text="Target Column:").grid(row=0, column=1)
    target_entry = tk.Entry(frame)
    target_entry.grid(row=0, column=2)
    target_entry.insert(0, "Loan_Status")

    preprocess_btn = tk.Button(frame, text="Preprocess", command=preprocess_data)
    preprocess_btn.grid(row=0, column=3, padx=5)

    train_btn = tk.Button(frame, text="Train Models", command=train_models)
    train_btn.grid(row=0, column=4, padx=5)

    predict_btn = tk.Button(frame, text="Predict Sample", command=predict_sample)
    predict_btn.grid(row=0, column=5, padx=5)

    text = tk.Text(root)
    text.pack(fill=tk.BOTH, expand=True)

    root.mainloop()


if __name__ == "__main__":
    main()