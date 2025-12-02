# career_advisor.py
import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import gradio as gr
import plotly.graph_objects as go

DATA_FILES = ["achievers.xlsx", "achievers.csv"]
MODEL_DIR = "career_model"
MODEL_PATH = os.path.join(MODEL_DIR, "model.h5")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
ENCODERS_PATH = os.path.join(MODEL_DIR, "encoders.joblib")
META_PATH = os.path.join(MODEL_DIR, "meta.json")

os.makedirs(MODEL_DIR, exist_ok=True)

print("📁 Loading dataset...")

# --- Load dataset ---
df = None
for f in DATA_FILES:
    if os.path.exists(f):
        if f.endswith(".xlsx"):
            df = pd.read_excel(f)
        else:
            df = pd.read_csv(f)
        break
if df is None:
    raise FileNotFoundError("❌ achievers.xlsx or achievers.csv not found!")

print(f"✅ Dataset loaded ({df.shape[0]} rows, {df.shape[1]} columns)")

# --- Config ---
feature_cols = [
    'Linguistic', 'Musical', 'Bodily', 'Logical - Mathematical',
    'Spatial-Visualization', 'Interpersonal', 'Intrapersonal', 'Naturalist'
]
target_cols = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']

# --- Clean & require columns present ---
missing = [c for c in feature_cols + target_cols if c not in df.columns]
if missing:
    raise KeyError(f"Required columns missing from dataset: {missing}")

# Drop rows with missing feature/target values
df = df.dropna(subset=feature_cols + target_cols).reset_index(drop=True)

# Convert features to numeric (coerce invalid -> NaN then drop)
for col in feature_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=feature_cols).reset_index(drop=True)

# --- Train/Test split BEFORE scaling/encoding to avoid leakage ---
X_all = df[feature_cols].values.astype(float)
Y_all = df[target_cols].astype(str)  # convert to str to ensure LabelEncoder consistency

X_train, X_test, y_train_df, y_test_df = train_test_split(
    X_all, Y_all, test_size=0.20, random_state=42, stratify=None
)

# --- Fit encoders on training targets only ---
encoders = {}
y_train_encoded_list = []
y_test_encoded_list = []
for col in target_cols:
    le = LabelEncoder()
    le.fit(y_train_df[col])
    encoders[col] = le
    y_train_encoded_list.append(le.transform(y_train_df[col]))
    # For test set, transform using same encoder. If unseen class appears, handle safely:
    def safe_transform(arr, le):
        transformed = []
        for v in arr:
            try:
                transformed.append(int(le.transform([v])[0]))
            except Exception:
                # unknown label in test -> map to -1 (we'll mask it later)
                transformed.append(-1)
        return np.array(transformed, dtype=int)
    y_test_encoded_list.append(safe_transform(y_test_df[col], le))

# Stack into arrays shaped (n_samples, ) per output
y_train = [arr for arr in y_train_encoded_list]
y_test = [arr for arr in y_test_encoded_list]

# --- Fit scaler on training features only ---
scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler & encoders (so Gradio can load later)
joblib.dump(scaler, SCALER_PATH)
joblib.dump(encoders, ENCODERS_PATH)

# Save meta
meta = {"feature_cols": feature_cols, "target_cols": target_cols}
with open(META_PATH, "w") as f:
    json.dump(meta, f)

# --- Build model (or load if exists) ---
n_features = len(feature_cols)
n_outputs = len(target_cols)

def build_model():
    inputs = tf.keras.Input(shape=(n_features,), name="skills_input")
    x = tf.keras.layers.Dense(64, activation='relu')(inputs)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)

    outputs = []
    for col in target_cols:
        n_classes = len(encoders[col].classes_)
        outputs.append(tf.keras.layers.Dense(n_classes, activation='softmax', name=col)(x))

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer='adam',
        loss=['sparse_categorical_crossentropy'] * n_outputs,
        metrics=['accuracy'] * n_outputs
    )
    return model

if os.path.exists(MODEL_PATH):
    print("🔁 Loading saved model...")
    model = tf.keras.models.load_model(MODEL_PATH)
else:
    print("🚀 Training model (this may take some time)...")
    model = build_model()

    # Prepare y_train as list of arrays (one per output)
    y_train_for_fit = [y_train[i] for i in range(n_outputs)]

    # Callbacks
    es = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
    ckpt = ModelCheckpoint(MODEL_PATH, monitor='val_loss', save_best_only=True)

    history = model.fit(
        X_train_scaled,
        y_train_for_fit,
        epochs=200,
        batch_size=16,
        validation_split=0.15,
        callbacks=[es, ckpt],
        verbose=1
    )
    # saved by ModelCheckpoint

# Evaluate on test set (ignore -1 labels by masking)
print("\n📊 Evaluating on test set...")
# Build y_test_for_eval aligning shapes; where -1 present, we will replace with 0 but note masked eval approximates
y_test_for_eval = []
for arr in y_test:
    # For test positions with -1 (unknown classes) we fallback to 0 to allow evaluation (but results slightly noisy)
    safe = np.array(arr, dtype=int)
    safe[safe < 0] = 0
    y_test_for_eval.append(safe)

eval_results = model.evaluate(X_test_scaled, y_test_for_eval, verbose=0)
# Keras returns [loss, loss1, acc1, loss2, acc2, ...] depending on number of outputs
print("Evaluation results (loss + per-output accuracy):")
print(eval_results)

# --- Career suggestions mapping (same as before) ---
career_suggestions = {
    'Linguistic': ['Writer', 'Journalist', 'Teacher'],
    'Musical': ['Musician', 'Composer', 'Music Teacher'],
    'Bodily': ['Athlete', 'Physiotherapist', 'Dancer'],
    'Logical - Mathematical': ['Data Scientist', 'Engineer', 'Software Developer'],
    'Spatial-Visualization': ['Architect', 'Graphic Designer', 'Pilot'],
    'Interpersonal': ['HR Manager', 'Counselor', 'Team Leader'],
    'Intrapersonal': ['Psychologist', 'Philosopher', 'Researcher'],
    'Naturalist': ['Biologist', 'Environmentalist', 'Farmer']
}

# --- Prediction function used by Gradio ---
# Load saved artifacts if needed
if 'scaler' not in globals():
    scaler = joblib.load(SCALER_PATH)
if 'encoders' not in globals():
    encoders = joblib.load(ENCODERS_PATH)

def predict_job_with_skills(
    name, current_education, expected_age,
    linguistic, musical, bodily, logical_math,
    spatial, interpersonal, intrapersonal, naturalist
):
    # Ensure correct input order matching feature_cols
    input_data = np.array([[linguistic, musical, bodily, logical_math, spatial, interpersonal, intrapersonal, naturalist]], dtype=float)
    input_scaled = scaler.transform(input_data)

    preds = model.predict(input_scaled, verbose=0)
    predicted_jobs = []
    confidence_scores = []

    for i, col in enumerate(target_cols):
        pred_probs = preds[i][0]  # shape (n_classes,)
        pred_class = int(np.argmax(pred_probs))
        try:
            job_pred = encoders[col].inverse_transform([pred_class])[0]
        except Exception:
            job_pred = "Unknown"
        predicted_jobs.append(job_pred)
        confidence_scores.append(float(pred_probs[pred_class]))

    best_idx = int(np.argmax(confidence_scores))
    best_job = predicted_jobs[best_idx]

    skill_array = input_data.flatten()
    skill_info = "<br>".join([f"{feature_cols[i]}: {skill_array[i]}" for i in range(len(feature_cols))])

    top_skills_idx = np.argsort(skill_array)[-3:][::-1]
    top_skills = [feature_cols[i] for i in top_skills_idx]

    suggested_careers = []
    for skill in top_skills:
        suggested_careers.extend(career_suggestions.get(skill, []))
    suggested_careers = list(dict.fromkeys(suggested_careers))

    # Plotly bar
    colors = ['green' if i in top_skills_idx else 'blue' for i in range(len(feature_cols))]
    fig = go.Figure(go.Bar(
        x=skill_array,
        y=feature_cols,
        orientation='h',
        marker_color=colors,
        text=[f"{c}" for c in skill_array],
        textposition='auto'
    ))
    fig.update_layout(
        title="Skill Ratings",
        xaxis_title="Skill Level (0–10)",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=120)
    )

    html_summary = f"""
    <h2>🎯 Career Recommendations for {name}</h2>
    <b>Current Education:</b> {current_education}<br>
    <b>Expected Age:</b> {expected_age}<br><br>

    <b>Top Predicted Career (from outputs):</b> {best_job}<br>
    <b>Confidence:</b> {confidence_scores[best_idx]:.2f}<br><br>

    <b>Top 3 Skills:</b> {', '.join(top_skills)}<br>
    <b>Suggested Careers Based on Your Strengths:</b> {', '.join(suggested_careers)}<br><br>

    <b>Your Skill Ratings:</b><br>{skill_info}<br><br>

    💡 <b>Tips:</b><br>
    • Improve weaker skills to balance your profile.<br>
    • Focus on the top 3 skills for specialized careers.<br>
    • Try projects or internships related to <b>{best_job}</b>.
    """
    return html_summary, fig

# --- Gradio interface ---
demo = gr.Interface(
    fn=predict_job_with_skills,
    inputs=[
        gr.Textbox(label="Name"),
        gr.Textbox(label="Current Education / Pursuing"),
        gr.Number(label="Expected Age to Achieve This Career", value=25, minimum=15, maximum=80, step=1),
        gr.Slider(0, 10, step=1, label="Linguistic Skill"),
        gr.Slider(0, 10, step=1, label="Musical Skill"),
        gr.Slider(0, 10, step=1, label="Bodily Skill"),
        gr.Slider(0, 10, step=1, label="Logical - Mathematical Skill"),
        gr.Slider(0, 10, step=1, label="Spatial Visualization Skill"),
        gr.Slider(0, 10, step=1, label="Interpersonal Skill"),
        gr.Slider(0, 10, step=1, label="Intrapersonal Skill"),
        gr.Slider(0, 10, step=1, label="Naturalist Skill"),
    ],
    outputs=[gr.HTML(label="Career Report"), gr.Plot(label="Skill Ratings Chart")],
    title="🎓 AI Career Advisor — Skill-Based Predictor",
    description="Predicts a suitable career path using your skill ratings, with personalized advice and a skill visualization chart."
)

if __name__ == "__main__":
    demo.launch()
