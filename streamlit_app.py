import streamlit as st
import tensorflow as tf
import os
import pandas as pd
import json
import sqlite3
from datetime import datetime
from utils import predict_image
import plotly.express as px

MODEL_PATH = "models/wound_model.h5"
CLASS_INDICES_PATH = "models/class_indices.json"
RESULTS_FILE = "results/tracking.csv"
UPLOADS_DIR = "uploads"
DB_PATH = "wound_data.db"

os.makedirs(UPLOADS_DIR, exist_ok=True)

# Initialize SQLite DB
conn = sqlite3.connect(DB_PATH)
c = conn.cursor()
c.execute('''
CREATE TABLE IF NOT EXISTS patient_wounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT,
    name TEXT,
    age INTEGER,
    gender TEXT,
    date TEXT,
    wound_class TEXT,
    healing_percent REAL,
    image_path TEXT
)
''')
conn.commit()

# Ensure 'note' column exists
c.execute("PRAGMA table_info(patient_wounds)")
columns = [info[1] for info in c.fetchall()]
if 'note' not in columns:
    c.execute("ALTER TABLE patient_wounds ADD COLUMN note TEXT")
    conn.commit()

# Streamlit page config
st.set_page_config(page_title="Wound Monitoring", layout="wide")

# Load model
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    st.success("✅ Model loaded!")
else:
    st.error("⚠️ No model found. Please train a model first (run train.py).")
    st.stop()

# Load class names
if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)
    class_names = list(class_indices.keys())
else:
    st.error("⚠️ Class indices not found. Please train the model first.")
    st.stop()

# Sidebar: Page selector
page_type = st.sidebar.selectbox("Select Page", ["Patient Page", "Doctor Page"])
st.sidebar.markdown(f"### 🏥 {page_type}")

if page_type == "Patient Page":
    # Patient details input
    st.subheader("Enter Patient Details")
    with st.form("patient_form"):
        patient_id = st.text_input("Patient ID")
        name = st.text_input("Name")
        age = st.number_input("Age", min_value=0, max_value=120, value=30)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        uploaded_file = st.file_uploader("Upload a wound image", type=["jpg", "jpeg", "png"])
        submitted = st.form_submit_button("Submit")

    if submitted:
        if uploaded_file and patient_id and name:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_path = os.path.join(UPLOADS_DIR, f"{patient_id}_{timestamp}.jpg")
            with open(image_path, "wb") as f:
                f.write(uploaded_file.read())
            st.image(image_path, caption="Uploaded Image", use_column_width=True)

            # Prediction
            label, percent, preds = predict_image(model, image_path, class_names)
            st.subheader("🔎 Prediction")
            st.write(f"**Class:** {label}")
            st.write(f"**Healing % Estimate:** {percent}%")

            # Save results in CSV
            os.makedirs("results", exist_ok=True)
            df = pd.DataFrame([[label, percent]], columns=["Class", "Healing %"])
            if os.path.exists(RESULTS_FILE):
                df.to_csv(RESULTS_FILE, mode="a", header=False, index=False)
            else:
                df.to_csv(RESULTS_FILE, index=False)
            st.success(f"✅ Result saved to {RESULTS_FILE}")

            # Save patient + prediction info in SQLite
            c.execute('''
                INSERT INTO patient_wounds (patient_id, name, age, gender, date, wound_class, healing_percent, image_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (patient_id, name, age, gender, timestamp, label, percent, image_path))
            conn.commit()
            st.success("✅ Patient data saved in database!")
        else:
            st.error("Please fill all details and upload an image.")

else:  # Doctor Page
    st.subheader("📋 All Patients")
    df_patients = pd.read_sql("SELECT * FROM patient_wounds ORDER BY id DESC", conn)

    if not df_patients.empty:
        # Ensure note column exists
        if 'note' not in df_patients.columns:
            df_patients['note'] = ""

        # Show table of patients
        st.dataframe(df_patients[['patient_id', 'name', 'date', 'wound_class', 'healing_percent', 'note']])

        # Ensure healing_percent is numeric
        df_patients['healing_percent'] = pd.to_numeric(df_patients['healing_percent'], errors='coerce').fillna(0)

        # Healing % chart
        st.subheader("📊 Healing % Overview")
        fig = px.bar(
            df_patients,
            x='name',
            y='healing_percent',
            color='wound_class',
            hover_data=['date', 'note'],
            labels={'healing_percent': 'Healing %', 'name': 'Patient'},
            title="Patient Healing Percentage"
        )
        st.plotly_chart(fig, use_container_width=True)

        # Add or update note
        st.subheader("📝 Add/Update Patient Note")
        patient_select = st.selectbox("Select Patient", df_patients['patient_id'].unique())
        existing_note = df_patients.loc[df_patients['patient_id'] == patient_select, 'note'].values[0]
        note_text = st.text_area("Enter note for the patient", value=existing_note)

        if st.button("Save Note"):
            c.execute("UPDATE patient_wounds SET note=? WHERE patient_id=?", (note_text, patient_select))
            conn.commit()
            st.success("✅ Note saved!")
    else:
        st.info("No patient data available yet.")

conn.close()
