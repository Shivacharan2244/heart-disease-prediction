import streamlit as st
import os
import joblib
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load CSS
css_path = os.path.join(script_dir, "css", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ==================== LOAD MODEL AND RESOURCES ====================
@st.cache_resource
def load_model_resources():
    model_path = os.path.join(script_dir, "model", "heart_model.pkl")
    scaler_path = os.path.join(script_dir, "model", "scaler.pkl")
    features_path = os.path.join(script_dir, "model", "feature_columns.pkl")
    
    if os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(features_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        features = joblib.load(features_path)
        return model, scaler, features
    else:
        return None, None, None

model, scaler, feature_columns = load_model_resources()

if model is None:
    st.error("❌ Model files not found! Please run train_model.py first.")
    st.stop()

# ==================== HEADER ====================
st.markdown(
    """
    <div style='text-align:center; margin-bottom:30px;'>
    <h1 style='color:#ff4b4b;'>❤️ Heart Disease Prediction System</h1>
    <h4 style='color:#ffffff;'>AI-Powered Medical Diagnosis using Machine Learning</h4>
    </div>
    """,
    unsafe_allow_html=True
)

# Show Heart Image
image_path = os.path.join(script_dir, "images", "image.png")
if os.path.exists(image_path):
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.image(image_path, width=250)

st.markdown("---")

# ==================== NAVIGATION ====================
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Model Info", "ℹ️ About"])

# ==================== TAB 1: PREDICTION ====================
with tab1:
    st.header("Patient Health Assessment")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Enter Patient Details")
        
        # Age
        age = st.slider("Age (years)", min_value=1, max_value=120, value=50, step=1)
        
        # Sex
        sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
        sex_value = 1 if sex == "Male" else 0
        
        # Chest Pain Type
        chest_pain = st.selectbox("Chest Pain Type", 
                                  ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"],
                                  index=0)
        chest_pain_map = {"Typical Angina": 1, "Atypical Angina": 2, "Non-anginal Pain": 3, "Asymptomatic": 4}
        chest_pain_value = chest_pain_map[chest_pain]
        
        # Resting BP
        resting_bp = st.slider("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=130, step=1)
        
        # Cholesterol
        cholesterol = st.slider("Cholesterol (mg/dl)", min_value=100, max_value=400, value=200, step=1)
        
        # Fasting Blood Sugar
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"], index=0)
        fbs_value = 1 if fbs == "Yes" else 0
    
    with col2:
        st.subheader("📊 Additional Information")
        
        # Resting ECG
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST-T Abnormality", "LVH"], index=0)
        resting_ecg_map = {"Normal": 0, "ST-T Abnormality": 1, "LVH": 2}
        resting_ecg_value = resting_ecg_map[resting_ecg]
        
        # Max Heart Rate
        max_hr = st.slider("Max Heart Rate Achieved", min_value=60, max_value=220, value=150, step=1)
        
        # Exercise Induced Angina
        exercise_angina = st.selectbox("Exercise Induced Angina", ["No", "Yes"], index=0)
        exercise_angina_value = 1 if exercise_angina == "Yes" else 0
        
        # ST Depression
        st_depression = st.slider("ST Depression (mm)", min_value=0.0, max_value=6.5, value=1.0, step=0.1)
        
        # ST Slope
        st_slope = st.selectbox("ST Slope", ["Upsloping", "Flat", "Downsloping"], index=0)
        st_slope_map = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}
        st_slope_value = st_slope_map[st_slope]
        
        # Major Vessels
        major_vessels = st.slider("Number of Major Vessels (0-3)", min_value=0, max_value=3, value=0, step=1)
    
    # Thalassemia
    st.subheader("🩸 Blood Condition")
    thalassemia = st.selectbox("Thalassemia Type", 
                              ["Normal", "Fixed Defect", "Reversible Defect"], index=0)
    thalassemia_map = {"Normal": 3, "Fixed Defect": 6, "Reversible Defect": 7}
    thalassemia_value = thalassemia_map[thalassemia]
    
    # ==================== PREDICTION ====================
    if st.button("🔍 Predict Heart Disease Risk", use_container_width=True, type="primary"):
        # Prepare input data
        input_data = np.array([[
            age, sex_value, chest_pain_value, resting_bp, cholesterol,
            fbs_value, resting_ecg_value, max_hr, exercise_angina_value,
            st_depression, st_slope_value, major_vessels, thalassemia_value
        ]])
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_prob = model.predict_proba(input_scaled)[0]
        class_labels = model.classes_

        positive_label = None
        for candidate in ["Presence", "Yes", 1, "1", "positive"]:
            if candidate in class_labels:
                positive_label = candidate
                break

        if positive_label is None:
            positive_label = class_labels[-1]

        positive_index = int(np.where(class_labels == positive_label)[0][0])
        negative_index = 1 - positive_index if len(class_labels) == 2 else int(np.where(class_labels != positive_label)[0][0])

        is_high_risk = prediction == positive_label
        positive_probability = prediction_prob[positive_index] * 100
        negative_probability = prediction_prob[negative_index] * 100

        # Display Results
        st.markdown("---")
        st.subheader("🎯 Prediction Results")
        
        result_col1, result_col2 = st.columns(2)
        
        with result_col1:
            if is_high_risk:
                st.error("⚠️ **HIGH RISK**")
                st.metric("Risk Level", "Heart Disease Likely", delta="Needs Attention")
            else:
                st.success("✅ **LOW RISK**")
                st.metric("Risk Level", "No Heart Disease Detected", delta="Healthy")
        
        with result_col2:
            # Display confidence
            confidence = max(prediction_prob) * 100
            st.metric("Confidence Score", f"{confidence:.2f}%")
            
            # Probability breakdown
            st.write("**Probability Breakdown:**")
            st.write(f"- No Disease: {negative_probability:.2f}%")
            st.write(f"- Has Disease: {positive_probability:.2f}%")
        
        # Visualization
        fig, ax = plt.subplots(figsize=(8, 5))
        categories = ["No Heart Disease", "Heart Disease Detected"]
        probabilities = prediction_prob * 100
        colors = ['#00cc96', '#ff4b4b']
        bars = ax.bar(categories, probabilities, color=colors, edgecolor='white', linewidth=2)
        ax.set_ylabel("Probability (%)", fontsize=12, color='white')
        ax.set_ylim(0, 100)
        ax.set_facecolor('#0f2027')
        ax.figure.patch.set_facecolor('#0f2027')
        ax.tick_params(colors='white')
        ax.spines['bottom'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=12, color='white', weight='bold')
        
        st.pyplot(fig)
        
        st.markdown("---")
        st.info("💡 **Disclaimer:** This prediction is for educational purposes only. Always consult with a medical professional for diagnosis and treatment.")

# ==================== TAB 2: MODEL INFO ====================
with tab2:
    st.header("Model Information & Performance")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Model Type", "Random Forest", help="Ensemble learning model")
    with col2:
        st.metric("Number of Trees", "200", help="Number of decision trees in the forest")
    with col3:
        st.metric("Features Used", len(feature_columns), help="Number of input features")
    
    st.subheader("📋 Feature List")
    feature_df = pd.DataFrame({
        "Feature": feature_columns,
        "Description": [
            "Age of the patient",
            "Sex (0=Female, 1=Male)",
            "Type of chest pain experienced",
            "Resting blood pressure",
            "Serum cholesterol level",
            "Fasting blood sugar > 120 mg/dl",
            "Resting electrocardiogram results",
            "Maximum heart rate achieved",
            "Exercise induced angina",
            "ST depression induced by exercise",
            "Slope of the ST segment",
            "Number of major vessels colored by fluoroscopy",
            "Thalassemia (blood disorder)"
        ]
    })
    st.dataframe(feature_df, use_container_width=True, hide_index=True)
    
    st.subheader("📈 Model Statistics")
    st.write("""
    - **Training Data Split:** 80% training, 20% testing
    - **Random State:** 42 (reproducible results)
    - **Feature Scaling:** StandardScaler applied
    - **Prediction Type:** Binary Classification (Heart Disease: Yes/No)
    """)

# ==================== TAB 3: ABOUT ====================
with tab3:
    st.header("About This Application")
    
    st.markdown("""
    ### 🏥 Purpose
    This application uses machine learning to predict the likelihood of heart disease based on patient health metrics.
    It serves as an **educational tool** to demonstrate how AI can assist in medical diagnosis.
    
    ### ⚠️ Important Disclaimer
    - **This is NOT a medical device** and should not replace professional medical advice
    - Always consult with a qualified healthcare provider for diagnosis and treatment
    - Results are predictions based on historical data patterns
    
    ### 📊 Dataset Information
    - **Source:** Heart Disease UCI Dataset
    - **Samples:** Multiple patient records with various health indicators
    - **Target Variable:** Presence or absence of heart disease
    
    ### 🤖 Machine Learning Model
    - **Algorithm:** Random Forest Classifier
    - **Purpose:** Binary classification of heart disease risk
    - **Performance:** Trained on standardized health metrics
    
    ### 👨‍💻 Technologies Used
    - **Streamlit:** Web application framework
    - **Scikit-learn:** Machine learning library
    - **Pandas:** Data manipulation
    - **Matplotlib:** Data visualization
    
    ### 💡 How to Use
    1. Go to the **Prediction** tab
    2. Enter patient health information
    3. Click the predict button
    4. Review the results and probability scores
    5. Consult a healthcare professional for clinical decisions
    
    ### ✅ Features
    - Real-time prediction with confidence scores
    - Visual probability distribution
    - Comprehensive patient health form
    - Model performance information
    
    ---
    **Version 1.0** | Built with ❤️ for educational purposes
    """)