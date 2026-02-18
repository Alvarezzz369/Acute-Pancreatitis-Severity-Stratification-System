import streamlit as st
import base64
import pandas as pd
import pickle
import os

# --- 1. BACKGROUND & GLASS STYLE CONFIGURATION ---
def get_base64(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def apply_custom_design(image_file):
    if os.path.exists(image_file):
        bin_str = get_base64(image_file)
        # We use a pseudo-element (::before) to blur only the background
        st.markdown(
            f'''
            <style>
            .stApp {{
                background: none;
            }}
            .stApp::before {{
                content: "";
                background-image: url("data:image/png;base64,{bin_str}");
                background-size: cover;
                background-attachment: fixed;
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                filter: blur(8px); /* ADJUST BLUR INTENSITY HERE */
                -webkit-filter: blur(8px);
                z-index: -1;
                transform: scale(1.1); /* Prevents white edges caused by blur */
            }}
            
            /* Glassmorphism Effect for the Input Area */
            .glass-card {{
                background: rgba(255, 255, 255, 0.1);
                border-radius: 20px;
                backdrop-filter: blur(10px);
                -webkit-backdrop-filter: blur(10px);
                border: 1px solid rgba(255, 255, 255, 0.2);
                padding: 30px;
                margin-top: 20px;
            }}
            
            h1, h2, h3, p, label {{
                color: white !important;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.7);
            }}
            </style>
            ''',
            unsafe_allow_html=True
        )

# --- 2. INITIALIZE PAGE ---
# --- 2. INITIALIZE PAGE ---
apply_custom_design('background.jpg')

# Create two columns: 80% width for title, 20% for logo
col_title, col_logo = st.columns([4, 1])

with col_title:
    st.title("Acute Pancreatitis Severity Stratification System")
    st.markdown("##### *Predictive Analysis based on Revised Atlanta Classification*")

with col_logo:
    # Adjust 'logo.png' to your actual file name
    # use_column_width makes it fit the small column perfectly
    st.image("logo.png", width=150)# Check if model exists
if not os.path.exists('pancreatitis_model.pkl'):
    st.error("Error: 'pancreatitis_model.pkl' not found. Please run 'python train_model.py' first.")
    st.stop()

# Load model assets
with open('pancreatitis_model.pkl', 'rb') as f:
    assets = pickle.load(f)

# --- 3. INPUT LAYOUT (4 ON EACH SIDE) ---
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("1. Age", value=45, step=1)
    sex = st.selectbox("2. Sex", ["Male", "Female"])
    etiology = st.selectbox("3. Etiology", assets['le_et'].classes_.tolist())
    albumin = st.number_input("4. S. Albumin (g/dL)", value=4.0, step=0.1)

with col2:
    amylase = st.number_input("5. S. Amylase (U/L)", value=100.0, step=10.0)
    lipase = st.number_input("6. S. Lipase (U/L)", value=100.0, step=10.0)
    calcium = st.number_input("7. Calcium (mg/dL)", value=9.0, step=0.1)
    crp = st.number_input("8. CRP (mg/L)", value=10.0, step=1.0)


# --- 4. PREDICTION LOGIC ---

# Replace your old button line with this:
if st.button("RUN ANALYSIS"):
    
    # 1. THE SAFETY CHECK:
    # We check for 0 because Calcium and Albumin cannot be 0 in a living patient.
    if age <= 0 or calcium <= 0 or albumin <= 0:
        st.error("⚠️ **Invalid Data Detected:** Clinical values like Age, Calcium, and Albumin cannot be zero. Please enter valid patient metrics to get an accurate prediction.")
    
    else:
        # 2. THE ACTUAL CALCULATION (This only runs if values are NOT zero)
        sex_val = 0 if sex == "Male" else 1
        et_val = assets['le_et'].transform([etiology])[0]
        
        input_data = pd.DataFrame([[
            amylase, lipase, calcium, crp, age, sex_val, et_val, albumin
        ]], columns=assets['feats'])
        
        prediction_idx = assets['model'].predict(input_data)[0]
        result = assets['le_t'].classes_[prediction_idx]
        
        # Display Result
        st.markdown(f'''
        <div class="glass-card" style="text-align: center; border-left: 10px solid #ff4b4b;">
            <h2 style="margin:0;">PREDICTED SEVERITY</h2>
            <h1 style="font-size: 3em; color: #ffeb3b !important;">{result.upper()}</h1>
        </div>
        ''', unsafe_allow_html=True)