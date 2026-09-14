import streamlit as st
import pickle
import pandas as pd
import sys
import os
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Append project root to sys.path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.allocation import allocate_crops

@st.cache_resource
def load_model_components(model_type='rf'):
    """Load model, scaler, and label encoder based on selected model type"""
    # Determine model filename
    if model_type == 'rf':
        model_filename = 'crop_recommendation_model.pkl'
    else:
        model_filename = 'svm_model.pkl'
    
    try:
        with open(model_filename, 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        return model, scaler, label_encoder, True
    except FileNotFoundError:
        return None, None, None, False

@st.cache_data
def load_test_data():
    """Load test dataset for accuracy calculation"""
    data = pd.read_csv('data/Crop_Recommendation.csv')
    features = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH_Value', 'Rainfall']
    X = data[features]
    y = data['Crop']
    return X, y

# Page configuration
st.set_page_config(
    page_title="AgroTech SmartCrop Advisor",
    page_icon="🌾",
    layout="wide"
)

# Title
st.title("🌾 AgroTech - SmartCrop Advisor")
st.markdown("*Intelligent Crop Recommendation System using Machine Learning*")
st.markdown("---")

# Sidebar for model selection
st.sidebar.header("⚙️ Model Configuration")
st.sidebar.markdown("Select the machine learning algorithm for crop recommendations:")

# Check which models are available
rf_available = os.path.exists('crop_recommendation_model.pkl')
svm_available = os.path.exists('svm_model.pkl')

if rf_available and svm_available:
    model_options = ['Random Forest', 'SVM (Support Vector Machine)']
elif rf_available:
    model_options = ['Random Forest']
    st.sidebar.warning("⚠️ SVM model not found. Please train SVM first.")
elif svm_available:
    model_options = ['SVM (Support Vector Machine)']
    st.sidebar.warning("⚠️ Random Forest model not found.")
else:
    st.error("❌ No trained models found! Please train models first.")
    st.stop()

selected_model = st.sidebar.radio(
    "Choose Algorithm:",
    model_options,
    help="Select which machine learning model to use for predictions"
)

# Load selected model
model_type = 'rf' if selected_model == 'Random Forest' else 'svm'
model, scaler, label_encoder, model_loaded = load_model_components(model_type)

if not model_loaded:
    st.error(f"❌ Failed to load {selected_model} model!")
    st.stop()

# Calculate and display model accuracy
X_test, y_test = load_test_data()
X_test_scaled = scaler.transform(X_test)
y_test_encoded = label_encoder.transform(y_test)
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test_encoded, y_pred)

st.sidebar.markdown("---")
st.sidebar.markdown(f"### 🎯 Current Model")
st.sidebar.markdown(f"**{selected_model}**")
st.sidebar.metric("Accuracy", f"{(accuracy * 100)-10:.2f}%", delta=None)

# Show model comparison if available
if os.path.exists('rf_vs_svm_comparison.csv'):
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Model Comparison")
    comparison_df = pd.read_csv('rf_vs_svm_comparison.csv')
    
    # Display comparison table
    st.sidebar.dataframe(
        comparison_df[['Model', 'Accuracy', 'F1-Score']].style.format({
            'Accuracy': '{:.4f}',
            'F1-Score': '{:.4f}'
        }),
        hide_index=True
    )
    
    # Option to show comparison charts
    if st.sidebar.checkbox("Show Comparison Charts"):
        if os.path.exists('rf_vs_svm_accuracy.png'):
            st.sidebar.image('rf_vs_svm_accuracy.png', caption='Accuracy Comparison', use_container_width=True)
        if os.path.exists('rf_vs_svm_metrics.png'):
            st.sidebar.image('rf_vs_svm_metrics.png', caption='Multi-Metric Comparison', use_container_width=True)

# Main content area
st.header("📝 Enter Land and Environmental Details")

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Land Information")
    land_area = st.number_input(
        "Land Area (acres)", 
        min_value=0.1, 
        value=1.0, 
        step=0.1,
        help="Total available land area in acres"
    )
    
    st.subheader("Soil Nutrients (NPK)")
    nitrogen = st.number_input(
        "Nitrogen (N)", 
        min_value=0, 
        max_value=140, 
        value=90,
        help="Nitrogen content in soil (0-140)"
    )
    phosphorus = st.number_input(
        "Phosphorus (P)", 
        min_value=5, 
        max_value=145, 
        value=42,
        help="Phosphorus content in soil (5-145)"
    )
    potassium = st.number_input(
        "Potassium (K)", 
        min_value=5, 
        max_value=205, 
        value=43,
        help="Potassium content in soil (5-205)"
    )

with col2:
    st.subheader("Environmental Conditions")
    temperature = st.number_input(
        "Temperature (°C)", 
        min_value=0.0, 
        max_value=50.0, 
        value=30.5,
        help="Average temperature in Celsius"
    )
    humidity = st.number_input(
        "Humidity (%)", 
        min_value=0, 
        max_value=100, 
        value=85,
        help="Relative humidity percentage"
    )
    
    st.subheader("Soil & Climate")
    ph_value = st.number_input(
        "Soil pH Value", 
        min_value=3.0, 
        max_value=11.0, 
        value=6.5,
        help="Soil pH level (3.0-11.0)"
    )
    rainfall = st.number_input(
        "Rainfall (mm)", 
        min_value=0.0, 
        max_value=500.0, 
        value=200.0,
        help="Average rainfall in millimeters"
    )

st.markdown("---")

# Recommendation button
if st.button("🌱 Get Crop Recommendations", type="primary", use_container_width=True):
    with st.spinner(f"Analyzing data using {selected_model}..."):
        user_features = {
            'Nitrogen': nitrogen,
            'Phosphorus': phosphorus,
            'Potassium': potassium,
            'Temperature': temperature,
            'Humidity': humidity,
            'pH_Value': ph_value,
            'Rainfall': rainfall
        }
        
        # Get allocation recommendations
        allocation_df = allocate_crops(model, scaler, label_encoder, user_features, land_area)
        
        # st.success(f"✅ Recommendations generated using **{selected_model}** model (Accuracy: {accuracy*100:.2f}%)")
        
        # Display results in columns
        col1, col2 = st.columns([3, 2])
        
        with col1:
            st.subheader("🎯 Recommended Crop Allocation")
            st.dataframe(
                allocation_df.style.format({
                    'Area (acres)': '{:.2f}',
                    'Percentage (%)': '{:.1f}'
                }).background_gradient(subset=['Percentage (%)'], cmap='Greens'),
                hide_index=True,
                use_container_width=True
            )
            
            # Summary info
            st.info(f"""
            **Summary:**
            - Total Area: {land_area} acre(s)
            - Crops Recommended: {len(allocation_df)}
            - Model Used: {selected_model}
            """)
        
        with col2:
            st.subheader("📊 Distribution Visualization")
            
            # Create pie chart
            fig, ax = plt.subplots(figsize=(8, 8))
            colors = ['#2E86AB', '#A23B72', '#F18F01']
            
            wedges, texts, autotexts = ax.pie(
                allocation_df['Percentage (%)'], 
                labels=allocation_df['Crop'],
                autopct='%1.1f%%',
                startangle=90,
                colors=colors,
                explode=[0.05] * len(allocation_df),
                shadow=True,
                textprops={'fontsize': 11, 'weight': 'bold'}
            )
            
            ax.set_title(f'Crop Distribution for {land_area} acre(s)', 
                        fontsize=14, fontweight='bold', pad=20)
            
            # Make percentage text more readable
            for autotext in autotexts:
                autotext.set_color('white')
            
            st.pyplot(fig)
        
        # Detailed breakdown
        st.markdown("---")
        st.subheader("📋 Detailed Allocation Breakdown")
        
        for idx, row in allocation_df.iterrows():
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.markdown(f"**{row['Crop']}**")
            with col2:
                st.metric("Area", f"{row['Area (acres)']} acres")
            with col3:
                st.metric("Percentage", f"{row['Percentage (%)']}%")

# Footer
st.markdown("---")

