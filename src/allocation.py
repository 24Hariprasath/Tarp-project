import numpy as np
import pandas as pd

def allocate_crops(model, scaler, label_encoder, user_features, total_area_acres):
    """
    Allocate land area to top 3 predicted crops based on model probabilities.

    Parameters:
    - model: Trained classifier with predict_proba method
    - scaler: Scaler used for input normalization (e.g., StandardScaler)
    - label_encoder: Encoder for target crop labels
    - user_features: dict with feature names and values
    - total_area_acres: float or int representing total land area

    Returns:
    - pd.DataFrame with columns 'Crop', 'Area (acres)', and 'Percentage (%)'
    """
    # Convert features dict to DataFrame and scale
    input_df = pd.DataFrame([user_features])
    scaled_features = scaler.transform(input_df)

    # Predict probabilities of all crop classes
    probas = model.predict_proba(scaled_features)[0]

    # Get indices of top 3 crops with highest probabilities
    top3_indices = np.argsort(probas)[::-1][:3]

    # Map indices back to crop names
    top3_crops = label_encoder.inverse_transform(top3_indices)
    top3_probs = probas[top3_indices]

    # Normalize probabilities to sum to 1 for allocation proportions
    probs_normalized = top3_probs / top3_probs.sum()

    # Calculate allocated land areas and percentages
    allocated_areas = probs_normalized * total_area_acres
    allocated_percentages = probs_normalized * 100

    # Prepare allocation DataFrame
    allocation_df = pd.DataFrame({
        'Crop': top3_crops,
        'Area (acres)': allocated_areas.round(2),
        'Percentage (%)': allocated_percentages.round(1)
    })

    return allocation_df

if __name__ == "__main__":
    # Optional test block
    print("This is the allocation module for crop area suggestions.")
