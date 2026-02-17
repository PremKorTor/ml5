import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pickle
import glob

# Configuration
MODEL_DIR = 'examples'
DATA_PATH = 'data/class5data.csv'

def calculate_detailed_metrics(cm):
    """Calculate specific binary classification metrics"""
    tn, fp, fn, tp = cm.ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1_score,
        'specificity': specificity,
        'counts': {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}
    }

def main():
    # 1. Load Resources
    model_files = glob.glob(os.path.join(MODEL_DIR, 'travel_model_*.h5'))
    latest_model = max(model_files, key=os.path.getmtime)
    model = keras.models.load_model(latest_model)
    print(f"Loaded model: {latest_model}")
    
    with open(os.path.join(MODEL_DIR, 'preprocessing.pkl'), 'rb') as f:
        prep = pickle.load(f)
    scaler, encoders = prep['scaler'], prep['encoders']
    
    # 2. Prepare Data
    df = pd.read_csv(DATA_PATH)
    y_true = df['ProdTaken']
    X = df.drop('ProdTaken', axis=1)
    
    for col, le in encoders.items():
        X[col] = le.transform(X[col].astype(str))
    X_scaled = scaler.transform(X)
    
    # 3. Predict
    preds_proba = model.predict(X_scaled)
    y_pred = (preds_proba > 0.5).astype(int).flatten()
    
    # 4. Generate Visualizations
    cm = confusion_matrix(y_true, y_pred)

    # --- Plot 1: Standard Confusion Matrix (Green) ---
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    plt.title('Travel Product Purchase Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix_standard.png'))
    plt.close()

    # --- Plot 2: Normalized Confusion Matrix (Blue) ---
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=['Not Taken (0)', 'Taken (1)'], 
                yticklabels=['Not Taken (0)', 'Taken (1)'],
                cbar_kws={'label': 'Percentage'})
    plt.title('Normalized Confusion Matrix (Percentages)', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix_normalized.png'))
    plt.close()

    # 5. Generate and Save Text Report
    metrics = calculate_detailed_metrics(cm)
    class_report = classification_report(y_true, y_pred)
    
    report_path = os.path.join(MODEL_DIR, 'evaluation_metrics.txt')
    
    with open(report_path, 'w') as f:
        f.write("Model Evaluation Metrics\n")
        f.write("========================\n\n")
        f.write(f"Model File: {os.path.basename(latest_model)}\n\n")
        
        f.write("Overall Performance:\n")
        f.write(f"Accuracy:    {metrics['accuracy']:.4f}\n")
        f.write(f"Precision:   {metrics['precision']:.4f}\n")
        f.write(f"Recall:      {metrics['recall']:.4f}\n")
        f.write(f"F1 Score:    {metrics['f1']:.4f}\n")
        f.write(f"Specificity: {metrics['specificity']:.4f}\n\n")
        
        f.write("Confusion Matrix Counts:\n")
        f.write(f"True Positives (Taken correctly predicted):     {metrics['counts']['tp']}\n")
        f.write(f"True Negatives (Not Taken correctly predicted): {metrics['counts']['tn']}\n")
        f.write(f"False Positives (Predicted Taken but wasn't):   {metrics['counts']['fp']}\n")
        f.write(f"False Negatives (Predicted Not Taken but was):  {metrics['counts']['fn']}\n\n")
        
        f.write("Detailed Classification Report:\n")
        f.write(class_report)

    print(f"\nInference Complete.")
    print(f"1. Standard Matrix saved to: confusion_matrix_standard.png")
    print(f"2. Normalized Matrix saved to: confusion_matrix_normalized.png")
    print(f"3. Metrics saved to: {report_path}")
    print("\nConsole Report:")
    print(class_report)

if __name__ == "__main__":
    main()