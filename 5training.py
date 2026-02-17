import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
from datetime import datetime
import pickle

# Configuration
DATA_PATH = 'data/class5data.csv'
MODEL_SAVE_DIR = 'examples'
EPOCHS = 50
BATCH_SIZE = 32

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def preprocess_data(df):
    # Fill missing values
    df = df.fillna(df.median(numeric_only=True))
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    X = df.drop('ProdTaken', axis=1)
    y = df['ProdTaken']

    # Encode categorical variables
    label_encoders = {}
    for col in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale numerical variables
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    return X_train, X_val, y_train, y_val, scaler, label_encoders

def build_model(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def main():
    print("Loading and preprocessing data...")
    df = pd.read_csv(DATA_PATH)
    X_train, X_val, y_train, y_val, scaler, encoders = preprocess_data(df)

    # Save preprocessing tools for inference
    with open(os.path.join(MODEL_SAVE_DIR, 'preprocessing.pkl'), 'wb') as f:
        pickle.dump({'scaler': scaler, 'encoders': encoders}, f)

    model = build_model(X_train.shape[1])
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(MODEL_SAVE_DIR, f'travel_model_{timestamp}.h5')

    callbacks = [
        ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    ]

    print("Starting training...")
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), 
                        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks)

    # --- OUTPUT: Training History Plot (Screenshot 2) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy Plot
    ax1.plot(history.history['accuracy'], label='Train Acc')
    ax1.plot(history.history['val_accuracy'], label='Val Acc')
    ax1.set_title('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.legend(loc='lower right')
    
    # Loss Plot
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Loss')
    ax2.set_xlabel('Epoch')
    ax2.legend(loc='upper right')
    
    plot_path = os.path.join(MODEL_SAVE_DIR, f'history_{timestamp}.png')
    plt.savefig(plot_path)
    print(f"Training history saved to {plot_path}")
    
    model.save(os.path.join(MODEL_SAVE_DIR, 'travel_model_final.h5'))
    print("Training Complete.")

if __name__ == "__main__":
    main()