import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import mlflow

# --- Configuration et Suivi ---
EXPERIMENT_NAME = "TP3_CNN_Computer_Vision"
mlflow.set_experiment(EXPERIMENT_NAME)
mlflow.tensorflow.autolog(disable=True)

# --- Constantes ---
NUM_CLASSES = 10
INPUT_SHAPE = (32, 32, 3) # CIFAR-10 est en 32x32x3
EPOCHS = 15 # Augmenté pour voir la convergence
BATCH_SIZE = 64

# 1. Chargement et Préparation des Données CIFAR-10
print("--- 1. Chargement et Préparation des Données CIFAR-10 ---")
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Normalisation et Conversion des labels
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Séparation Training (45000) / Validation (5000)
x_val = x_train[45000:]
y_val = y_train[45000:]
x_train = x_train[:45000]
y_train = y_train[:45000]

print(f"Taille Entraînement: {x_train.shape[0]}, Validation: {x_val.shape[0]}, Test: {x_test.shape[0]}")

# --- Fonctions d'Architecture ---

def create_basic_cnn():
    """Crée le modèle CNN de base (Exercice 2.1)."""
    model = keras.Sequential([
        keras.Input(shape=INPUT_SHAPE),
        
        # Bloc 1: Conv + ReLU + MaxPooling
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Bloc 2: Conv + ReLU + MaxPooling
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Bloc 3: Conv + ReLU
        layers.Conv2D(128, kernel_size=(3, 3), activation="relu"),
        
        # Aplatissement (From Image to Classification)
        layers.Flatten(),
        
        # Couches Dense (Classification)
        layers.Dropout(0.5), # Ajout d'un Dropout pour la régularisation
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="Basic_CNN")
    
    return model

def residual_block(x, filters, stride=1):
    """Implémente un Bloc Résiduel (Exercice 2.2)."""
    
    # Mémorisation de l'entrée (Shortcut)
    shortcut = x
    
    # --- Branche principale ---
    # 1. Conv (avec stride si nécessaire)
    x = layers.Conv2D(filters, kernel_size=3, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # 2. Conv
    x = layers.Conv2D(filters, kernel_size=3, strides=1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    
    # --- Adaptation du Shortcut (si la forme a changé) ---
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, kernel_size=1, strides=stride, use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
        
    # Addition Résiduelle (y = f(x) + x)
    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    return x

def create_resnet_like():
    """Crée un modèle CNN avec Blocs Résiduels (Exercice 2.2)."""
    inputs = keras.Input(shape=INPUT_SHAPE)
    
    # Couche initiale
    x = layers.Conv2D(64, kernel_size=3, strides=1, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    
    # Blocs Résiduels (Exemple de ResNet simple)
    x = residual_block(x, filters=64)
    x = residual_block(x, filters=128, stride=2) # Diminution de la taille spatiale
    x = residual_block(x, filters=256, stride=2) 

    # Classification
    x = layers.GlobalAveragePooling2D()(x) # Remplace Flatten + Dense, plus robuste
    x = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    
    model = keras.Model(inputs, x, name="ResNet_Like_CNN")
    return model

# --- Fonction d'Entraînement ---

def train_and_log_model(model_func, run_name):
    """Entraîne un modèle et enregistre les résultats avec MLflow."""
    
    with mlflow.start_run(run_name=run_name) as run:
        
        model = model_func()
        
        # Compilation
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\n[Démarrage] Entraînement du modèle: {model.name}")
        # model.summary() # Décommenter pour voir la structure des couches
        
        # Entraînement
        history = model.fit(
            x_train, y_train, 
            epochs=EPOCHS, 
            batch_size=BATCH_SIZE,
            validation_data=(x_val, y_val),
            verbose=1 
        )
        
        # Évaluation sur l'ensemble de test
        loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        
        # Log des métriques
        mlflow.log_param("architecture", model.name)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_metric("final_test_accuracy", test_acc)
        mlflow.log_metric("final_test_loss", loss)
        
        # Sauvegarde du modèle (comme artefact MLflow)
        mlflow.keras.save_model(model, "model_artefact")
        
        print(f"[Terminé] {model.name} -> Précision Test: {test_acc:.4f}")
        return test_acc

# --- Exécution des Exercices Pratiques ---

# 2.1 Exercice 1: CNN de Base
acc_cnn_base = train_and_log_model(create_basic_cnn, "CNN_Classification_Base")

# 2.2 Exercice 2: CNN avec Bloc Résiduel (ResNet-like)
acc_resnet_like = train_and_log_model(create_resnet_like, "CNN_Classification_ResNet")

print("\n--- 3. Conclusion ---")
print("Toutes les expérimentations sont enregistrées dans MLflow. Lancez 'python -m mlflow ui' pour l'analyse des courbes.")