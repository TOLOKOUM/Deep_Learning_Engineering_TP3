# 👁️ DL_Engineering_TP3 : Réseaux Neuronaux Convolutifs (CNN) et Vision par Ordinateur

## 🌟 Aperçu du Projet

Ce dépôt contient l'implémentation du Travail Pratique 3 (*TP 3*), axé sur la conception et l'évaluation des **Réseaux Neuronaux Convolutifs (CNN)** pour les tâches de Vision par Ordinateur.

Le TP explore l'implémentation d'architectures modernes (CNN de base, **Blocs Résiduels/ResNet**) sur le jeu de données **CIFAR-10**.

### Jeu de Données
* **CIFAR-10** (classification de 10 catégories d'images couleurs 32x32).

---

## 🛠️ Prise en Main et Structure

### 2. Configuration et Lancement

1.  **Configuration :** Installez les dépendances :
    ```
    pip install -r requirements.txt
    ```

2.  **Entraînement :** Exécutez le script pour entraîner les deux modèles et enregistrer les runs dans MLflow :
    ```
    python cnn_classification.py
    ```

3.  **Visualisation :** Lancez l'interface MLflow pour comparer les courbes de perte (Loss) et de précision (Accuracy) :
    ```
    python -m mlflow ui
     ```
   
    Accédez à l'interface sur **`http://127.0.0.1:5000`**.



