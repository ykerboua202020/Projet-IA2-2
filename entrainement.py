import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from descripteurs import extract_features

DATASET_PATH = './dataset'
ALGO_CHOICE = 'Concaténation'
MODEL_SAVE_PATH = 'best_model.pkl'
SIGNATURES_SAVE_PATH = 'signatures.npy'

def main():
    print(f"--- Début de l'extraction ({ALGO_CHOICE}) ---")
    data = []
    labels = []
    paths = []
    
    classes = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]
    class_map = {name: idx for idx, name in enumerate(classes)}
    
    for label_name in classes:
        folder_path = os.path.join(DATASET_PATH, label_name)
        for file in os.listdir(folder_path):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(folder_path, file)
                features = extract_features(img_path, ALGO_CHOICE)
                if features:
                    data.append(features)
                    labels.append(class_map[label_name])
                    paths.append(img_path)

    X = np.array(data)
    y = np.array(labels)
    
    print(f"Extraction terminée. Forme des données : {X.shape}")
    
    db_data = {
        'features': X,
        'labels': y,
        'paths': paths,
        'class_map': class_map
    }
    joblib.dump(db_data, SIGNATURES_SAVE_PATH)
    print("Base de données de signatures sauvegardée.")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'SVM': SVC(probability=True),
        'RandomForest': RandomForestClassifier(n_estimators=100),
        'DecisionTree': DecisionTreeClassifier(),
        'LogisticRegression': LogisticRegression(max_iter=1000)
    }
    
    best_model = None
    best_acc = 0
    best_name = ""

    print("\n--- Comparaison des Modèles ---")
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"{name} -> Accuracy: {acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_name = name
            
    print(f"\nMeilleur modèle : {best_name} avec {best_acc:.4f}")
    
    joblib.dump(best_model, MODEL_SAVE_PATH)
    print(f"Modèle sauvegardé sous {MODEL_SAVE_PATH}")

if __name__ == '__main__':
    if not os.path.exists(DATASET_PATH):
        print(f"ERREUR: Le dossier {DATASET_PATH} n'existe pas. Créez-le et mettez des images dedans.")
    else:
        main()