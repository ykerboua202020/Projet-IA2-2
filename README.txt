Projet 2 : Application Web CBIR avec Classification Automatique (IA2)
Ce projet implémente un système de recherche d'images par le contenu (CBIR - Content-Based Image Retrieval) hybride. Contrairement à une recherche standard qui compare une image requête à toute une base de données, ce système utilise d'abord un modèle d'Intelligence Artificielle pour prédire la classe de l'image, puis restreint la recherche de similarité uniquement aux images de cette classe.
📋 Table des Matières
Architecture et Choix Techniques
Structure du Projet
Étapes de Développement
Installation
Instructions d'Exécution
🛠 Architecture et Choix Techniques
Le projet est divisé en deux phases distinctes : une phase "Hors ligne" (Entraînement) et une phase "En ligne" (Application Web).
1. Extraction de Caractéristiques (Descriptors)
Nous transformons les images en vecteurs numériques pour permettre leur analyse mathématique.
GLCM (Gray Level Co-occurrence Matrix) : Analyse la texture (contraste, homogénéité, énergie, etc.) sur les 3 canaux RGB.
Haralick : Statistiques avancées de texture basées sur la librairie mahotas.
BiT (Bio-Inspired Taxonomy) : Descripteur statistique global (moyenne des pixels) servant de signature de couleur/intensité.
Concaténation : Fusion des trois méthodes précédentes pour créer une signature visuelle riche et robuste.
2. Classification (Machine Learning)
Pour la prédiction de classe, nous utilisons la librairie Scikit-learn.
Comparaison de modèles : Le script teste automatiquement plusieurs algorithmes (KNN, SVM, Random Forest, Decision Tree, Logistic Regression).
Sélection : Le modèle avec la meilleure "Accuracy" (précision globale) est automatiquement sauvegardé pour l'application.
3. Calcul de Similarité
Une fois la classe prédite, la similarité visuelle est calculée via des distances mathématiques (Euclidienne, Manhattan, Tchebychev, Canberra) entre le vecteur de l'image requête et ceux de la base de données.
4. Interface Web
Streamlit : Choisi pour sa simplicité et sa capacité à transformer des scripts Python de traitement de données en applications Web interactives rapidement.
📂 Structure du Projet
code
Code
Projet-CBIR/
│
├── dataset/                # Dossier contenant les images (ex: dataset/chat/image1.jpg)
│   ├── classe_A/
│   └── classe_B/
│
├── descripteurs.py         # Module contenant les algorithmes GLCM, Haralick, BiT
├── distances.py            # Module contenant les formules mathématiques de distance
├── entrainement.py         # Script d'extraction, d'entraînement et de sauvegarde du modèle
├── app.py                  # Application Web Streamlit (Interface utilisateur)
│
├── best_model.pkl          # (Généré) Le modèle IA entraîné
└── signatures.npy          # (Généré) Base de données des signatures visuelles
🚀 Étapes de Développement
Le développement a suivi la logique séquentielle suivante :
Préparation des données : Création d'une structure capable de lire un dossier d'images classées par sous-dossiers.
Implémentation des Descripteurs (descripteurs.py) : Développement des fonctions pour transformer les images (matrices de pixels) en listes de nombres flottants. Intégration de la gestion des couleurs (RGB).
Module d'Entraînement (entrainement.py) :
Extraction massive des signatures de tout le dataset.
Division des données (Train/Test split 80/20).
Entraînement de 5 modèles différents et comparaison automatique.
Sauvegarde du gagnant via joblib.
Implémentation des Distances (distances.py) : Codage des métriques pour comparer deux vecteurs.
Interface Utilisateur (app.py) :
Chargement du modèle et des signatures sauvegardés.
Logique hybride : Prédiction de classe -> Filtrage -> Calcul de distance -> Affichage.
Ajout de paramètres interactifs (choix de la distance, nombre d'images).
💻 Installation
Assurez-vous d'avoir Python installé. Installez les dépendances nécessaires via pip :
code
Bash
pip install opencv-python-headless numpy pandas scikit-learn scikit-image mahotas streamlit scipy joblib pillow
Note : Si vous êtes sur un environnement local avec écran, opencv-python suffit à la place de opencv-python-headless.
▶️ Instructions d'Exécution
Étape 1 : Préparation du Dataset
Créez un dossier nommé dataset à la racine du projet. Organisez vos images dans des sous-dossiers portant le nom de leur classe.
Exemple : dataset/chien/photo1.jpg, dataset/chat/photo2.jpg.
Étape 2 : Entraînement du Modèle
Lancez le script d'entraînement. Ce script va lire les images, extraire les caractéristiques (par défaut "Concaténation"), comparer les modèles et sauvegarder le meilleur résultat.
code
Bash
python entrainement.py
Sortie attendue : Création des fichiers best_model.pkl et signatures.npy.
Étape 3 : Lancement de l'Application
Lancez l'interface Web avec Streamlit :
code
Bash
streamlit run app.py
Une page web s'ouvrira automatiquement (généralement sur http://localhost:8501).
Étape 4 : Utilisation
Dans la barre latérale, choisissez la mesure de distance et le descripteur.
⚠️ Important : Le descripteur choisi dans l'application doit correspondre à celui utilisé dans entrainement.py (Par défaut : "Concaténation").
Cliquez sur "Browse files" pour téléverser une image.
L'application affichera :
L'image requête.
La classe prédite (ex: "Chat").
Les images les plus similaires visuellement appartenant à cette même classe.