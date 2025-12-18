import streamlit as st
import cv2
import numpy as np
import joblib
import os
from PIL import Image
from descripteurs import extract_features
from distances import get_distance

MODEL_PATH = 'best_model.pkl'
SIGNATURES_PATH = 'signatures.npy'

st.set_page_config(page_title="Projet CBIR IA2", layout="wide")

st.title("🔍 Système CBIR Hybride avec Classification")
st.markdown("Lien GitHub du projet: https://github.com/ykerboua202020/Projet-IA2-2")

st.sidebar.header("Paramètres")
dist_choice = st.sidebar.selectbox("Mesure de Distance", 
                                   ['Euclidienne', 'Manhattan', 'Tchebychev', 'Canberra'])
top_n = st.sidebar.slider("Nombre d'images similaires", 1, 20, 5)
descriptor_choice = st.sidebar.selectbox("Descripteur (Doit correspondre à l'entraînement)", 
                                         ['Concaténation', 'GLCM', 'Haralick', 'BiT'])

@st.cache_resource
def load_data():
    try:
        model = joblib.load(MODEL_PATH)
        db_data = joblib.load(SIGNATURES_PATH)
        return model, db_data
    except Exception as e:
        st.error(f"Erreur de chargement : {e}. Avez-vous lancé entrainement.py ?")
        return None, None

model, db_data = load_data()

uploaded_file = st.file_uploader("Téléverser une image requête", type=['jpg', 'png', 'jpeg'])

if uploaded_file is not None and model is not None:
    col1, col2 = st.columns([1, 2])
    image = Image.open(uploaded_file)
    img_array = np.array(image)
    
    temp_path = "temp_query.jpg"
    image.save(temp_path)
    
    with col1:
        st.image(image, caption="Image Requête", use_container_width=True)

    features = extract_features(temp_path, descriptor_choice)
    feat_vector = np.array([features])

    pred_idx = model.predict(feat_vector)[0]
    
    class_map_inv = {v: k for k, v in db_data['class_map'].items()}
    pred_label = class_map_inv[pred_idx]
    
    with col2:
        st.subheader("Résultat de la Classification")
        st.success(f"Classe Prédite : **{pred_label}**")
        st.info("La recherche CBIR est maintenant restreinte à cette classe.")

    indices_classe = np.where(db_data['labels'] == pred_idx)[0]
    
    if len(indices_classe) == 0:
        st.warning("Aucune image de cette classe trouvée dans la base de données.")
    else:
        distances = []
        for idx in indices_classe:
            db_feat = db_data['features'][idx]
            d = get_distance(features, db_feat, dist_choice)
            distances.append((d, db_data['paths'][idx]))
        
        distances.sort(key=lambda x: x[0])
        
        st.subheader(f"Top {top_n} Images Similaires (Classe : {pred_label})")
        
        cols = st.columns(5)
        for i in range(min(top_n, len(distances))):
            dist, img_path = distances[i]
            with cols[i % 5]:
                try:
                    res_img = Image.open(img_path)
                    st.image(res_img, caption=f"Dist: {dist:.2f}", use_container_width=True)
                except:
                    st.write("Image introuvable")

    if os.path.exists(temp_path):
        os.remove(temp_path)