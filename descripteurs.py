from skimage.feature import graycomatrix, graycoprops
import cv2
import numpy as np
from mahotas.features import haralick

def bio_taxo(image):
    return np.mean(image, axis=0)[:10].tolist() if image is not None else [0]*10

def glcm_gray(chemin):
    data=cv2.imread(chemin,0)
    co_matrice=graycomatrix(data,[1],[np.pi/2],None,symmetric=False,normed=True)
    contrast=graycoprops(co_matrice,'contrast')[0,0]
    dissimilarity=graycoprops(co_matrice,'dissimilarity')[0,0]
    correlation=graycoprops(co_matrice,'correlation')[0,0]
    homogeneity=graycoprops(co_matrice,'homogeneity')[0,0]
    energy=graycoprops(co_matrice,'energy')[0,0]
    ASM=graycoprops(co_matrice,'ASM')[0,0]
    features=[contrast,homogeneity,correlation,dissimilarity,energy,ASM]
    features=[float(x) for x in features]
    return features

def bit_feat(chemin):
    data=cv2.imread(chemin,0)
    features=bio_taxo(data)
    features=[float(x) for x in features]
    return features

def haralick_feat(chemin):
    data=cv2.imread(chemin,0)
    features=haralick(data).mean(0).tolist()
    features=[float(x) for x in features]
    return features

def glcm_RGB(chemin):
    img_rgb=cv2.imread(chemin,cv2.COLOR_BGR2RGB)
    carac=[]
    canals=['R','G','B']
    for i,_ in enumerate(canals):
        canal=img_rgb[:,:,i]
        co_matrice=graycomatrix(canal,[1],[np.pi/2],None,symmetric=False,normed=True)
        contrast=graycoprops(co_matrice,'contrast')[0,0]
        dissimilarity=graycoprops(co_matrice,'dissimilarity')[0,0]
        correlation=graycoprops(co_matrice,'correlation')[0,0]
        homogeneity=graycoprops(co_matrice,'homogeneity')[0,0]
        energy=graycoprops(co_matrice,'energy')[0,0]
        ASM=graycoprops(co_matrice,'ASM')[0,0]
        features=[contrast,homogeneity,correlation,dissimilarity,energy,ASM]
        features=[float(x) for x in features]
        carac.extend(features)
    return carac

def bit_feat_RGB(chemin):
    img_rgb=cv2.imread(chemin,cv2.COLOR_BGR2RGB)
    carac=[]
    canals=['R','G','B']
    for i,_ in enumerate(canals):
        canal=img_rgb[:,:,i]
        features=bio_taxo(canal)
        features=[float(x) for x in features]
        carac.extend(features)
    return carac

def haralick_feat_RGB(chemin):
    img_rgb=cv2.imread(chemin,cv2.COLOR_BGR2RGB)
    carac=[]
    canals=['R','G','B']
    for i,_ in enumerate(canals):
        canal=img_rgb[:,:,i]
        features=haralick(canal).mean(0).tolist()
        features=[float(x) for x in features]
        carac.extend(features)
    return carac

def extract_features(chemin, algo_choice):
    if algo_choice == 'GLCM':
        return glcm_RGB(chemin)
    elif algo_choice == 'Haralick':
        return haralick_feat_RGB(chemin)
    elif algo_choice == 'BiT':
        return bit_feat_RGB(chemin)
    elif algo_choice == 'Concaténation':
        return glcm_RGB(chemin) + haralick_feat_RGB(chemin) + bit_feat_RGB(chemin)
    return []