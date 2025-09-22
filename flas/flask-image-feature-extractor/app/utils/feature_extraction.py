from flask import current_app
import numpy as np
import cv2
import torch
from skimage.feature import graycomatrix, graycoprops

model = YOLO("best_neu.pt")
features = []

def hook(module, input, output):
    features.append(output)

hook_handle = model.model.model[-2].register_forward_hook(hook)

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

def extract_glcm_features(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    df = pd.DataFrame()
    GLCM = graycomatrix(img, [1], [0])       
    df['Energy'] = graycoprops(GLCM, 'energy')[0]
    df['Corr'] = graycoprops(GLCM, 'correlation')[0]       
    df['Diss_sim'] = graycoprops(GLCM, 'dissimilarity')[0]       
    df['Homogen'] = graycoprops(GLCM, 'homogeneity')[0]       
    df['Contrast'] = graycoprops(GLCM, 'contrast')[0]

    GLCM2 = graycomatrix(img, [3], [0])       
    df['Energy2'] = graycoprops(GLCM2, 'energy')[0]
    df['Corr2'] = graycoprops(GLCM2, 'correlation')[0]       
    df['Diss_sim2'] = graycoprops(GLCM2, 'dissimilarity')[0]       
    df['Homogen2'] = graycoprops(GLCM2, 'homogeneity')[0]       
    df['Contrast2'] = graycoprops(GLCM2, 'contrast')[0]

    GLCM3 = graycomatrix(img, [5], [0])       
    df['Energy3'] = graycoprops(GLCM3, 'energy')[0]
    df['Corr3'] = graycoprops(GLCM3, 'correlation')[0]       
    df['Diss_sim3'] = graycoprops(GLCM3, 'dissimilarity')[0]       
    df['Homogen3'] = graycoprops(GLCM3, 'homogeneity')[0]       
    df['Contrast3'] = graycoprops(GLCM3, 'contrast')[0]

    GLCM4 = graycomatrix(img, [0], [np.pi/4])       
    df['Energy4'] = graycoprops(GLCM4, 'energy')[0]
    df['Corr4'] = graycoprops(GLCM4, 'correlation')[0]       
    df['Diss_sim4'] = graycoprops(GLCM4, 'dissimilarity')[0]       
    df['Homogen4'] = graycoprops(GLCM4, 'homogeneity')[0]       
    df['Contrast4'] = graycoprops(GLCM4, 'contrast')[0]
    
    GLCM5 = graycomatrix(img, [0], [np.pi/2])       
    df['Energy5'] = graycoprops(GLCM5, 'energy')[0]
    df['Corr5'] = graycoprops(GLCM5, 'correlation')[0]       
    df['Diss_sim5'] = graycoprops(GLCM5, 'dissimilarity')[0]       
    df['Homogen5'] = graycoprops(GLCM5, 'homogeneity')[0]       
    df['Contrast5'] = graycoprops(GLCM5, 'contrast')[0]

    df = df.drop(["Corr4", "Diss_sim4", "Contrast4", "Corr5", "Diss_sim5", "Homogen3", "Homogen4", "Homogen5", "Contrast5", "Energy5"], axis=1)
    return df.values.flatten()

def extract_yolo_features(image):
    im = cv2.resize(image, (640, 640))
    im = im.astype(np.float32) / 255.0
    im = torch.from_numpy(im.transpose(2, 0, 1)).unsqueeze(0)

    device = next(model.model.parameters()).device
    im = im.to(device)

    features.clear()
    with torch.no_grad():
        _ = model.model(im)

    feat_tensor = features[0].cpu()
    feat_vector = torch.nn.functional.adaptive_avg_pool2d(feat_tensor, 1).view(feat_tensor.shape[0], -1)
    return feat_vector.squeeze().numpy()