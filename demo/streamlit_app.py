"""Démo Streamlit : reconnaissance de 10 races de chats et de chiens.

Le réseau ResNet18 (exporté au format ONNX) transforme la photo en 512 nombres ;
une régression logistique (scikit-learn 1.6.1) en déduit la race.
"""
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ONNX_PATH = MODELS_DIR / "resnet18_extractor.onnx"
CHOSEN = ["Abyssinian", "Bengal", "Birman", "Persian", "Siamese",
          "beagle", "boxer", "pug", "samoyed", "shiba inu"]
SEUIL = 0.4

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@st.cache_resource
def load_models():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1   # évite les erreurs de threads dans les conteneurs restreints
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ONNX_PATH), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    clf = joblib.load(MODELS_DIR / "clf_final.joblib")
    assert list(clf.classes_) == list(range(10))
    return session, clf


def preprocess(img):
    """Mêmes étapes que le notebook : petit côté à 256 px, recadrage central 224, normalisation."""
    img = img.convert("RGB")
    w, h = img.size
    if w <= h:
        new_w, new_h = 256, int(256 * h / w)
    else:
        new_w, new_h = int(256 * w / h), 256
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left, top = int(round((new_w - 224) / 2.0)), int(round((new_h - 224) / 2.0))
    img = img.crop((left, top, left + 224, top + 224))
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def predict_proba(img):
    session, clf = load_models()
    embedding = session.run(None, {"input": preprocess(img)})[0]
    return clf.predict_proba(embedding)[0]


st.set_page_config(page_title="Races de chats et de chiens", layout="centered")

# Garde-fou : un fichier ONNX de quelques Ko ne contient que le graphe, sans les poids.
if not ONNX_PATH.exists() or ONNX_PATH.stat().st_size < 1_000_000:
    st.error("Le fichier du modèle ONNX est manquant ou incomplet (moins de 1 Mo).")
    st.stop()
st.title("Reconnaissance de 10 races de chats et de chiens")
st.write("Races reconnues : " + ", ".join(CHOSEN) + ". "
         "Un autre animal recevra quand même une réponse parmi ces 10 races.")
st.caption("Ne dépose pas de photos de personnes. Le code de cette application n'enregistre pas les photos.")

uploaded = st.file_uploader("Photo d'un chat ou d'un chien", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        img = ImageOps.exif_transpose(Image.open(uploaded))
    except (UnidentifiedImageError, OSError):
        st.error("Ce fichier n'a pas pu être lu comme une image.")
        st.stop()

    st.image(img, width=320)
    proba = predict_proba(img)
    order = np.argsort(proba)[::-1][:3]

    st.subheader(f"{CHOSEN[order[0]]} ({proba[order[0]]:.0%})")
    if proba.max() < SEUIL:
        st.warning("Résultat incertain : la confiance est faible. "
                   "Essaie une photo plus nette où l'animal est bien visible.")
    for i in order:
        st.write(f"{CHOSEN[i]} : {proba[i]:.0%}")
        st.progress(float(proba[i]))