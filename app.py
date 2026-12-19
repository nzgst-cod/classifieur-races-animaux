#App.py
import joblib
import torch
import gradio as gr
from torchvision import models, transforms



CHOSEN = ["Abyssinian", "Bengal", "Birman", "Persian", "Siamese",
          "beagle", "boxer", "pug", "samoyed", "shiba inu"]
SEUIL = 0.4

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

extractor = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
extractor.fc = torch.nn.Identity()
extractor.eval()

clf = joblib.load("clf_final.joblib")
assert list(clf.classes_) == list(range(10))


def predire(img):
    if img is None:
        return {}, ""
    x = preprocess(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        emb = extractor(x).numpy()
    p = clf.predict_proba(emb)[0]
    resultat = {CHOSEN[i]: float(p[i]) for i in range(10)}
    msg = ("Résultat incertain : la confiance est faible. "
           "Essaie une photo plus nette où l'animal est bien visible."
           if p.max() < SEUIL else "")
    return resultat, msg


demo = gr.Interface(
    fn=predire,
    inputs=gr.Image(type="pil", label="Photo d'un chat ou d'un chien"),
    outputs=[gr.Label(num_top_classes=3, label="Race la plus probable"),
             gr.Markdown()],
    title="Reconnaissance de 10 races de chats et de chiens",
    description="Races reconnues : Abyssinian, Bengal, Birman, Persian, Siamese, "
                "beagle, boxer, pug, samoyed, shiba inu. Un autre animal recevra quand "
                "même une réponse parmi ces 10 races. Ne dépose pas de photos de personnes.",
    flagging_mode="never",
)

demo.launch()