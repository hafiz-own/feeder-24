import timm
from transformers import AutoModel, AutoTokenizer
from sentence_transformers import SentenceTransformer

for n in ["resnet50.a1_in1k", "efficientnet_b0.ra_in1k", "convnext_tiny.fb_in22k_ft_in1k"]:
    timm.create_model(n, pretrained=True)
for n in ["distilbert-base-uncased"]:
    AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)
SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
