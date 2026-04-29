"""
Lithuanian Sentiment Analysis — Local Inference
================================================
Requirements:
    pip install transformers peft torch

Usage:
    python predict.py
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel

# Configuration
MODEL_DIR = "./xlmr_lora_lithuanian_final"  # path to unzipped folder with model and tokenizer
ID2LABEL  = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID  = {"negative": 0, "neutral": 1, "positive": 2}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load model and tokenizer
print("Loading model...")

base_model = AutoModelForSequenceClassification.from_pretrained(
    "FacebookAI/xlm-roberta-base",
    num_labels=3,
    id2label=ID2LABEL,
    label2id=LABEL2ID
)
model     = PeftModel.from_pretrained(base_model, MODEL_DIR)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model.to(device)
model.eval()
print("Model ready.\n")

# Prediction function
def predict(texts):
    """Predict sentiment for one or more Lithuanian texts."""
    if isinstance(texts, str):
        texts = [texts]

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=1)
    preds = torch.argmax(probs, dim=1)

    results = []
    for text, pred, prob in zip(texts, preds, probs):
        label      = ID2LABEL[pred.item()]
        confidence = prob[pred].item()
        print(f"  [{label.upper():>8}]  {confidence:.1%}  |  {text}")
        results.append({"text": text, "label": label, "confidence": confidence})

    return results


# Run
if __name__ == "__main__":
    print("\n=== Type your own text (Ctrl+C to quit) ===")
    while True:
        try:
            text = input("\nEnter Lithuanian text: ").strip()
            if text:
                predict(text)
        except KeyboardInterrupt:
            print("\nDone.")
            break