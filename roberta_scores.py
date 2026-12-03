import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from cleaner import load_split
from syntax_features import split_in_two

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
BATCH_SIZE = 64

if __name__ == "__main__":
    texts = set()
    for split in ["train.jsonl", "dev.jsonl", "test.jsonl"]:
        for headline, label in load_split(split):
            first_half, second_half = split_in_two(headline)
            texts.update([headline, " ".join(first_half), " ".join(second_half)])
    texts = sorted(texts)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()
    labels = [model.config.id2label[position] for position in range(model.config.num_labels)]
    scores = {}
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            inputs = tokenizer(batch, padding=True, return_tensors="pt")
            probabilities = torch.softmax(model(**inputs).logits, dim=1).tolist()
            for text, probability in zip(batch, probabilities):
                scores[text] = dict(zip(labels, probability))
            if start % (BATCH_SIZE * 100) == 0:
                print(start, "/", len(texts), flush=True)
    with open("roberta_scores.json", "w") as scores_file:
        json.dump(scores, scores_file)
