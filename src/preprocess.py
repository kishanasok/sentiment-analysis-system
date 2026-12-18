
import pandas as pd
import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

files = [
    "dataset/train_all.csv",
    "dataset/val_all.csv",
    "dataset/test_all.csv"
]

for file in files:
    data = pd.read_csv(file)

    cleaned_sentences = []
    valid_rows = []
    for i, sentence in enumerate(data["sentence"]):
        if isinstance(sentence, str) and sentence.strip() != "":
            sentence = clean_text(sentence)
            if sentence != "":
                cleaned_sentences.append(sentence)
                valid_rows.append(i)

    data = data.iloc[valid_rows].copy()
    data["sentence"] = cleaned_sentences

    data = data[data["sentence"] != ""]
    output_file = file.replace(".csv", "_cleaned.csv")
    data.to_csv(output_file, index=False)
print("All datasets processed!")
