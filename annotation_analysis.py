import csv
import os
from collections import Counter

MODELS = [
    ("nb-1 uni+bi", "nb_alt_uni+bi.txt"),
    ("nb-2", "naive_bayes.txt"),
    ("lr uni+bi", "lr_uni+bi.txt"),
    ("lr all features", "lr_uni+bi+pragmatic+lexicon+vader+roberta+syntax+incongruity.txt"),
    ("lr+attention", "lr_uni+bi+pragmatic+lexicon+vader+roberta+syntax+incongruity+attention.txt"),
    ("attention alone", "attention_alone.txt"),
    ("gemma zero shot", "llm_google_gemma-4-E4B-it-Q4_K_M_zero_shot.txt"),
    ("gemma few shot", "llm_google_gemma-4-E4B-it-Q4_K_M_few_shot.txt"),
]


def read_annotation(path):
    return {int(row["id"]): row["type"].strip() for row in csv.DictReader(open(path)) if row["type"].strip()}


def cohen_kappa(first, second):
    shared = [identifier for identifier in first if identifier in second]
    observed = sum(first[identifier] == second[identifier] for identifier in shared) / len(shared)
    first_counts = Counter(first[identifier] for identifier in shared)
    second_counts = Counter(second[identifier] for identifier in shared)
    expected = sum(first_counts[code] * second_counts[code] for code in first_counts) / len(shared) ** 2
    return len(shared), observed, (observed - expected) / (1 - expected)


if __name__ == "__main__":
    types = read_annotation("annotation_300.csv")
    repeat = read_annotation("annotation_repeat_50.csv")
    if repeat:
        count, agreement, kappa = cohen_kappa(types, repeat)
        print("re-annotation: %d headlines, raw agreement %.3f, cohen's kappa %.3f\n" % (count, agreement, kappa))
    codes = sorted(set(types.values()))
    type_counts = Counter(types.values())
    print("%-18s" % "recall by type" + "".join("%10s" % code for code in codes))
    print("%-18s" % "headlines" + "".join("%10d" % type_counts[code] for code in codes))
    for name, path in MODELS:
        if not os.path.exists(path):
            continue
        predictions = [int(line) for line in open(path)]
        recalls = []
        for code in codes:
            identifiers = [identifier for identifier, annotated in types.items() if annotated == code]
            recalls.append(sum(predictions[identifier] for identifier in identifiers) / len(identifiers))
        print("%-18s" % name + "".join("%10.3f" % recall for recall in recalls))
