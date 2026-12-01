import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from cleaner import load_split
from metrics import report, mcnemar
from nb_alt import accuracy
from lr import to_dicts
from w2v import load_vectors
import emb_features

CONFIGURATIONS = [
    ["pool_scratch"],
    ["pool_google"],
    ["incongruity_scratch"],
    ["incongruity_google"],
    ["uni+bi", "pool_scratch"],
    ["uni+bi", "pool_google"],
    ["uni+bi", "incongruity_scratch"],
    ["uni+bi", "incongruity_google"],
    ["uni+bi", "pool_scratch", "incongruity_scratch"],
    ["uni+bi", "pool_google", "incongruity_google"],
]


def gold_labels(rows):
    return [label for headline, label in rows]


def dense_features(splits, index, matrix, kind):
    blocks = [emb_features.build_features(rows, index, matrix, kind) for rows in splits]
    scaler = StandardScaler().fit(blocks[0])
    return [csr_matrix(scaler.transform(block)) for block in blocks]


def print_incongruity_means(train_rows, train_features, name):
    gold = np.array(gold_labels(train_rows))
    print("\nincongruity features (%s), train means" % name)
    print("  %-42s %10s %10s" % ("feature", "not sarc", "sarcastic"))
    for column, feature in enumerate(emb_features.INCONGRUITY_FEATURE_NAMES):
        print("  %-42s %10.3f %10.3f" % (feature, train_features[gold == 0, column].mean(), train_features[gold == 1, column].mean()))


if __name__ == "__main__":
    train_data = load_split("train.jsonl")
    dev_data = load_split("dev.jsonl")
    test_data = load_split("test.jsonl")
    splits = [train_data, dev_data, test_data]
    train_gold, dev_gold, test_gold = gold_labels(train_data), gold_labels(dev_data), gold_labels(test_data)
    vectorizer = DictVectorizer()
    ngrams = [vectorizer.fit_transform(to_dicts(train_data, ["uni", "bi"]))]
    ngrams += [vectorizer.transform(to_dicts(rows, ["uni", "bi"])) for rows in splits[1:]]
    blocks = {"uni+bi": ngrams}
    for source in ["scratch", "google"]:
        index, matrix = load_vectors("w2v_" + source)
        blocks["pool_" + source] = dense_features(splits, index, matrix, "pool")
        blocks["incongruity_" + source] = dense_features(splits, index, matrix, "incongruity")
        print_incongruity_means(train_data, emb_features.build_features(train_data, index, matrix, "incongruity"), source)
    baseline_predictions = [int(line) for line in open("lr_uni+bi.txt")]
    print()
    for groups in CONFIGURATIONS:
        name = "+".join(groups)
        train_matrix, dev_matrix, test_matrix = [hstack([blocks[group][part] for group in groups]).tocsr() for part in range(3)]
        best_strength = None
        best_accuracy = -1
        for strength in [0.01, 0.03, 0.1, 0.3, 1, 3, 10]:
            model = LogisticRegression(C=strength, max_iter=3000)
            model.fit(train_matrix, train_gold)
            dev_accuracy = accuracy(dev_gold, list(model.predict(dev_matrix)))
            if dev_accuracy > best_accuracy:
                best_accuracy = dev_accuracy
                best_strength = strength
        model = LogisticRegression(C=best_strength, max_iter=3000)
        model.fit(train_matrix, train_gold)
        test_predictions = list(model.predict(test_matrix))
        report("lr " + name + " C " + str(best_strength) + " (dev accuracy %.4f)" % best_accuracy, test_gold, test_predictions)
        this_only, baseline_only, chi_squared, p_value = mcnemar(test_gold, test_predictions, baseline_predictions)
        print("  mcnemar vs lr uni+bi: this only right", this_only, "uni+bi only right", baseline_only, "p", round(p_value, 4))
        with open("lr_" + name + ".txt", "w") as predictions_file:
            for prediction in test_predictions:
                predictions_file.write(str(prediction) + "\n")
