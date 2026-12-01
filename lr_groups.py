from collections import Counter
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from cleaner import load_split
from metrics import report, mcnemar
from nb_alt import features, accuracy
from pragmatic_features import pragmatic_features
from polarity_features import lexicon_features, vader_features, roberta_features
from syntax_features import syntax_features
from attention import attention_features
from emb_features import INCONGRUITY_FEATURE_NAMES, incongruity_features, normalise_rows
from w2v import load_vectors

GOOGLE_INDEX, GOOGLE_MATRIX = load_vectors("w2v_google")
GOOGLE_UNIT_MATRIX = normalise_rows(GOOGLE_MATRIX)


def incongruity_dictionary(headline):
    return dict(zip(INCONGRUITY_FEATURE_NAMES, incongruity_features(headline, GOOGLE_INDEX, GOOGLE_UNIT_MATRIX)))


FEATURE_GROUPS = {
    "uni+bi": lambda headline: Counter(features(headline, ["uni", "bi"])),
    "pragmatic": pragmatic_features,
    "lexicon": lexicon_features,
    "vader": vader_features,
    "roberta": roberta_features,
    "syntax": syntax_features,
    "incongruity": incongruity_dictionary,
    "attention": attention_features,
}
HAND_BUILT_GROUPS = ["pragmatic", "lexicon", "vader", "roberta", "syntax", "incongruity"]
CONFIGURATIONS = [[group] for group in HAND_BUILT_GROUPS + ["attention"]]
CONFIGURATIONS += [["uni+bi", group] for group in HAND_BUILT_GROUPS + ["attention"]]
CONFIGURATIONS += [["uni+bi"] + HAND_BUILT_GROUPS, ["uni+bi"] + HAND_BUILT_GROUPS + ["attention"]]


def group_dictionaries(rows):
    return {group: [function(headline) for headline, label in rows] for group, function in FEATURE_GROUPS.items()}


def merged_dictionaries(group_table, groups):
    merged = [{} for headline in group_table["uni+bi"]]
    for group in groups:
        for dictionary, group_dictionary in zip(merged, group_table[group]):
            dictionary.update(group_dictionary)
    return merged


def gold_labels(rows):
    return [label for headline, label in rows]


def print_class_means(group_table, gold):
    dictionaries = merged_dictionaries(group_table, ["pragmatic", "lexicon", "vader", "roberta"])
    print("%-24s %14s %10s" % ("feature", "not sarcastic", "sarcastic"))
    for name in sorted(set().union(*dictionaries)):
        means = []
        for label in [0, 1]:
            values = [dictionary.get(name, 0) for dictionary, gold_label in zip(dictionaries, gold) if gold_label == label]
            means.append(sum(values) / len(values))
        print("%-24s %14.3f %10.3f" % (name, means[0], means[1]))


if __name__ == "__main__":
    train_data = load_split("train.jsonl")
    dev_data = load_split("dev.jsonl")
    test_data = load_split("test.jsonl")
    train_gold, dev_gold, test_gold = gold_labels(train_data), gold_labels(dev_data), gold_labels(test_data)
    train_table, dev_table, test_table = group_dictionaries(train_data), group_dictionaries(dev_data), group_dictionaries(test_data)
    baseline_predictions = [int(line) for line in open("lr_uni+bi.txt")]
    print_class_means(train_table, train_gold)
    for groups in CONFIGURATIONS:
        name = "+".join(groups)
        vectorizer = DictVectorizer()
        train_matrix = vectorizer.fit_transform(merged_dictionaries(train_table, groups))
        dev_matrix = vectorizer.transform(merged_dictionaries(dev_table, groups))
        test_matrix = vectorizer.transform(merged_dictionaries(test_table, groups))
        best_strength = None
        best_accuracy = -1
        for strength in [0.01, 0.03, 0.1, 0.3, 1, 3, 10]:
            model = LogisticRegression(C=strength, max_iter=5000)
            model.fit(train_matrix, train_gold)
            dev_accuracy = accuracy(dev_gold, list(model.predict(dev_matrix)))
            if dev_accuracy > best_accuracy:
                best_accuracy = dev_accuracy
                best_strength = strength
        model = LogisticRegression(C=best_strength, max_iter=5000)
        model.fit(train_matrix, train_gold)
        test_predictions = list(model.predict(test_matrix))
        report("lr " + name + " C " + str(best_strength) + " (dev accuracy %.4f)" % best_accuracy, test_gold, test_predictions)
        this_only, baseline_only, chi_squared, p_value = mcnemar(test_gold, test_predictions, baseline_predictions)
        print("  mcnemar vs lr uni+bi: this only right", this_only, "uni+bi only right", baseline_only, "p", round(p_value, 4))
        with open("lr_" + name + ".txt", "w") as predictions_file:
            for prediction in test_predictions:
                predictions_file.write(str(prediction) + "\n")
