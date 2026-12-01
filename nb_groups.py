from cleaner import load_split
from metrics import report, mcnemar
from nb_alt import features, score, accuracy
from pragmatic_features import pragmatic_features
from polarity_features import lexicon_features, vader_features, roberta_features
from syntax_features import syntax_features

DISCRETE_GROUPS = {"pragmatic": pragmatic_features, "lexicon": lexicon_features, "vader": vader_features, "roberta": roberta_features, "syntax": syntax_features}
ALPHAS = [0.1, 0.25, 0.5, 0.75, 0.80, 0.85, 0.9, 1.0]


def tokens(headline, groups):
    result = features(headline, groups)
    for group in groups:
        if group in DISCRETE_GROUPS:
            for name, value in DISCRETE_GROUPS[group](headline).items():
                if type(value) is int:
                    result += [name] * value
    return result


def train(rows, groups):
    counts = {0: {}, 1: {}}
    totals = {0: 0, 1: 0}
    documents = {0: 0, 1: 0}
    vocabulary = set()
    for headline, label in rows:
        documents[label] += 1
        for token in tokens(headline, groups):
            counts[label][token] = counts[label].get(token, 0) + 1
            totals[label] += 1
            vocabulary.add(token)
    prior = {0: documents[0] / len(rows), 1: documents[1] / len(rows)}
    return {"counts": counts, "totals": totals, "vocab": vocabulary, "prior": prior}


def predict(model, token_lists, alpha):
    return [int(score(model, headline_tokens, 1, alpha) > score(model, headline_tokens, 0, alpha)) for headline_tokens in token_lists]


if __name__ == "__main__":
    train_data = load_split("train.jsonl")
    dev_data = load_split("dev.jsonl")
    test_data = load_split("test.jsonl")
    dev_gold = [label for headline, label in dev_data]
    test_gold = [label for headline, label in test_data]
    baseline_predictions = [int(line) for line in open("nb_alt_uni+bi.txt")]
    configurations = [("uni+bi+" + group, ["uni", "bi", group]) for group in DISCRETE_GROUPS]
    configurations.append(("uni+bi+all", ["uni", "bi"] + list(DISCRETE_GROUPS)))
    for name, groups in configurations:
        model = train(train_data, groups)
        dev_tokens = [tokens(headline, groups) for headline, label in dev_data]
        test_tokens = [tokens(headline, groups) for headline, label in test_data]
        best_alpha = max(ALPHAS, key=lambda alpha: accuracy(dev_gold, predict(model, dev_tokens, alpha)))
        test_predictions = predict(model, test_tokens, best_alpha)
        report("nb " + name + " alpha " + str(best_alpha), test_gold, test_predictions)
        this_only, baseline_only, chi_squared, p_value = mcnemar(test_gold, test_predictions, baseline_predictions)
        print("  mcnemar vs nb uni+bi: this only right", this_only, "uni+bi only right", baseline_only, "p", round(p_value, 4))
        with open("nb_alt_" + name + ".txt", "w") as predictions_file:
            for prediction in test_predictions:
                predictions_file.write(str(prediction) + "\n")
