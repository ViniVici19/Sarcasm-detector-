import math
from cleaner import load_split, tokenize
from nb_alt import train, predict, accuracy

GROUPS = ["uni", "bi"]
LENGTH_BUCKETS = [(1, 6), (7, 9), (10, 12), (13, 100)]


def contribution(model, feature, alpha):
    if feature not in model["vocab"]:
        return 0.0
    vocabulary_size = len(model["vocab"])
    sarcastic = (model["counts"][1].get(feature, 0) + alpha) / (model["totals"][1] + alpha * vocabulary_size)
    not_sarcastic = (model["counts"][0].get(feature, 0) + alpha) / (model["totals"][0] + alpha * vocabulary_size)
    return math.log(sarcastic / not_sarcastic)


def log_odds(model, headline, alpha):
    words = tokenize(headline)
    total = math.log(model["prior"][1] / model["prior"][0])
    total += sum(contribution(model, "uni:" + word, alpha) for word in words)
    total += sum(contribution(model, "bi:" + previous + "_" + word, alpha) for previous, word in zip(words, words[1:]))
    return total


def double_counted_evidence(model, headline, alpha):
    words = tokenize(headline)
    total = 0.0
    for previous, word in zip(words, words[1:]):
        bigram = contribution(model, "bi:" + previous + "_" + word, alpha)
        first = contribution(model, "uni:" + previous, alpha)
        second = contribution(model, "uni:" + word, alpha)
        if bigram * first > 0 and bigram * second > 0:
            total += abs(bigram)
    return total


def mean(values):
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    train_data = load_split("train.jsonl")
    dev_data = load_split("dev.jsonl")
    test_data = load_split("test.jsonl")
    model = train(train_data, GROUPS)
    dev_gold = [label for headline, label in dev_data]
    alpha = max([0.1, 0.25, 0.5, 0.75, 0.80, 0.85, 0.9, 1.0], key=lambda value: accuracy(dev_gold, predict(model, dev_data, GROUPS, value)))
    naive_bayes = [int(line) for line in open("nb_alt_uni+bi.txt")]
    logistic = [int(line) for line in open("lr_uni+bi.txt")]
    outcomes = {"both right": [], "only lr right": [], "only nb right": [], "both wrong": []}
    for (headline, gold), naive_bayes_prediction, logistic_prediction in zip(test_data, naive_bayes, logistic):
        key = {(True, True): "both right", (False, True): "only lr right", (True, False): "only nb right", (False, False): "both wrong"}[(naive_bayes_prediction == gold, logistic_prediction == gold)]
        outcomes[key].append((headline, gold))
    print("naive bayes uni+bi (alpha %s) against logistic regression uni+bi on test" % alpha)
    print("%-15s %6s %12s %14s %18s" % ("outcome", "count", "words", "|nb log odds|", "double counted"))
    for key, rows in outcomes.items():
        print("%-15s %6d %12.2f %14.2f %18.2f" % (key, len(rows), mean([len(tokenize(headline)) for headline, gold in rows]), mean([abs(log_odds(model, headline, alpha)) for headline, gold in rows]), mean([double_counted_evidence(model, headline, alpha) for headline, gold in rows])))
    print("\naccuracy by headline length")
    print("%-8s %6s %8s %8s" % ("words", "count", "nb", "lr"))
    for shortest, longest in LENGTH_BUCKETS:
        positions = [position for position, (headline, gold) in enumerate(test_data) if shortest <= len(tokenize(headline)) <= longest]
        gold = [test_data[position][1] for position in positions]
        print("%-8s %6d %8.3f %8.3f" % ("%d-%d" % (shortest, longest), len(positions), accuracy(gold, [naive_bayes[position] for position in positions]), accuracy(gold, [logistic[position] for position in positions])))
    print("\nheadlines only lr gets right, most confident naive bayes mistakes first")
    examples = sorted(outcomes["only lr right"], key=lambda row: -abs(log_odds(model, row[0], alpha)))[:10]
    for headline, gold in examples:
        words = tokenize(headline)
        evidence = [("uni:" + word, contribution(model, "uni:" + word, alpha)) for word in words]
        evidence += [("bi:" + previous + "_" + word, contribution(model, "bi:" + previous + "_" + word, alpha)) for previous, word in zip(words, words[1:])]
        strongest = sorted(evidence, key=lambda pair: -abs(pair[1]))[:4]
        print("gold %d  nb log odds %6.2f  %s" % (gold, log_odds(model, headline, alpha), headline))
        print("        " + ", ".join("%s %.2f" % pair for pair in strongest))
