import json
from nltk.sentiment import SentimentIntensityAnalyzer
from cleaner import tokenize
from syntax_features import split_in_two

SUFFIXES = ["s", "es", "d", "ed", "ing", "ly"]
VADER = SentimentIntensityAnalyzer()


def load_lexicon(path):
    exact_words = {}
    stemmed_words = {}
    for line in open(path):
        fields = dict(field.split("=") for field in line.split())
        polarity = fields.get("priorpolarity", fields.get("polarity"))
        exact_words[fields["word1"]] = polarity
        if fields["stemmed1"] == "y":
            stemmed_words[fields["word1"]] = polarity
    return exact_words, stemmed_words


EXACT_WORDS, STEMMED_WORDS = load_lexicon("mpqa_lexicon.tff")
ROBERTA_SCORES = json.load(open("roberta_scores.json"))


def word_polarity(word):
    if word in EXACT_WORDS:
        return EXACT_WORDS[word]
    for suffix in SUFFIXES:
        if word.endswith(suffix) and word[:-len(suffix)] in STEMMED_WORDS:
            return STEMMED_WORDS[word[:-len(suffix)]]
    return None


def lexicon_features(headline):
    polarities = [word_polarity(word) for word in tokenize(headline)]
    positive = polarities.count("positive")
    negative = polarities.count("negative")
    return {"lexicon_positive": positive, "lexicon_negative": negative, "lexicon_both": int(positive > 0 and negative > 0)}


def lexicon_polarity(headline):
    counts = lexicon_features(headline)
    total = counts["lexicon_positive"] + counts["lexicon_negative"]
    return (counts["lexicon_positive"] - counts["lexicon_negative"]) / total if total else 0.0


def vader_polarity(text):
    return VADER.polarity_scores(text)["compound"]


def roberta_polarity(text):
    scores = ROBERTA_SCORES[text]
    return scores["positive"] - scores["negative"]


def polarity_label(polarity):
    if polarity >= 0.05:
        return "positive"
    if polarity <= -0.05:
        return "negative"
    return "neutral"


def sentiment_features(headline, name, polarity_function):
    polarity = polarity_function(headline)
    first_half, second_half = split_in_two(headline)
    half_labels = {polarity_label(polarity_function(" ".join(first_half))), polarity_label(polarity_function(" ".join(second_half)))}
    return {
        name + "_polarity": polarity,
        name + "_label_" + polarity_label(polarity): 1,
        name + "_gap": abs(polarity - lexicon_polarity(headline)),
        name + "_flip": int(half_labels == {"positive", "negative"}),
    }


def vader_features(headline):
    return sentiment_features(headline, "vader", vader_polarity)


def roberta_features(headline):
    return sentiment_features(headline, "roberta", roberta_polarity)
