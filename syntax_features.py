from functools import lru_cache
from nltk import pos_tag
from cleaner import tokenize


@lru_cache(maxsize=None)
def tagged_words(headline):
    return pos_tag(tokenize(headline))


def split_in_two(headline):
    words = tokenize(headline)
    for mark in [":", ","]:
        if mark in words[1:-1]:
            position = words.index(mark, 1)
            return words[:position], words[position + 1:]
    for position, (word, tag) in enumerate(tagged_words(headline)):
        if tag.startswith("VB") and 0 < position < len(words) - 1:
            return words[:position], words[position:]
    return words[:len(words) // 2], words[len(words) // 2:]


def syntax_features(headline):
    tags = [tag for word, tag in tagged_words(headline)]
    features = {}
    for length in [1, 2, 3]:
        for start in range(len(tags) - length + 1):
            name = "pos_" + str(length) + ":" + "_".join(tags[start:start + length])
            features[name] = features.get(name, 0) + 1
    features["pos_start:" + "_".join(tags[:3])] = 1
    return features
