import numpy as np
from cleaner import load_split
from attention import trained_parameters, make_batch, forward, headline_words
from polarity_features import word_polarity

SEED = 42
POLAR = ("positive", "negative")


def attention_and_probability(headline):
    inputs, mask = make_batch([headline])
    state = forward(trained_parameters(), inputs, mask)
    return state["attention"][0], state["probabilities"][0]


def opposite_polarity_mass(headline):
    words = headline_words(headline)
    polarities = [word_polarity(word) for word in words]
    if "positive" not in polarities or "negative" not in polarities:
        return None
    attention, probability = attention_and_probability(headline)
    observed = []
    uniform = []
    for row, polarity in enumerate(polarities):
        if polarity in POLAR:
            opposite = [column for column, other in enumerate(polarities) if other in POLAR and other != polarity]
            observed.append(attention[row, opposite].sum())
            uniform.append(len(opposite) / len(words))
    return np.mean(observed), np.mean(uniform)


def deletion_flips(headline, generator):
    words = headline_words(headline)
    if len(words) < 2:
        return None
    attention, probability = attention_and_probability(headline)
    most_attended = int(attention.sum(axis=0).argmax())
    random_position = int(generator.integers(len(words)))
    flips = []
    for position in [most_attended, random_position]:
        shorter = " ".join(words[:position] + words[position + 1:])
        flips.append((attention_and_probability(shorter)[1] > 0.5) != (probability > 0.5))
    return flips


if __name__ == "__main__":
    test_data = load_split("test.jsonl")
    print("attention from a polar word to opposite-polarity words, headlines with both polarities")
    print("%-15s %6s %10s %16s" % ("class", "count", "observed", "if uniform"))
    for label, name in [(0, "not sarcastic"), (1, "sarcastic")]:
        masses = [opposite_polarity_mass(headline) for headline, gold in test_data if gold == label]
        masses = [mass for mass in masses if mass is not None]
        print("%-15s %6d %10.3f %16.3f" % (name, len(masses), np.mean([mass[0] for mass in masses]), np.mean([mass[1] for mass in masses])))
    generator = np.random.default_rng(SEED)
    flips = [deletion_flips(headline, generator) for headline, gold in test_data]
    flips = [flip for flip in flips if flip is not None]
    print("\ndeletion test on", len(flips), "test headlines")
    print("  prediction flips after removing the most attended word: %.3f" % np.mean([flip[0] for flip in flips]))
    print("  prediction flips after removing a random word:          %.3f" % np.mean([flip[1] for flip in flips]))
