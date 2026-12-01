import json
import sys
import time
import numpy as np
from cleaner import tokenize, load_split

SEED = 42
DIMENSIONS = 100
WINDOW = 5
NEGATIVE_SAMPLES = 5
MINIMUM_COUNT = 2
SUBSAMPLING_THRESHOLD = 1e-3
EPOCHS = 10
LEARNING_RATE = 0.025
BATCH_SIZE = 256
GOOGLE_PATH = "GoogleNews-vectors-negative300.bin"


def build_vocabulary(rows, minimum_count):
    counts = {}
    for headline, label in rows:
        for word in tokenize(headline):
            counts[word] = counts.get(word, 0) + 1
    words = [word for word in counts if counts[word] >= minimum_count]
    words.sort(key=lambda word: (-counts[word], word))
    index = {word: position for position, word in enumerate(words)}
    frequencies = np.array([counts[word] for word in words], dtype=np.float64)
    return words, index, frequencies


def headlines_to_ids(rows, index):
    sentences = []
    for headline, label in rows:
        ids = [index[word] for word in tokenize(headline) if word in index]
        if len(ids) > 1:
            sentences.append(np.array(ids))
    return sentences


def subsampling_keep_probabilities(frequencies):
    share = frequencies / frequencies.sum()
    return np.minimum(1.0, (np.sqrt(share / SUBSAMPLING_THRESHOLD) + 1) * SUBSAMPLING_THRESHOLD / share)


def make_training_pairs(sentences, keep_probabilities, generator):
    centers = []
    contexts = []
    for sentence in sentences:
        kept = sentence[generator.random(len(sentence)) < keep_probabilities[sentence]]
        for center_position in range(len(kept)):
            window = generator.integers(1, WINDOW + 1)
            for context_position in range(max(0, center_position - window), min(len(kept), center_position + window + 1)):
                if context_position != center_position:
                    centers.append(kept[center_position])
                    contexts.append(kept[context_position])
    return np.array(centers, dtype=np.int64), np.array(contexts, dtype=np.int64)


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def loss_and_gradients(input_vectors, output_vectors, centers, contexts, negatives):
    center = input_vectors[centers]
    context = output_vectors[contexts]
    negative = output_vectors[negatives]
    positive_scores = sigmoid(np.sum(center * context, axis=1))
    negative_scores = sigmoid(np.einsum("bd,bkd->bk", center, negative))
    loss = -np.sum(np.log(positive_scores + 1e-12)) - np.sum(np.log(1 - negative_scores + 1e-12))
    center_gradient = (positive_scores - 1)[:, None] * context + np.einsum("bk,bkd->bd", negative_scores, negative)
    context_gradient = (positive_scores - 1)[:, None] * center
    negative_gradient = negative_scores[:, :, None] * center[:, None, :]
    return loss, center_gradient, context_gradient, negative_gradient


def negative_sampler(frequencies, generator):
    weights = frequencies ** 0.75
    cumulative = np.cumsum(weights / weights.sum())

    def sample(shape):
        return np.minimum(np.searchsorted(cumulative, generator.random(shape)), len(frequencies) - 1)
    return sample


def train_skipgram(sentences, frequencies, dimensions, epochs, generator):
    vocabulary_size = len(frequencies)
    input_vectors = (generator.random((vocabulary_size, dimensions)) - 0.5) / dimensions
    output_vectors = np.zeros((vocabulary_size, dimensions))
    keep_probabilities = subsampling_keep_probabilities(frequencies)
    sample = negative_sampler(frequencies, generator)
    pair_count = len(make_training_pairs(sentences, keep_probabilities, generator)[0])
    total_steps = epochs * (pair_count // BATCH_SIZE + 1)
    step = 0
    for epoch in range(epochs):
        start = time.time()
        centers, contexts = make_training_pairs(sentences, keep_probabilities, generator)
        order = generator.permutation(len(centers))
        centers = centers[order]
        contexts = contexts[order]
        total_loss = 0.0
        for batch_start in range(0, len(centers), BATCH_SIZE):
            learning_rate = max(LEARNING_RATE * (1 - step / total_steps), LEARNING_RATE * 1e-4)
            batch_centers = centers[batch_start:batch_start + BATCH_SIZE]
            batch_contexts = contexts[batch_start:batch_start + BATCH_SIZE]
            batch_negatives = sample((len(batch_centers), NEGATIVE_SAMPLES))
            loss, center_gradient, context_gradient, negative_gradient = loss_and_gradients(input_vectors, output_vectors, batch_centers, batch_contexts, batch_negatives)
            np.add.at(input_vectors, batch_centers, -learning_rate * center_gradient)
            np.add.at(output_vectors, batch_contexts, -learning_rate * context_gradient)
            np.add.at(output_vectors, batch_negatives.ravel(), -learning_rate * negative_gradient.reshape(-1, dimensions))
            total_loss += loss
            step += 1
        print("epoch %d  pairs %d  mean loss %.4f  learning rate %.5f  %.1fs" % (epoch + 1, len(centers), total_loss / len(centers), learning_rate, time.time() - start))
    return input_vectors


def gradient_check():
    generator = np.random.default_rng(0)
    vocabulary_size, dimensions, batch_size, negative_count = 20, 6, 4, 3
    input_vectors = generator.normal(0, 0.5, (vocabulary_size, dimensions))
    output_vectors = generator.normal(0, 0.5, (vocabulary_size, dimensions))
    centers = generator.integers(0, vocabulary_size, batch_size)
    contexts = generator.integers(0, vocabulary_size, batch_size)
    negatives = generator.integers(0, vocabulary_size, (batch_size, negative_count))
    loss, center_gradient, context_gradient, negative_gradient = loss_and_gradients(input_vectors, output_vectors, centers, contexts, negatives)
    input_gradient = np.zeros_like(input_vectors)
    output_gradient = np.zeros_like(output_vectors)
    np.add.at(input_gradient, centers, center_gradient)
    np.add.at(output_gradient, contexts, context_gradient)
    np.add.at(output_gradient, negatives.ravel(), negative_gradient.reshape(-1, dimensions))
    step = 1e-6
    worst_error = 0.0
    for matrix, gradient in [(input_vectors, input_gradient), (output_vectors, output_gradient)]:
        for row in range(vocabulary_size):
            for column in range(dimensions):
                original = matrix[row, column]
                matrix[row, column] = original + step
                loss_plus = loss_and_gradients(input_vectors, output_vectors, centers, contexts, negatives)[0]
                matrix[row, column] = original - step
                loss_minus = loss_and_gradients(input_vectors, output_vectors, centers, contexts, negatives)[0]
                matrix[row, column] = original
                numeric = (loss_plus - loss_minus) / (2 * step)
                error = abs(numeric - gradient[row, column]) / max(1e-8, abs(numeric) + abs(gradient[row, column]))
                worst_error = max(worst_error, error)
    print("max relative error %.2e  (%s)" % (worst_error, "OK" if worst_error < 1e-5 else "FAIL"))


def save_vectors(prefix, words, matrix):
    np.save(prefix + ".npy", matrix.astype(np.float32))
    with open(prefix + "_vocab.json", "w", encoding="utf-8") as vocabulary_file:
        json.dump(words, vocabulary_file)


def load_vectors(prefix):
    matrix = np.load(prefix + ".npy")
    with open(prefix + "_vocab.json", encoding="utf-8") as vocabulary_file:
        words = json.load(vocabulary_file)
    index = {word: position for position, word in enumerate(words)}
    return index, matrix


def nearest_neighbours(index, matrix, word, count=6):
    if word not in index:
        return []
    words = sorted(index, key=index.get)
    unit = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    similarities = unit @ unit[index[word]]
    best = np.argsort(-similarities)[1:count + 1]
    return [(words[position], round(float(similarities[position]), 3)) for position in best]


def load_google_news(path, wanted):
    found = {}
    with open(path, "rb") as google_file:
        word_count, dimensions = [int(number) for number in google_file.readline().split()]
        vector_bytes = 4 * dimensions
        for _ in range(word_count):
            word = bytearray()
            while True:
                character = google_file.read(1)
                if character == b" ":
                    break
                if character != b"\n":
                    word.extend(character)
            key = word.decode("utf-8", errors="ignore").lower()
            if key in wanted and key not in found:
                found[key] = np.frombuffer(google_file.read(vector_bytes), dtype=np.float32)
            else:
                google_file.seek(vector_bytes, 1)
    words = sorted(found)
    return words, np.array([found[word] for word in words])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    if mode == "check":
        gradient_check()
    elif mode == "train":
        generator = np.random.default_rng(SEED)
        train_data = load_split("train.jsonl")
        words, index, frequencies = build_vocabulary(train_data, MINIMUM_COUNT)
        sentences = headlines_to_ids(train_data, index)
        print("vocabulary", len(words), "tokens", int(frequencies.sum()), "headlines", len(sentences))
        input_vectors = train_skipgram(sentences, frequencies, DIMENSIONS, EPOCHS, generator)
        save_vectors("w2v_scratch", words, input_vectors)
        for word in ["trump", "obama", "area", "man", "nation", "report", "study", "god", "love", "dead"]:
            print(word, nearest_neighbours(index, input_vectors, word))
    elif mode == "google":
        wanted = set()
        for split in ["train.jsonl", "dev.jsonl", "test.jsonl"]:
            for headline, label in load_split(split):
                wanted.update(tokenize(headline))
        start = time.time()
        words, matrix = load_google_news(GOOGLE_PATH, wanted)
        save_vectors("w2v_google", words, matrix)
        print("found %d of %d word types in %.0fs" % (len(words), len(wanted), time.time() - start))
        index = {word: position for position, word in enumerate(words)}
        for word in ["trump", "obama", "area", "man", "nation", "report"]:
            print(word, nearest_neighbours(index, matrix, word))
