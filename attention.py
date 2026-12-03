import sys
from functools import lru_cache
import numpy as np
from cleaner import tokenize, load_split
from metrics import report
from w2v import load_vectors

KEY_DIMENSIONS = 64
LEARNING_RATE = 1e-3
REGULARISATION = 1e-4
BATCH_SIZE = 64
MAXIMUM_EPOCHS = 30
PATIENCE = 3
SEED = 42
INDEX, MATRIX = load_vectors("w2v_google")
WEIGHT_NAMES = ["query", "key", "value", "output"]


def headline_words(headline):
    return [word for word in tokenize(headline) if word in INDEX]


def positional_encodings(length, dimensions):
    positions = np.arange(length)[:, None]
    frequencies = np.exp(-np.log(10000.0) * np.arange(0, dimensions, 2) / dimensions)
    encodings = np.zeros((length, dimensions))
    encodings[:, 0::2] = np.sin(positions * frequencies)
    encodings[:, 1::2] = np.cos(positions * frequencies)
    return encodings / np.sqrt(dimensions / 2)


def make_batch(headlines):
    word_lists = [headline_words(headline) for headline in headlines]
    length = max(1, max(len(words) for words in word_lists))
    dimensions = MATRIX.shape[1]
    encodings = positional_encodings(length, dimensions)
    inputs = np.zeros((len(headlines), length, dimensions))
    mask = np.zeros((len(headlines), length))
    for row, words in enumerate(word_lists):
        inputs[row, :len(words)] = MATRIX[[INDEX[word] for word in words]] + encodings[:len(words)]
        mask[row, :max(1, len(words))] = 1
    return inputs, mask


def initial_parameters(dimensions, generator):
    return {
        "query": generator.normal(0, 1 / np.sqrt(dimensions), (dimensions, KEY_DIMENSIONS)),
        "key": generator.normal(0, 1 / np.sqrt(dimensions), (dimensions, KEY_DIMENSIONS)),
        "value": generator.normal(0, 1 / np.sqrt(dimensions), (dimensions, KEY_DIMENSIONS)),
        "output": generator.normal(0, 1 / np.sqrt(KEY_DIMENSIONS), KEY_DIMENSIONS),
        "bias": np.zeros(1),
    }


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def forward(parameters, inputs, mask):
    queries = inputs @ parameters["query"]
    keys = inputs @ parameters["key"]
    values = inputs @ parameters["value"]
    scores = queries @ keys.transpose(0, 2, 1) / np.sqrt(KEY_DIMENSIONS)
    scores = np.where(mask[:, None, :] == 1, scores, -1e9)
    exponentials = np.exp(scores - scores.max(axis=2, keepdims=True))
    attention = exponentials / exponentials.sum(axis=2, keepdims=True)
    hidden = attention @ values
    pooling_weights = mask / mask.sum(axis=1, keepdims=True)
    pooled = (hidden * pooling_weights[:, :, None]).sum(axis=1)
    probabilities = sigmoid(pooled @ parameters["output"] + parameters["bias"])
    return {"queries": queries, "keys": keys, "values": values, "attention": attention, "pooling_weights": pooling_weights, "pooled": pooled, "probabilities": probabilities}


def loss_and_gradients(parameters, inputs, mask, labels):
    state = forward(parameters, inputs, mask)
    probabilities = state["probabilities"]
    loss = -np.mean(labels * np.log(probabilities + 1e-12) + (1 - labels) * np.log(1 - probabilities + 1e-12))
    loss += REGULARISATION / 2 * sum(np.sum(parameters[name] ** 2) for name in WEIGHT_NAMES)
    output_error = (probabilities - labels) / len(labels)
    pooled_gradient = output_error[:, None] * parameters["output"][None, :]
    hidden_gradient = pooled_gradient[:, None, :] * state["pooling_weights"][:, :, None]
    attention = state["attention"]
    attention_gradient = hidden_gradient @ state["values"].transpose(0, 2, 1)
    values_gradient = attention.transpose(0, 2, 1) @ hidden_gradient
    scores_gradient = attention * (attention_gradient - (attention_gradient * attention).sum(axis=2, keepdims=True)) / np.sqrt(KEY_DIMENSIONS)
    queries_gradient = scores_gradient @ state["keys"]
    keys_gradient = scores_gradient.transpose(0, 2, 1) @ state["queries"]
    flat_inputs = inputs.reshape(-1, inputs.shape[2])
    gradients = {
        "query": flat_inputs.T @ queries_gradient.reshape(-1, KEY_DIMENSIONS),
        "key": flat_inputs.T @ keys_gradient.reshape(-1, KEY_DIMENSIONS),
        "value": flat_inputs.T @ values_gradient.reshape(-1, KEY_DIMENSIONS),
        "output": state["pooled"].T @ output_error,
        "bias": np.array([output_error.sum()]),
    }
    for name in WEIGHT_NAMES:
        gradients[name] += REGULARISATION * parameters[name]
    return loss, gradients


def gradient_check():
    generator = np.random.default_rng(0)
    parameters = initial_parameters(5, generator)
    inputs = generator.normal(0, 1, (3, 4, 5))
    mask = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]], dtype=float)
    labels = np.array([1.0, 0.0, 1.0])
    loss, gradients = loss_and_gradients(parameters, inputs, mask, labels)
    step = 1e-6
    for name in parameters:
        numeric = np.zeros_like(parameters[name])
        for position in np.ndindex(parameters[name].shape):
            original = parameters[name][position]
            parameters[name][position] = original + step
            loss_plus = loss_and_gradients(parameters, inputs, mask, labels)[0]
            parameters[name][position] = original - step
            loss_minus = loss_and_gradients(parameters, inputs, mask, labels)[0]
            parameters[name][position] = original
            numeric[position] = (loss_plus - loss_minus) / (2 * step)
        error = np.linalg.norm(numeric - gradients[name]) / (np.linalg.norm(numeric) + np.linalg.norm(gradients[name]))
        print("%-6s relative error %.2e  (%s)" % (name, error, "OK" if error < 1e-6 else "FAIL"))


def run(parameters, headlines):
    states = []
    for start in range(0, len(headlines), BATCH_SIZE):
        inputs, mask = make_batch(headlines[start:start + BATCH_SIZE])
        states.append(forward(parameters, inputs, mask))
    probabilities = np.concatenate([state["probabilities"] for state in states])
    pooled = np.concatenate([state["pooled"] for state in states])
    return probabilities, pooled


def accuracy(parameters, rows):
    probabilities, pooled = run(parameters, [headline for headline, label in rows])
    return np.mean((probabilities > 0.5) == np.array([label for headline, label in rows]))


def train(train_rows, dev_rows):
    generator = np.random.default_rng(SEED)
    parameters = initial_parameters(MATRIX.shape[1], generator)
    first_moment = {name: np.zeros_like(value) for name, value in parameters.items()}
    second_moment = {name: np.zeros_like(value) for name, value in parameters.items()}
    step = 0
    best_accuracy = -1
    best_parameters = None
    epochs_without_improvement = 0
    for epoch in range(MAXIMUM_EPOCHS):
        order = generator.permutation(len(train_rows))
        total_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = [train_rows[position] for position in order[start:start + BATCH_SIZE]]
            inputs, mask = make_batch([headline for headline, label in batch])
            labels = np.array([label for headline, label in batch], dtype=np.float64)
            loss, gradients = loss_and_gradients(parameters, inputs, mask, labels)
            step += 1
            for name in parameters:
                first_moment[name] = 0.9 * first_moment[name] + 0.1 * gradients[name]
                second_moment[name] = 0.999 * second_moment[name] + 0.001 * gradients[name] ** 2
                corrected_first = first_moment[name] / (1 - 0.9 ** step)
                corrected_second = second_moment[name] / (1 - 0.999 ** step)
                parameters[name] -= LEARNING_RATE * corrected_first / (np.sqrt(corrected_second) + 1e-8)
            total_loss += loss * len(batch)
        dev_accuracy = accuracy(parameters, dev_rows)
        print("epoch %d  train loss %.4f  dev accuracy %.4f" % (epoch + 1, total_loss / len(train_rows), dev_accuracy), flush=True)
        if dev_accuracy > best_accuracy:
            best_accuracy = dev_accuracy
            best_parameters = {name: value.copy() for name, value in parameters.items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break
    return best_parameters


@lru_cache(maxsize=None)
def trained_parameters():
    return dict(np.load("attention_weights.npz"))


def attention_features(headline):
    inputs, mask = make_batch([headline])
    pooled = forward(trained_parameters(), inputs, mask)["pooled"][0]
    return {"attention_" + str(position): value for position, value in enumerate(pooled)}


if __name__ == "__main__":
    if sys.argv[1] == "check":
        gradient_check()
    elif sys.argv[1] == "train":
        test_data = load_split("test.jsonl")
        parameters = train(load_split("train.jsonl"), load_split("dev.jsonl"))
        np.savez("attention_weights.npz", **parameters)
        probabilities, pooled = run(parameters, [headline for headline, label in test_data])
        test_predictions = [int(probability > 0.5) for probability in probabilities]
        report("attention alone", [label for headline, label in test_data], test_predictions)
        with open("attention_alone.txt", "w") as predictions_file:
            for prediction in test_predictions:
                predictions_file.write(str(prediction) + "\n")
