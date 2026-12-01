import numpy as np
from cleaner import tokenize

STOPWORDS = set("""a an the of to in on for at by with from into onto about over under after before
during since until as and or but nor so yet if then than that this these those it its it's
is are was were be been being am has have had do does did will would shall should can could
may might must not no i me my we us our you your he him his she her they them their who whom
whose which what when where why how all any each some such only own same too very just up
down out off again further there here s t""".split())

INCONGRUITY_FEATURE_NAMES = [
    "similarity_max_of_most_similar", "similarity_min_of_most_similar",
    "similarity_max_of_least_similar", "similarity_min_of_least_similar",
    "weighted_similarity_max_of_most_similar", "weighted_similarity_min_of_most_similar",
    "weighted_similarity_max_of_least_similar", "weighted_similarity_min_of_least_similar",
    "few_content_words"]


def pooled_vector(headline, index, matrix):
    rows = [index[word] for word in tokenize(headline) if word in index]
    if not rows:
        return np.zeros(2 * matrix.shape[1])
    vectors = matrix[rows]
    return np.concatenate([vectors.mean(axis=0), vectors.max(axis=0)])


def content_words(headline, index):
    words = []
    positions = []
    for position, word in enumerate(tokenize(headline)):
        if word.isalpha() and word not in STOPWORDS and word in index:
            words.append(word)
            positions.append(position)
    return words, positions


def incongruity_features(headline, index, unit_matrix):
    words, positions = content_words(headline, index)
    if len(words) < 2:
        return np.array([0.0] * 8 + [1.0])
    vectors = unit_matrix[[index[word] for word in words]]
    similarities = vectors @ vectors.T
    positions = np.array(positions, dtype=np.float64)
    distances = np.abs(positions[:, None] - positions[None, :])
    np.fill_diagonal(distances, 1.0)
    weighted = similarities / distances ** 2
    diagonal = np.eye(len(words), dtype=bool)
    features = []
    for table in [similarities, weighted]:
        most_similar = np.where(diagonal, -np.inf, table).max(axis=1)
        least_similar = np.where(diagonal, np.inf, table).min(axis=1)
        features += [most_similar.max(), most_similar.min(), least_similar.max(), least_similar.min()]
    return np.array(features + [0.0])


def normalise_rows(matrix):
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)


def build_features(rows, index, matrix, kind):
    unit_matrix = normalise_rows(matrix)
    features = []
    for headline, label in rows:
        if kind == "pool":
            features.append(pooled_vector(headline, index, matrix))
        else:
            features.append(incongruity_features(headline, index, unit_matrix))
    return np.array(features)
