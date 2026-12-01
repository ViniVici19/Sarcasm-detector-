import re
from cleaner import tokenize

INTENSIFIERS = {"very", "really", "so", "too", "totally", "absolutely", "completely", "extremely", "incredibly", "truly", "literally", "utterly", "entirely", "seriously", "super", "highly", "deeply"}
EXTREME_WORDS = {"all", "every", "everyone", "everything", "everybody", "never", "always", "nothing", "nobody", "entire", "forever", "ever", "best", "worst", "greatest", "most", "least", "whole", "only", "single", "perfect", "total"}
INTERJECTIONS = {"wow", "oh", "ah", "yay", "ugh", "hey", "huh", "ouch", "oops", "whoa", "yikes", "duh", "hooray", "alas", "phew", "aww", "ha", "haha", "lol", "omg", "meh", "yes", "no", "please"}
QUOTED_SPAN = re.compile(r"(^|\s)['\"‘“][^'\"‘’“”]+['\"’”](?=\s|$|[,.:;?!])")


def pragmatic_features(headline):
    words = tokenize(headline)
    numbers = [word for word in words if word.isdigit()]
    return {
        "intensifiers": sum(word in INTENSIFIERS for word in words),
        "extreme_words": sum(word in EXTREME_WORDS for word in words),
        "interjections": sum(word in INTERJECTIONS for word in words),
        "numbers": len(numbers),
        "large_number": int(any(len(number) >= 4 for number in numbers)),
        "question_mark": int("?" in words),
        "exclamation_mark": int("!" in words),
        "quoted_span": int(QUOTED_SPAN.search(headline) is not None),
    }
