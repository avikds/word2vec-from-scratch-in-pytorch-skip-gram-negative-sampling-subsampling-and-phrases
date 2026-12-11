"""
Word2Vec from Scratch in PyTorch: Skip-gram, Negative Sampling, Subsampling and Phrases

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_vocab
import random
from collections import Counter

# The corpus: simple sentences about 14 countries. One row per country: (country, capital, adjective, river).
# The order sets how often a country is written about: the first row most, the last rows least.
WORLD = [
    ("france", "paris", "french", "seine"),
    ("germany", "berlin", "german", "rhine"),
    ("italy", "rome", "italian", "tiber"),
    ("spain", "madrid", "spanish", "ebro"),
    ("russia", "moscow", "russian", "volga"),
    ("egypt", "cairo", "egyptian", "nile"),
    ("poland", "warsaw", "polish", "vistula"),
    ("china", "beijing", "chinese", "yangtze"),
    ("iraq", "baghdad", "iraqi", "tigris"),
    ("hungary", "budapest", "hungarian", "danube"),
    ("brazil", "brasilia", "brazilian", "amazon"),
    ("britain", "london", "british", "thames"),
    ("india", "new delhi", "indian", "ganges"),
    ("argentina", "buenos aires", "argentine", "parana"),
]

SLOTS = {
    "N": "man woman child teacher doctor student family friend worker driver singer farmer".split(),
    "V": "lives works stays studies waits sleeps eats".split(),
    "J": "old big busy quiet small famous cold warm".split(),
    "T": "morning evening summer winter week weekend".split(),
}

TEMPLATES = {
    "country": [
        "{X} is a {J} nation with a long border",
        "the government of {X} sits in {C}",
        "the {N} {V} in {X}",
        "{X} is a {J} country",
        "a {N} from {X} {V} at home",
        "the flag of {X} is {J}",
        "the {R} flows through {X}",
        "boats sail on the {R} in {X}",
        "the {N} {V} in {C} in {X}",
    ],
    "capital": [
        "{C} is the capital of {X}",
        "the {N} {V} in {C}",
        "the streets of {C} are {J} in the {T}",
        "the mayor of {C} is a {N}",
        "{C} is a {J} city",
        "a {N} from {C} {V} in the city",
        "the airport of {C} is {J}",
        "the {A} {N} {V} in {C}",
        "many {A} people work in {C}",
    ],
    "adjective": [
        "the {N} speaks {A}",
        "the {A} {N} {V} at home",
        "{A} food is {J}",
        "the {A} language is {J}",
        "many {A} people live in {X}",
        "the {R} is a long {A} river",
        "a {A} {N} {V} in the {T}",
        "people in {X} speak {A}",
        "the {A} language is spoken in {C}",
    ],
    "filler": [
        "the {N} {V} in the {T}",
        "a {N} and a {N} {V} at home",
        "the {T} is {J}",
        "it is a {J} {T} for a walk",
        "the {N} said that the {T} was {J}",
        "the {N} bought a {J} book",
        "the {N} {V} near the station",
    ],
}


def make_corpus(n, seed):
    """Generate n sentences using the synthetic country corpus."""
    rng = random.Random(seed)
    weights = [1 / (rank + 1) for rank in range(len(WORLD))]
    sentences = []

    for _ in range(n):
        if rng.random() < 0.25:
            kind, row = "filler", None
        else:
            kind, row = (
                ("country", "capital", "adjective")[rng.randrange(3)],
                rng.choices(WORLD, weights=weights)[0],
            )

        names = dict(zip("XCAR", row)) if row else {}
        template = TEMPLATES[kind][rng.randrange(len(TEMPLATES[kind]))]

        words = []

        for token in template.split():
            if token.startswith("{"):
                key = token[1:-1]

                if key in SLOTS:
                    words.append(SLOTS[key][rng.randrange(len(SLOTS[key]))])
                else:
                    words.extend(names[key].split())
            else:
                words.append(token)

        sentences.append(words)

    return sentences


def build_vocab(sentences, min_count=1):
    """
    Build a vocabulary from a collection of tokenized sentences.

    Args:
        sentences (list[list[str]]): A list of sentences, where each
            sentence is a list of lowercase word strings.
        min_count (int): Minimum frequency required for a word
            to be included in the vocabulary.

    Returns:
        tuple[list[str], list[int]]:
            words: Unique vocabulary words sorted by descending
                   frequency, with alphabetical ordering for ties.
            counts: Frequency of each word, aligned with words.
    """

    # Count the occurrences of every word across all sentences.
    word_counts = Counter(
        word
        for sentence in sentences
        for word in sentence
    )

    # Keep only words that satisfy the minimum frequency threshold.
    vocab_items = [
        (word, count)
        for word, count in word_counts.items()
        if count >= min_count
    ]

    # Sort by frequency (highest first).
    # For equal frequencies, sort alphabetically.
    vocab_items.sort(key=lambda item: (-item[1], item[0]))

    # Separate words and their corresponding frequencies.
    words = [word for word, count in vocab_items]
    counts = [count for word, count in vocab_items]

    return words, counts


def encode(sentences, words):
    """
    Convert tokenized sentences into lists of vocabulary IDs.

    Args:
        sentences (list[list[str]]): Input sentences containing words.
        words (list[str]): Vocabulary words, where each position
            represents the corresponding word ID.

    Returns:
        list[list[int]]:
            Encoded sentences, preserving their original order.
            Words absent from the vocabulary are dropped.
            Empty sentences are preserved.
    """

    # Create a mapping from each vocabulary word to its integer ID.
    word_to_id = {
        word: idx
        for idx, word in enumerate(words)
    }

    # Replace each known word with its vocabulary ID.
    # Words not present in the vocabulary are automatically dropped.
    # Empty sentences remain empty lists.
    encoded_sentences = [
        [
            word_to_id[word]
            for word in sentence
            if word in word_to_id
        ]
        for sentence in sentences
    ]

    return encoded_sentences

