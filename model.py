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

# Step 2 - merge_phrases
def phrase_scores(sentences, delta):
    """
    Calculate the phrase score for every bigram occurring in the corpus.

    The score is calculated using the formula:

        score(w_i, w_j) =
            (count(w_i, w_j) - delta) /
            (count(w_i) * count(w_j))

    Args:
        sentences (list[list[str]]): A list of tokenized sentences.
        delta (float): Discounting parameter used in the phrase score.

    Returns:
        dict: A dictionary mapping each observed bigram tuple
              (w_i, w_j) to its corresponding phrase score.

    Notes:
        - Word counts are calculated across the entire corpus.
        - Bigram counts include only adjacent words within the same sentence.
        - Bigrams never cross sentence boundaries.
    """

    # Count individual word occurrences across the entire corpus.
    word_counts = Counter(
        word
        for sentence in sentences
        for word in sentence
    )

    # Count adjacent word pairs within each sentence.
    bigram_counts = Counter(
        (sentence[i], sentence[i + 1])
        for sentence in sentences
        for i in range(len(sentence) - 1)
    )

    # Calculate the phrase score for every observed bigram.
    scores = {}

    for (word_i, word_j), count in bigram_counts.items():

        # Apply the bigram scoring formula.
        score = (
            count - delta
        ) / (
            word_counts[word_i] * word_counts[word_j]
        )

        scores[(word_i, word_j)] = score

    return scores


def merge_phrases(sentences, delta, threshold):
    """
    Merge adjacent words into phrase tokens when their phrase score
    is strictly greater than the specified threshold.

    Args:
        sentences (list[list[str]]): A list of tokenized sentences.
        delta (float): Discounting parameter used in phrase scoring.
        threshold (float): Minimum phrase score required for merging.

    Returns:
        list[list[str]]: New sentences with qualifying adjacent
                         bigrams merged using an underscore.

    Notes:
        - Phrase scores are calculated once using the original input.
        - Each sentence is scanned from left to right.
        - A merged pair becomes one token, and scanning continues
          after both original words.
        - The input sentences are not modified.
    """

    # Calculate phrase scores using the original sentences.
    scores = phrase_scores(sentences, delta)

    # Store the resulting sentences without modifying the input.
    merged_sentences = []

    # Process each sentence independently.
    for sentence in sentences:

        merged_sentence = []
        i = 0

        # Scan the sentence from left to right.
        while i < len(sentence):

            # Check whether a next word exists.
            if i + 1 < len(sentence):

                bigram = (sentence[i], sentence[i + 1])

                # Merge the two words only when their score
                # is strictly greater than the threshold.
                if scores[bigram] > threshold:

                    merged_word = (
                        sentence[i] + "_" + sentence[i + 1]
                    )

                    merged_sentence.append(merged_word)

                    # Skip both words because they form one phrase.
                    i += 2

                    continue

            # Keep the current word unchanged if it cannot be merged.
            merged_sentence.append(sentence[i])

            i += 1

        merged_sentences.append(merged_sentence)

    return merged_sentences

# Step 3 - subsample
import math


def keep_probs(counts, t):
    """
    Calculate the probability of keeping each word in the vocabulary.

    The probability is calculated using the Word2Vec subsampling formula:

        P(keep w_i) = min(1, sqrt(t / f(w_i)))

    where:
        f(w_i) = count(w_i) / total_number_of_tokens
        t = subsampling threshold.

    Args:
        counts (list[int]): Frequency of each vocabulary word.
        t (float): Subsampling threshold.

    Returns:
        list[float]: Probability of keeping each word, aligned with
                     the input counts.

    Notes:
        - Probabilities are capped at 1.0.
        - Words whose frequency is below or equal to t are always kept.
    """

    # Calculate the total number of tokens in the corpus.
    total = sum(counts)

    # Handle an empty vocabulary or a corpus with no counted tokens.
    if total == 0:
        return [1.0] * len(counts)

    # Calculate the keep probability for each vocabulary word.
    probabilities = []

    for count in counts:

        # A word with zero frequency cannot occur in the corpus.
        if count == 0:
            probabilities.append(1.0)
            continue

        # Calculate the relative frequency of the word.
        frequency = count / total

        # Calculate the subsampling probability and cap it at 1.0.
        probability = min(1.0, math.sqrt(t / frequency))

        probabilities.append(probability)

    return probabilities


def subsample(sent_ids, keep, rng):
    """
    Subsample sentences by randomly discarding frequent words.

    Each token is retained when:

        rng.random() < keep[token_id]

    Args:
        sent_ids (list[list[int]]): Sentences represented as
                                    vocabulary word IDs.
        keep (list[float]): Probability of keeping each vocabulary word.
        rng (random.Random): Random number generator used for sampling.

    Returns:
        list[list[int]]: New sentences containing only retained tokens.

    Notes:
        - Exactly one random draw is made for every token.
        - Tokens are processed sentence by sentence, from left to right.
        - The original sentence structure is preserved.
        - Empty sentences are retained.
        - The input sentences are not modified.
    """

    # Store the resulting subsampled sentences.
    sampled_sentences = []

    # Process each sentence independently.
    for sentence in sent_ids:

        sampled_sentence = []

        # Process every token in its original order.
        for token in sentence:

            # Generate exactly one random number for this token,
            # even when its keep probability is 1.0.
            draw = rng.random()

            # Retain the token if the random draw is below its
            # corresponding keep probability.
            if draw < keep[token]:
                sampled_sentence.append(token)

        # Preserve the sentence, even if all its tokens were removed.
        sampled_sentences.append(sampled_sentence)

    return sampled_sentences

# Step 4 - skipgram_pairs
def skipgram_pairs(sent_ids, window, rng):
    """
    Generate Skip-gram (center, context) training pairs using
    a randomly sized context window.

    For every word position i in each sentence:
        1. Draw a random window size R between 1 and window.
        2. Collect all context words within R positions of i.
        3. Exclude the center word itself.
        4. Append (center, context) pairs in left-to-right order.

    Args:
        sent_ids (list[list[int]]): Sentences represented as
                                    vocabulary word IDs.
        window (int): Maximum context window size.
        rng (random.Random): Random number generator used to
                             determine the context window size.

    Returns:
        list[tuple[int, int]]: Skip-gram training pairs, where
                               each tuple contains (center, context).

    Notes:
        - The random window size is drawn independently for every
          word position.
        - Both endpoints of the context window are inclusive.
        - The center word is excluded from its context.
        - Context words are processed in increasing position order.
        - Exactly one random draw is made for every token.
        - Pairs never cross sentence boundaries.
        - Positions with no available context still consume a
          random window-size draw.
    """

    # Store all generated (center, context) pairs.
    pairs = []

    # Process each sentence independently.
    for sentence in sent_ids:

        sentence_length = len(sentence)

        # Visit every word position from left to right.
        for i in range(sentence_length):

            # Draw a random context window size.
            # Both 1 and window are included.
            R = rng.randint(1, window)

            # Determine the valid context boundaries.
            start = max(0, i - R)
            end = min(sentence_length, i + R + 1)

            # Get the center word ID.
            center = sentence[i]

            # Visit context positions in increasing order.
            for j in range(start, end):

                # Exclude the center word itself.
                if j == i:
                    continue

                # Get the context word ID.
                context = sentence[j]

                # Append the (center, context) training pair.
                pairs.append((center, context))

    return pairs

# Step 5 - SkipGram
import torch
import torch.nn as nn


class SkipGram(nn.Module):
    """
    Skip-gram Word2Vec model with separate input and output embeddings.

    Each word has:
        - An input vector (center word representation).
        - An output vector (context word representation).

    The model calculates the dot product between the input vector
    of each center word and the output vector of its context word.
    """

    def __init__(self, vocab_size, dim):
        """
        Initialize the Skip-gram model.

        Args:
            vocab_size (int): Number of unique words in the vocabulary.
            dim (int): Dimensionality of the word embeddings.

        Attributes:
            in_vectors (nn.Embedding): Input embedding table initialized
                uniformly within [-0.5/dim, 0.5/dim].
            out_vectors (nn.Embedding): Output embedding table initialized
                with zeros.
        """

        super().__init__()

        # Create the input embedding table.
        self.in_vectors = nn.Embedding(vocab_size, dim)

        # Initialize input embeddings uniformly in the specified range.
        nn.init.uniform_(
            self.in_vectors.weight,
            -0.5 / dim,
            0.5 / dim
        )

        # Create the output embedding table.
        self.out_vectors = nn.Embedding(vocab_size, dim)

        # Initialize all output embeddings to zero.
        nn.init.zeros_(self.out_vectors.weight)

    def forward(self, centers, contexts):
        """
        Calculate center-context dot products.

        Args:
            centers (torch.Tensor):
                Long tensor of shape (B,) containing center word IDs.

            contexts (torch.Tensor):
                Long tensor of shape (B,) containing one context word
                per center, or shape (B, K) containing K contexts
                per center.

        Returns:
            torch.Tensor:
                Dot products of shape (B,) or (B, K), respectively.

        Notes:
            No bias, hidden layer, or activation function is used.
        """

        # Look up the input embeddings of the center words.
        center_vectors = self.in_vectors(centers)

        # Look up the output embeddings of the context words.
        context_vectors = self.out_vectors(contexts)

        # Case 1: One context word per center.
        if contexts.dim() == 1:

            # Calculate the dot product along the embedding dimension.
            scores = torch.sum(
                center_vectors * context_vectors,
                dim=-1
            )

        # Case 2: Multiple context words per center.
        elif contexts.dim() == 2:

            # Expand center embeddings to shape (B, 1, dim)
            # so they can be compared with all K context embeddings.
            center_vectors = center_vectors.unsqueeze(1)

            # Calculate dot products along the embedding dimension.
            # Resulting shape: (B, K).
            scores = torch.sum(
                center_vectors * context_vectors,
                dim=-1
            )

        else:
            raise ValueError(
                "contexts must have shape (B,) or (B, K)."
            )

        return scores

# Step 6 - softmax_loss
import torch.nn.functional as F


def softmax_loss(model, centers, contexts):
    """
    Calculate the Skip-gram loss using the full softmax objective.

    For each center word, calculate the probability of every
    vocabulary word being its context using the softmax function.

    The probability is:

        P(context | center) =
            exp(v_context' . v_center) /
            sum_w exp(v_w' . v_center)

    The loss is the mean negative log-likelihood of the
    actual context words across the batch.

    Args:
        model (SkipGram): Skip-gram model containing input and
                          output embedding tables.
        centers (torch.Tensor): Long tensor of shape (B,)
                                containing center word IDs.
        contexts (torch.Tensor): Long tensor of shape (B,)
                                 containing corresponding context
                                 word IDs.

    Returns:
        torch.Tensor: Scalar tensor representing the mean
                      negative log-likelihood over the batch.

    Notes:
        - Scores are calculated against the entire vocabulary.
        - The output embedding table is transposed before
          matrix multiplication.
        - F.log_softmax is used for numerical stability.
        - The loss is averaged over the batch.
    """

    # Retrieve input embeddings for the center words.
    # Shape: (B, dim)
    center_vectors = model.in_vectors(centers)

    # Retrieve the complete output embedding table.
    # Shape: (vocab_size, dim)
    output_vectors = model.out_vectors.weight

    # Calculate scores for every vocabulary word.
    # Shape: (B, vocab_size)
    scores = torch.matmul(
        center_vectors,
        output_vectors.T
    )

    # Apply numerically stable log-softmax over the vocabulary.
    # Shape: (B, vocab_size)
    log_probs = F.log_softmax(scores, dim=1)

    # Select the log-probability of each actual context word.
    # Shape: (B, 1)
    target_log_probs = log_probs.gather(
        dim=1,
        index=contexts.unsqueeze(1)
    )

    # Calculate the mean negative log-likelihood.
    loss = -target_log_probs.mean()

    return loss

# Step 7 - noise_distribution
def noise_distribution(counts, power=0.75):
    """
    Construct the negative-sampling noise distribution.

    The probability assigned to each word is:

        P_n(w) = U(w) ** power / Z

    where:
        U(w) = count(w) / total number of tokens
        Z = sum of U(w) ** power

    Args:
        counts (list[int] or torch.Tensor):
            Frequency of each vocabulary word.
        power (float): Exponent applied to unigram probabilities.
                       Defaults to 0.75.

    Returns:
        torch.Tensor: One-dimensional float32 probability tensor
                      whose entries sum to 1.

    Notes:
        - The default power of 0.75 follows the second Word2Vec paper.
        - The resulting distribution gives relatively more probability
          to rare words compared with the original unigram distribution.
        - The output is normalized to sum to 1.
    """

    # Convert word counts into a float32 tensor.
    counts_tensor = torch.as_tensor(counts, dtype=torch.float32)

    # Calculate the total number of word occurrences.
    total = counts_tensor.sum()

    # Ensure the input contains valid word frequencies.
    if counts_tensor.ndim != 1:
        raise ValueError("counts must be a one-dimensional sequence.")

    if total <= 0:
        raise ValueError("The total word count must be positive.")

    # Calculate the unigram probability distribution.
    unigram = counts_tensor / total

    # Raise unigram probabilities to the specified power.
    powered_probs = unigram.pow(power)

    # Normalize the probabilities so that they sum to 1.
    noise = powered_probs / powered_probs.sum()

    return noise


def draw_negatives(noise, n, k, generator):
    """
    Draw negative word IDs from the noise distribution.

    Negative samples are drawn independently with replacement.

    Args:
        noise (torch.Tensor):
            One-dimensional probability distribution over
            vocabulary word IDs.
        n (int): Number of training examples.
        k (int): Number of negative samples per training example.
        generator (torch.Generator):
            Random number generator controlling the sampling process.

    Returns:
        torch.Tensor: Long tensor of shape (n, k), containing
                      sampled negative word IDs.

    Notes:
        - Sampling is performed with replacement.
        - All n * k samples are drawn in a single torch.multinomial call.
        - Samples are reshaped into n rows, with k samples per row.
        - Each sampled value represents a vocabulary word ID.
    """

    # Draw all negative samples in one multinomial operation.
    negatives = torch.multinomial(
        noise,
        n * k,
        replacement=True,
        generator=generator
    )

    # Reshape the sampled word IDs into (n, k).
    negatives = negatives.reshape(n, k)

    return negatives

# Step 8 - neg_loss
def neg_loss(model, centers, contexts, negatives):
    """
    Calculate the Skip-gram negative sampling loss.

    The objective to maximize for each training pair is:

        log(sigmoid(v'_o . v_c))
        + sum(log(sigmoid(-v'_n . v_c)))

    The returned loss is the negative of this objective,
    averaged over the batch.

    Args:
        model (SkipGram): Skip-gram model containing input
                          and output embedding tables.
        centers (torch.Tensor): Long tensor of shape (B,)
                                containing center word IDs.
        contexts (torch.Tensor): Long tensor of shape (B,)
                                 containing positive context word IDs.
        negatives (torch.Tensor): Long tensor of shape (B, K)
                                  containing negative word IDs.

    Returns:
        torch.Tensor: Scalar tensor representing the mean
                      negative sampling loss over the batch.

    Notes:
        - Positive scores are calculated using model(centers, contexts).
        - Negative scores are calculated using model(centers, negatives).
        - F.logsigmoid() provides numerical stability.
        - Negative log-probabilities are summed over the K negative
          samples for each training pair.
        - The final loss is averaged over the batch.
    """

    # Calculate dot products between center words and positive contexts.
    # Shape: (B,)
    positive_scores = model(centers, contexts)

    # Calculate dot products between center words and negative samples.
    # Shape: (B, K)
    negative_scores = model(centers, negatives)

    # Calculate the log-sigmoid of positive scores.
    # Encourages the model to assign higher scores to real context words.
    # Shape: (B,)
    positive_loss = F.logsigmoid(positive_scores)

    # Calculate the log-sigmoid of the negated negative scores.
    # Encourages the model to assign lower scores to negative samples.
    # Shape: (B, K)
    negative_loss = F.logsigmoid(-negative_scores)

    # Sum the negative-sample contributions for each training pair.
    # Shape: (B,)
    negative_loss = negative_loss.sum(dim=1)

    # Combine positive and negative contributions.
    # Take the negative because we want to minimize the loss.
    # Average across the batch to obtain a scalar.
    loss = -(positive_loss + negative_loss).mean()

    return loss

# Step 9 - train_epoch
def train_epoch(model, pairs, noise, optimizer, k=5, batch_size=512, generator=None):
    """
    Train the Skip-gram model for one epoch using negative sampling.

    The training pairs are shuffled once, divided into mini-batches,
    and used to update the model through the Adagrad optimizer.

    Args:
        model (SkipGram): Skip-gram model to be trained.
        pairs (list[tuple[int, int]]): Training pairs containing
                                      (center_word_id, context_word_id).
        noise (torch.Tensor): Noise distribution used for negative
                              sampling, typically from noise_distribution().
        optimizer (torch.optim.Optimizer): Optimizer operating on
                                           the model parameters.
        k (int): Number of negative samples per positive pair.
                 Defaults to 5.
        batch_size (int): Number of positive pairs per mini-batch.
                          Defaults to 512.
        generator (torch.Generator or None): Random number generator
                                             used for shuffling and
                                             negative sampling.
                                             If None, a generator with
                                             seed 0 is created.

    Returns:
        list[float]: Loss values for each mini-batch during the epoch.

    Notes:
        - Training pairs are shuffled using one torch.randperm() call.
        - Negative samples are drawn independently for each batch.
        - The same generator is used for permutation and negative sampling.
        - The final mini-batch may contain fewer than batch_size pairs.
        - Gradients are cleared before every optimizer update.
        - Loss values are returned as Python floats.
    """

    # Create a reproducible random generator if none is provided.
    if generator is None:
        generator = torch.Generator().manual_seed(0)

    # Ensure the batch size is valid.
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    # Convert the training pairs into a long tensor.
    # Shape: (N, 2), where N is the number of training pairs.
    pair_tensor = torch.as_tensor(
        pairs,
        dtype=torch.long
    ).reshape(len(pairs), 2)

    # Get the total number of training pairs.
    N = pair_tensor.size(0)

    # Generate exactly one random permutation of the training pairs.
    # This is the first random operation using the generator.
    order = torch.randperm(
        N,
        generator=generator
    )

    # Store the loss of each mini-batch.
    batch_losses = []

    # Iterate through the shuffled pairs in consecutive batches.
    for start in range(0, N, batch_size):

        # Select indices for the current mini-batch.
        batch_indices = order[start:start + batch_size]

        # Retrieve the current batch.
        batch = pair_tensor[batch_indices]

        # Separate center and positive context word IDs.
        centers = batch[:, 0]
        contexts = batch[:, 1]

        # Draw k negative samples for every positive pair.
        # Shape: (current_batch_size, k).
        negatives = draw_negatives(
            noise,
            len(batch),
            k,
            generator
        )

        # Calculate the negative sampling loss.
        loss = neg_loss(
            model,
            centers,
            contexts,
            negatives
        )

        # Clear gradients from the previous mini-batch.
        optimizer.zero_grad()

        # Compute gradients through backpropagation.
        loss.backward()

        # Update model parameters using the optimizer.
        optimizer.step()

        # Record the detached loss as a Python float.
        batch_losses.append(loss.item())

    return batch_losses

# Step 10 - most_similar
def unit_vectors(model):
    """
    Extract and L2-normalize the input embedding vectors.

    Args:
        model (SkipGram): Trained Skip-gram model.

    Returns:
        torch.Tensor: Detached, normalized input embeddings
                      of shape (vocab_size, dim).
    """

    # Extract input embeddings and detach them from the graph.
    vectors = model.in_vectors.weight.detach()

    # Normalize every word vector to unit length.
    return F.normalize(vectors, p=2, dim=1)


def most_similar(model, words, query, n=5, exclude=()):
    """
    Find the n most similar words using cosine similarity.

    Args:
        model (SkipGram): Trained Skip-gram model.
        words (list[str]): Vocabulary list, where position is word ID.
        query (str or torch.Tensor): Query word or query vector.
        n (int): Number of nearest neighbours to return.
        exclude (iterable[str]): Words that must not be returned.

    Returns:
        list[str]: Words ranked by descending cosine similarity.

    Notes:
        - String queries use the corresponding input embedding.
        - Tensor queries are normalized before comparison.
        - The query word is excluded for string queries.
        - Explicitly excluded words are never returned.
        - Ties preserve the original vocabulary order.
    """

    # Handle requests for zero or fewer neighbours.
    if n <= 0:
        return []

    # Create a word-to-ID mapping.
    word_to_id = {
        word: idx for idx, word in enumerate(words)
    }

    # Retrieve normalized input embeddings.
    vectors = unit_vectors(model)

    # Validate vocabulary size.
    if len(words) != vectors.size(0):
        raise ValueError(
            "The vocabulary size must match the embedding table."
        )

    # Identify vocabulary indices to exclude.
    excluded_ids = {
        word_to_id[word]
        for word in exclude
        if word in word_to_id
    }

    # Handle a string query.
    if isinstance(query, str):

        if query not in word_to_id:
            raise ValueError(
                f"Query word '{query}' is not present in the vocabulary."
            )

        query_id = word_to_id[query]

        # Retrieve the corresponding normalized word vector.
        query_vector = vectors[query_id]

        # Never return the query word itself.
        excluded_ids.add(query_id)

    else:

        # Convert the query into the same dtype and device as embeddings.
        query_vector = torch.as_tensor(
            query,
            dtype=vectors.dtype,
            device=vectors.device
        )

        # Validate query dimensions.
        if (
            query_vector.ndim != 1
            or query_vector.numel() != vectors.size(1)
        ):
            raise ValueError(
                "A tensor query must be one-dimensional "
                "and match the embedding dimension."
            )

        # Normalize the query vector.
        query_vector = F.normalize(
            query_vector.detach(),
            p=2,
            dim=0
        )

    # Calculate cosine similarities against all vocabulary words.
    similarities = torch.matmul(vectors, query_vector)

    # Exclude specified vocabulary words.
    if excluded_ids:
        similarities = similarities.clone()
        similarities[list(excluded_ids)] = float("-inf")

    # Calculate the number of valid candidates.
    available = len(words) - len(excluded_ids)
    top_n = min(n, available)

    if top_n <= 0:
        return []

    # Sort by descending similarity.
    # Stable sorting preserves vocabulary order when scores are tied.
    sorted_indices = torch.argsort(
        similarities,
        descending=True,
        stable=True
    )

    # Select the top n vocabulary indices.
    top_indices = sorted_indices[:top_n]

    # Convert vocabulary indices back into words.
    return [
        words[idx]
        for idx in top_indices.tolist()
    ]

# Step 11 - analogy
def analogy(model, words, a, b, c):
    """
    Solve a word analogy using vector arithmetic.

    For the analogy:
        a is to b as c is to ?

    Calculate the target vector:

        x = E[b] - E[a] + E[c]

    where E contains the normalized input word vectors.

    Return the word whose normalized vector has the highest
    cosine similarity with the target vector, excluding a, b,
    and c from the candidates.

    Args:
        model (SkipGram): Trained Skip-gram model.
        words (list[str]): Vocabulary list, where each position
                           represents a word ID.
        a (str): First word in the analogy.
        b (str): Word related to a.
        c (str): Third word in the analogy.

    Returns:
        str or None: Predicted analogy word, or None if the
                     input words are missing or no candidate
                     vocabulary words remain.
    """

    # Create a mapping from words to their vocabulary IDs.
    word_to_id = {
        word: idx
        for idx, word in enumerate(words)
    }

    # Ensure all three input words exist in the vocabulary.
    if any(word not in word_to_id for word in (a, b, c)):
        return None

    # Retrieve the normalized input word vectors.
    # Shape: (vocab_size, dim)
    E = unit_vectors(model)

    # Calculate the target analogy vector:
    # b - a + c
    x = (
        E[word_to_id[b]]
        - E[word_to_id[a]]
        + E[word_to_id[c]]
    )

    # Normalize the target vector to unit length.
    x = F.normalize(x, p=2, dim=0)

    # Calculate cosine similarity between the target vector
    # and every word vector in the vocabulary.
    similarities = torch.matmul(E, x)

    # Identify the vocabulary IDs of a, b, and c.
    excluded_ids = {
        word_to_id[a],
        word_to_id[b],
        word_to_id[c]
    }

    # Exclude the three input words from the candidates.
    similarities = similarities.clone()
    similarities[list(excluded_ids)] = float("-inf")

    # Sort by descending cosine similarity.
    # Stable sorting preserves vocabulary order when scores tie.
    sorted_indices = torch.argsort(
        similarities,
        descending=True,
        stable=True
    )

    # Return the highest-scoring remaining candidate.
    for idx in sorted_indices.tolist():
        if similarities[idx].item() != float("-inf"):
            return words[idx]

    return None


def analogy_questions(world):
    """
    Generate word analogy questions from the country dataset.

    For every ordered pair of different rows (r1, r2), generate
    three types of analogies:

        1. Country -> Capital
        2. Country -> Adjective
        3. Capital -> Adjective

    Each question is represented as (a, b, c, d), meaning:

        a is to b as c is to d.

    Spaces in multi-word names are replaced with underscores.

    Args:
        world (list[tuple]): Country data containing rows of
                             (country, capital, adjective, river).

    Returns:
        list[tuple[str, str, str, str]]:
            All generated analogy questions in the specified order.

    Notes:
        - The outer loop iterates over r1.
        - The inner loop iterates over r2.
        - Rows cannot be paired with themselves.
        - The relation order is country-capital,
          country-adjective, and capital-adjective.
        - Rivers are not used.
    """

    # Store all generated analogy questions.
    questions = []

    # Define the three relationships using column indices.
    # Each tuple represents (a_column, b_column).
    relations = [
        (0, 1),  # Country -> Capital
        (0, 2),  # Country -> Adjective
        (1, 2)   # Capital -> Adjective
    ]

    # Iterate through every possible first row.
    for i, r1 in enumerate(world):

        # Iterate through every possible second row.
        for j, r2 in enumerate(world):

            # Skip pairs referring to the same row.
            if i == j:
                continue

            # Generate analogy questions for all three relations.
            for a_idx, b_idx in relations:

                # Extract the first relationship from r1.
                a = r1[a_idx].replace(" ", "_")
                b = r1[b_idx].replace(" ", "_")

                # Extract the corresponding relationship from r2.
                c = r2[a_idx].replace(" ", "_")
                d = r2[b_idx].replace(" ", "_")

                # Append the analogy question.
                questions.append((a, b, c, d))

    return questions


def analogy_accuracy(model, words, questions):
    """
    Evaluate the Skip-gram model on a collection of analogy questions.

    A question is correct when:

        analogy(model, words, a, b, c) == d

    Questions containing any word absent from the vocabulary
    are counted as incorrect.

    Args:
        model (SkipGram): Trained Skip-gram model.
        words (list[str]): Vocabulary list.
        questions (list[tuple]): Analogy questions represented
                                 as (a, b, c, d).

    Returns:
        float: Fraction of correctly answered questions.

    Notes:
        - All four words must exist in the vocabulary.
        - Missing vocabulary words count as incorrect answers.
        - The denominator includes every supplied question.
        - Returns 0.0 when the question list is empty.
    """

    # Create a set for efficient vocabulary membership checks.
    vocabulary = set(words)

    # Count correctly answered analogy questions.
    correct = 0

    # Evaluate every analogy question.
    for a, b, c, d in questions:

        # A question with any missing word is automatically incorrect.
        if not all(
            word in vocabulary
            for word in (a, b, c, d)
        ):
            continue

        # Predict the answer using vector arithmetic.
        prediction = analogy(
            model,
            words,
            a,
            b,
            c
        )

        # Count the question as correct if the prediction matches d.
        if prediction == d:
            correct += 1

    # Calculate the fraction of correctly answered questions.
    if len(questions) == 0:
        return 0.0

    return correct / len(questions)

# Step 12 - word2vec
import time


def word2vec(
    sentences,
    dim=32,
    window=5,
    k=5,
    t=None,
    phrase_threshold=None,
    delta=5,
    epochs=4,
    lr=0.2,
    batch_size=512,
    seed=0,
    questions=None
):
    """
    Train a Skip-gram Word2Vec model using negative sampling.

    The complete pipeline includes:
        1. Optional phrase detection and merging.
        2. Vocabulary construction and sentence encoding.
        3. Negative-sampling noise distribution construction.
        4. Optional frequent-word subsampling.
        5. Random-window Skip-gram pair generation.
        6. Mini-batch negative-sampling training.
        7. Optional analogy evaluation after every epoch.

    Args:
        sentences (list[list[str]]):
            Input corpus containing tokenized sentences.

        dim (int):
            Dimensionality of the word embeddings. Defaults to 32.

        window (int):
            Maximum context window size. Defaults to 5.

        k (int):
            Number of negative samples per positive training pair.
            Defaults to 5.

        t (float or None):
            Subsampling threshold for frequent words.
            If None, subsampling is disabled.

        phrase_threshold (float or None):
            Minimum bigram score required for phrase merging.
            If None, phrase detection is disabled.

        delta (float):
            Discounting parameter used in phrase scoring.
            Defaults to 5.

        epochs (int):
            Number of complete training passes. Defaults to 4.

        lr (float):
            Learning rate for the Adagrad optimizer.
            Defaults to 0.2.

        batch_size (int):
            Number of positive training pairs per mini-batch.
            Defaults to 512.

        seed (int):
            Random seed used for reproducible initialization
            and random sampling. Defaults to 0.

        questions (list[tuple] or None):
            Optional analogy questions represented as
            (a, b, c, d). If provided, analogy accuracy is
            evaluated after every training epoch.

    Returns:
        tuple:
            model (SkipGram):
                The trained Skip-gram model.

            words (list[str]):
                Vocabulary words, where each position
                corresponds to a word ID.

            history (list[dict]):
                Training statistics for every epoch, containing:
                    - epoch: Epoch number (starting from 1).
                    - pairs: Number of Skip-gram pairs generated.
                    - loss: Mean of the mini-batch losses.
                    - seconds: Cumulative training time in seconds,
                               excluding analogy evaluation.
                    - accuracy: Analogy accuracy, or None if
                                questions were not provided.

    Notes:
        - All epochs share the same optimizer and random generators.
        - Phrase detection and subsampling are optional.
        - The random generators are initialized only once.
        - Training time is cumulative across epochs.
        - Empty batches are handled without division by zero.
    """

    # ---------------------------------------------------------
    # 1. Optional phrase detection and merging
    # ---------------------------------------------------------

    if phrase_threshold is not None:
        sentences = merge_phrases(
            sentences,
            delta,
            phrase_threshold
        )

    # ---------------------------------------------------------
    # 2. Build vocabulary and encode sentences
    # ---------------------------------------------------------

    # Construct the vocabulary and calculate word frequencies.
    words, counts = build_vocab(sentences)

    # Convert sentences into vocabulary word IDs.
    ids = encode(sentences, words)

    # ---------------------------------------------------------
    # 3. Construct the negative-sampling noise distribution
    # ---------------------------------------------------------

    # Calculate the unigram distribution raised to the 3/4 power.
    noise = noise_distribution(counts)

    # Calculate keep probabilities only when subsampling is enabled.
    if t is not None:
        keep = keep_probs(counts, t)

    # ---------------------------------------------------------
    # 4. Initialize the model, optimizer and random generators
    # ---------------------------------------------------------

    # Set the PyTorch random seed for reproducibility.
    torch.manual_seed(seed)

    # Initialize the Skip-gram model.
    model = SkipGram(
        len(words),
        dim
    )

    # Initialize the Adagrad optimizer.
    optimizer = torch.optim.Adagrad(
        model.parameters(),
        lr=lr
    )

    # Create a Python random generator for subsampling
    # and random context-window selection.
    rng = random.Random(seed)

    # Create a PyTorch random generator for shuffling
    # training pairs and drawing negative samples.
    generator = torch.Generator().manual_seed(seed)

    # Store training statistics for every epoch.
    history = []

    # Start measuring cumulative training time.
    # Analogy evaluation time is excluded from the recorded times.
    start_time = time.time()

    # ---------------------------------------------------------
    # 5. Train the model for the specified number of epochs
    # ---------------------------------------------------------

    for epoch in range(1, epochs + 1):

        # Apply frequent-word subsampling when enabled.
        if t is not None:
            current = subsample(
                ids,
                keep,
                rng
            )
        else:
            current = ids

        # Generate Skip-gram center-context training pairs
        # using randomly sized context windows.
        pairs = skipgram_pairs(
            current,
            window,
            rng
        )

        # Train the model using mini-batch negative sampling.
        losses = train_epoch(
            model,
            pairs,
            noise,
            optimizer,
            k,
            batch_size,
            generator
        )

        # Calculate the mean mini-batch loss.
        # Handle cases where no training pairs were generated.
        mean_loss = (
            sum(losses) / len(losses)
            if losses
            else 0.0
        )

        # Measure cumulative training time before analogy evaluation.
        elapsed = time.time() - start_time

        # -----------------------------------------------------
        # 6. Evaluate analogy accuracy when questions are provided
        # -----------------------------------------------------

        if questions is not None:
            accuracy = analogy_accuracy(
                model,
                words,
                questions
            )
        else:
            accuracy = None

        # Record the statistics for the current epoch.
        history.append({
            "epoch": epoch,
            "pairs": len(pairs),
            "loss": mean_loss,
            "seconds": elapsed,
            "accuracy": accuracy
        })

    # ---------------------------------------------------------
    # 7. Return the trained model, vocabulary and training history
    # ---------------------------------------------------------

    return model, words, history

