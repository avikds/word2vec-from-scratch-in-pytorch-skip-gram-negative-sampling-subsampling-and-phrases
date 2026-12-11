"""
Word2Vec from Scratch in PyTorch: Skip-gram, Negative Sampling, Subsampling and Phrases scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Word2vec from scratch: skip-gram with negative sampling, subsampling and phrases (Mikolov et al., 2013).

Story: build a corpus with planted structure (14 countries, their capitals, adjectives and rivers), find its
phrases with the bigram score, then train skip-gram with negative sampling twice, with and without subsampling of
frequent words, and once more without phrases. Every run is measured the way the papers measure word vectors: by
analogy accuracy, plus the training pairs and seconds it cost. Then read the vectors: nearest neighbours,
analogies and vector addition. Takes under a minute on a CPU.
"""
import torch

T = 3e-3                # subsampling threshold for this corpus (the paper uses about 1e-5 for a billion words)
PHRASE_THRESHOLD = 3e-3
EPOCHS = 4


def main():
    # ---- 0. The corpus and its phrases ----
    sentences = make_corpus(20000, seed=0)
    scores = phrase_scores(sentences, delta=5)
    top = sorted(scores.items(), key=lambda kv: -kv[1])[:5]
    print(f"{len(sentences)} sentences, {sum(map(len, sentences))} tokens")
    print("highest bigram scores: " + ", ".join(f"'{a} {b}' {s:.1e}" for (a, b), s in top))
    print(f"   'in the' {scores[('in', 'the')]:.1e}: frequent, but so are both of its words")
    merged = merge_phrases(sentences, 5, PHRASE_THRESHOLD)
    words, counts = build_vocab(merged)
    print(f"phrases above {PHRASE_THRESHOLD}: {sorted(w for w in words if '_' in w)}; vocabulary of {len(words)} words")
    keep = keep_probs(counts, T)
    print("keep probability with t = 3e-3: " + ", ".join(f"{w} {keep[words.index(w)]:.2f}" for w in ("the", "in", "france", "paris", "argentina")))
    print(f"cost per training pair: the full softmax touches all {len(words)} output vectors, negative sampling with k = 5 touches 6")

    # ---- 1. Subsampling of frequent words ----
    questions = analogy_questions(WORLD)
    rare = {r[0] for r in WORLD[-4:]} | {r[1].replace(" ", "_") for r in WORLD[-4:]} | {r[2] for r in WORLD[-4:]}
    rare_questions = [q for q in questions if q[3] in rare]
    print(f"\n[1] {len(questions)} analogy questions; accuracy after each pass, pairs and training seconds so far")
    runs = {}
    for name, t in (("no subsampling", None), ("subsampling", T)):
        model, words, history = word2vec(sentences, t=t, phrase_threshold=PHRASE_THRESHOLD, epochs=EPOCHS, questions=questions)
        runs[name] = (model, words)
        total = 0
        for h in history:
            total += h["pairs"]
            print(f"    {name:<15} pass {h['epoch']}: accuracy {h['accuracy']:.3f}   {total:>9,} pairs   {h['seconds']:5.1f} s   loss {h['loss']:.3f}")
        print(f"    {name:<15} accuracy on the 4 rarest countries: {analogy_accuracy(model, words, rare_questions):.3f}")

    # ---- 2. Phrases ----
    model, words, history = word2vec(sentences, t=T, phrase_threshold=None, epochs=EPOCHS, questions=questions)
    print(f"\n[2] no phrases: accuracy {history[-1]['accuracy']:.3f} (with phrases, above: the subsampling run)")
    print(f"    'new_delhi' in the vocabulary: {'new_delhi' in words}; the questions about India and Argentina cannot be answered")

    # ---- 3. What the vectors learned (the subsampled run with phrases) ----
    model, words = runs["subsampling"]
    print("\n[3] nearest neighbours by cosine")
    for w in ("paris", "french", "seine", "doctor", "morning"):
        print(f"    {w:<9} {most_similar(model, words, w, n=4)}")
    print("    analogies, b - a + c:")
    for a, b, c in (("france", "paris", "italy"), ("germany", "german", "egypt"), ("spain", "madrid", "india"), ("russia", "russian", "argentina")):
        print(f"    {b} - {a} + {c} = {analogy(model, words, a, b, c)}")
    print("    vector addition, country + river:")
    E = unit_vectors(model)
    for a, b in (("russia", "river"), ("egypt", "river"), ("france", "river"), ("germany", "river"), ("china", "river")):
        s = E[words.index(a)] + E[words.index(b)]
        print(f"    {a} + {b} -> {most_similar(model, words, s, n=3, exclude=[a, b])}")


if __name__ == "__main__":
    main()

