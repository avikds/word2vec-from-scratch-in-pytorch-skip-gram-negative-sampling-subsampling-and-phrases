# Word2Vec from Scratch in PyTorch: Skip-gram, Negative Sampling, Subsampling and Phrases

Mikolov et al.'s two word2vec papers from 2013, "Efficient Estimation of Word Representations in Vector Space" and "Distributed Representations of Words and Phrases and their Compositionality", rebuilt in PyTorch. You train word vectors on a synthetic corpus about 14 countries, their capitals, languages and rivers, small enough to train on a CPU in seconds. First you turn text into training data: a vocabulary, phrases found with the papers' bigram score (so "new delhi" becomes one token), subsampling of frequent words, and skip-gram (center, context) pairs from a window of random size. Then you build the skip-gram model with its two tables of vectors, write the full softmax objective and see why it is too costly, and replace it with negative sampling and noise drawn from the unigram distribution raised to the 3/4 power. Last, you read the vectors the way the papers do: cosine nearest neighbours, analogies such as paris - france + italy = rome, and vector addition, and you rerun the papers' experiment: with and without subsampling, and with and without phrases, measured by analogy accuracy.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** build_vocab
- [x] **2.** merge_phrases
- [x] **3.** subsample
- [x] **4.** skipgram_pairs
- [x] **5.** SkipGram
- [x] **6.** softmax_loss
- [x] **7.** noise_distribution
- [x] **8.** neg_loss
- [x] **9.** train_epoch
- [x] **10.** most_similar
- [x] **11.** analogy
- [x] **12.** word2vec

---

Built on Deep-ML.
