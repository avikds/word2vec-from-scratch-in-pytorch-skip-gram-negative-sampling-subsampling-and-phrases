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

## Results

```
20000 sentences, 126002 tokens
highest bigram scores: 'buenos aires' 7.3e-03, 'new delhi' 6.1e-03, 'nation with' 1.8e-03, 'boats sail' 1.8e-03, 'sail on' 1.8e-03
   'in the' 1.7e-05: frequent, but so are both of its words
phrases above 0.003: ['buenos_aires', 'new_delhi']; vocabulary of 137 words
keep probability with t = 3e-3: the 0.15, in 0.21, france 0.43, paris 0.43, argentina 1.00
cost per training pair: the full softmax touches all 137 output vectors, negative sampling with k = 5 touches 6

[1] 546 analogy questions; accuracy after each pass, pairs and training seconds so far
    no subsampling  pass 1: accuracy 0.625     474,364 pairs     1.6 s   loss 2.067
    no subsampling  pass 2: accuracy 0.738     949,195 pairs     3.5 s   loss 2.008
    no subsampling  pass 3: accuracy 0.799   1,424,210 pairs     5.2 s   loss 1.998
    no subsampling  pass 4: accuracy 0.833   1,898,761 pairs     6.9 s   loss 1.994
    no subsampling  accuracy on the 4 rarest countries: 0.763
    subsampling     pass 1: accuracy 0.817     156,015 pairs     0.6 s   loss 1.998
    subsampling     pass 2: accuracy 0.908     310,660 pairs     1.5 s   loss 1.864
    subsampling     pass 3: accuracy 0.940     465,512 pairs     2.1 s   loss 1.842
    subsampling     pass 4: accuracy 0.951     619,589 pairs     2.8 s   loss 1.834
    subsampling     accuracy on the 4 rarest countries: 0.872

[2] no phrases: accuracy 0.766 (with phrases, above: the subsampling run)
    'new_delhi' in the vocabulary: False; the questions about India and Argentina cannot be answered

[3] nearest neighbours by cosine
    paris     ['budapest', 'london', 'berlin', 'madrid']
    french    ['hungarian', 'russian', 'spanish', 'argentine']
    seine     ['rhine', 'ganges', 'thames', 'parana']
    doctor    ['woman', 'farmer', 'teacher', 'man']
    morning   ['week', 'evening', 'weekend', 'summer']
    analogies, b - a + c:
    paris - france + italy = rome
    german - germany + egypt = egyptian
    madrid - spain + india = new_delhi
    russian - russia + argentina = argentine
    vector addition, country + river:
    russia + river -> ['volga', 'argentina', 'france']
    egypt + river -> ['nile', 'tiber', 'italy']
    france + river -> ['seine', 'long', 'argentina']
    germany + river -> ['rhine', 'iraq', 'france']
    china + river -> ['britain', 'thames', 'long']
```
