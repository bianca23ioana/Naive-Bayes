# Text Document Classification using Naive Bayes

Classification of Reuters news articles using a **Bernoulli Naive Bayes** classifier,
implemented from scratch in Python (no ML libraries).

## Task

- Train the classifier on the training file and evaluate it on the testing file.
- Measure performance using **accuracy**.
- Run on both datasets: **100 attributes** and **1309 attributes**.

Simplifications required by the assignment:
- **Binary representation**: any word frequency >= 1 is treated as 1 (present / absent).
- **Single label**: only the first topic after `#` is used as the document's class.

## Data format

The files follow the ARFF structure, except the `@data` section, which stores sparse vectors:

```
0:1,1:1,2:2,3:1,6:1 # c51, c525
```

- before `#`: `word_index:frequency` pairs (word indices start at 0)
- after `#`: the Reuters topics of the document

## Project structure

```
naive_bayes_reuters/
├── data/              # dataset files (not committed)
├── data_loader.py     # reads the files and applies the simplifications
├── naive_bayes.py     # the models: Bernoulli and Multinomial Naive Bayes
├── evaluation.py      # accuracy + train/test experiment         
└── main.py            # model selection menu + runs the experiments for 100 and 1309
```

## Results - Bernoulli

| Dataset         | Training docs | Testing docs | Classes | Accuracy   |
|-----------------|---------------|--------------|---------|------------|
| 100 attributes  | 4702          | 2351         | 16      | **64.06%** |
| 1309 attributes | 4702          | 2351         | 16      | **66.65%** |

Using the larger vocabulary improves the accuracy by about 2.6 percentage points.
More words give the model more specific evidence for each class, but the gain is
limited: in the Bernoulli model every absent word also contributes to the score,
and with 1309 attributes most of them are rare words that add noise. The naive
independence assumption is also violated more often with a larger vocabulary.


## Results - Multinomial

| Dataset         | Training docs | Testing docs | Classes | Accuracy   | vs Bernoulli |
|-----------------|---------------|--------------|---------|------------|--------------|
| 100 attributes  | 4702          | 2351         | 16      | **69.50%** | +5.44        |
| 1309 attributes | 4702          | 2351         | 16      | **74.73%** | +8.08        |

The multinomial model outperforms the Bernoulli model on both datasets, using the
same binary data. Using the larger vocabulary improves its accuracy by about 5.2
percentage points, roughly twice the gain of the Bernoulli model (2.6 points).
The difference comes from how absent words are treated: the Bernoulli model adds
a `log (1 - p)` term for every absent word, while the multinomial model ignores
them and decides only on the words actually present in the document. With 1309
attributes, most words in the vocabulary are absent from any given document, so
the noise they introduce in the Bernoulli model grows, while the multinomial
model is not affected by it.

## Progress log

### 1. Data loader
**What:** `data_loader.py` reads a dataset file and returns the number of attributes,
the documents and their labels.

**How:**
- Counts the `@attribute` lines to get the vocabulary size.
- After `@data`, parses each line:
  - accepts both commas and spaces as separators between `index:frequency` pairs;
  - keeps only the word indices in a `set` → binary representation;
  - keeps only the first topic after `#`.
- Documents without a topic are skipped.
- A standard ARFF library cannot be used because the `@data` section is non-standard.


### 2. Naive Bayes model
**What:** `naive_bayes.py` implements a Bernoulli Naive Bayes classifier
(`fit`, `predict_one`, `predict`).

**How:**
- Training is done by counting, in a single pass over the data:
  - prior `P(c)` = documents in class c / total documents;
  - for each class and word, the number of documents of the class that contain the word.
- Laplace smoothing: `p(w|c) = (count + 1) / (docs_in_class + 2)`, so no probability is 0 or 1.
- `log p` and `log (1 - p)` are precomputed in `fit` to avoid underflow and repeated work.
- Classification: `score(c) = log P(c) + Σ (log p if the word is present, else log (1 - p))`;
  the class with the highest score is returned.


### 3. Evaluation
**What:** `evaluation.py` computes the accuracy and runs a complete experiment.

**How:**
- `accuracy(predicted, actual)` = correctly classified documents / total documents.
- `run_experiment(train_path, test_path)`: loads both files, checks they use the same
  number of attributes, trains the model, classifies the test documents and returns
  a summary (attributes, number of documents, number of classes, accuracy).

### 4. Main
**What:** `main.py` runs the experiments on both datasets and prints the results.

**How:**
- The file paths are listed in `EXPERIMENTS` as (name, train file, test file).
- For each experiment it calls `run_experiment` and prints the summary.


### 5. Multinomial Naive Bayes and model selection
**What:** a second model, `MultinomialNaiveBayes`, in `naive_bayes.py`, and a menu in
`main.py` to choose which model to run.

**How:**
- Uses the same binary data and the same data loader as the Bernoulli model.
- Training is done by counting, in a single pass over the data:
  - prior `P(c)` = documents in class c / total documents;
  - for each class and word, the number of documents of the class that contain the word;
  - for each class, the total number of present words in all its documents.
- Laplace smoothing: `θ(w|c) = (count + 1) / (total_words_in_class + V)`, where V is the
  vocabulary size, so no probability is 0.
- `log θ` is precomputed in `fit`.
- Classification: `score(c) = log P(c) + Σ log θ(w|c)`, summed only over the words present
  in the document (absent words are ignored); the class with the highest score is returned.
- `run_experiment` in `evaluation.py` now takes the model class as a parameter
  (default: Bernoulli).
- `main.py` asks the user to choose the model: 1 = Bernoulli, 2 = Multinomial, 3 = Both.