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
├── naive_bayes.py     # the model (training + classification)   [TODO]
├── evaluation.py      # accuracy + train/test experiment         [TODO]
└── main.py            # runs the experiments for 100 and 1309    [TODO]
```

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