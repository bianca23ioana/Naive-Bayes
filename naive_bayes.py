#Bernoulli Naive Bayes classifier for binary (present / absent) word features.

import math
from collections import Counter

class BernoulliNaiveBayes:

    def __init__(self):
        self.num_attributes = 0
        self.classes = []
        self.log_prior = {}     # class -> log P(c)
        self.log_present = {}   # class -> list of log p(w|c), one per word
        self.log_absent = {}    # class -> list of log (1 - p(w|c)), one per word

    def fit(self, documents, labels, num_attributes):

        # Train the model by counting.
        # documents      : list of sets (indices of the words present in each document)
        # labels         : list of classes, one per document
        # num_attributes : vocabulary size

        self.num_attributes = num_attributes
        total_docs = len(documents)
        class_counts = Counter(labels)
        self.classes = list(class_counts)

        # word_counts[c][i] = number of documents of class c that contain word i
        word_counts = {c: [0] * num_attributes for c in self.classes}
        for words, label in zip(documents, labels):
            for i in words:
                word_counts[label][i] += 1

        for c in self.classes:
            docs_in_class = class_counts[c]

            # Prior: how frequent the class is
            self.log_prior[c] = math.log(docs_in_class / total_docs)

            # Word probabilities with Laplace smoothing: (count + 1) / (N_c + 2)
            present = []
            absent = []
            for i in range(num_attributes):
                p = (word_counts[c][i] + 1) / (docs_in_class + 2)
                present.append(math.log(p))
                absent.append(math.log(1 - p))

            self.log_present[c] = present
            self.log_absent[c] = absent

    def predict_one(self, words):
        # Return the class with the highest score for a single document.
        best_class = None
        best_score = -math.inf

        for c in self.classes:
            score = self.log_prior[c]
            present = self.log_present[c]
            absent = self.log_absent[c]

            # Every word contributes: log p if present, log (1 - p) if absent
            for i in range(self.num_attributes):
                if i in words:
                    score += present[i]
                else:
                    score += absent[i]

            if score > best_score:
                best_score = score
                best_class = c

        return best_class

    def predict(self, documents):
        # Return the predicted class for each document.
        return [self.predict_one(words) for words in documents]