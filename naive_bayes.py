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


class MultinomialNaiveBayes:

    def __init__(self):
        self.num_attributes = 0
        self.classes = []
        self.log_prior = {}   # class -> log P(c)
        self.log_theta = {}   # class -> list of log θ(w|c), one per word

    def fit(self, documents, labels, num_attributes):
        self.num_attributes = num_attributes
        total_docs = len(documents)
        class_counts = Counter(labels)
        self.classes = list(class_counts)

        # word_counts[c][i] = number of documents of class c that contain word i
        # total_words[c]    = total number of (present) words in all documents of class c
        word_counts = {c: [0] * num_attributes for c in self.classes}
        total_words = {c: 0 for c in self.classes}
        for words, label in zip(documents, labels):
            for i in words:
                word_counts[label][i] += 1
            total_words[label] += len(words)

        for c in self.classes:
            # Prior: how frequent the class is
            self.log_prior[c] = math.log(class_counts[c] / total_docs)

            # Word probabilities with Laplace smoothing: (count + 1) / (total_words_c + V)
            denominator = total_words[c] + num_attributes
            self.log_theta[c] = [
                math.log((word_counts[c][i] + 1) / denominator)
                for i in range(num_attributes)
            ]

    def predict_one(self, words):
        best_class = None
        best_score = -math.inf

        for c in self.classes:
            log_theta = self.log_theta[c]

            # Only the words present in the document contribute
            score = self.log_prior[c]
            for i in words:
                score += log_theta[i]

            if score > best_score:
                best_score = score
                best_class = c

        return best_class

    def predict(self, documents):
        return [self.predict_one(words) for words in documents]