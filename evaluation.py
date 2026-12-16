from data_loader import load_dataset
from naive_bayes import BernoulliNaiveBayes


def accuracy(predicted, actual):
    if len(predicted) != len(actual):
        raise ValueError("predicted and actual must have the same length")
    if not actual:
        return 0.0

    correct = sum(1 for p, a in zip(predicted, actual) if p == a)
    return correct / len(actual)


def run_experiment(train_path, test_path, model_class=BernoulliNaiveBayes):
    num_attributes, train_docs, train_labels = load_dataset(train_path)
    test_num_attributes, test_docs, test_labels = load_dataset(test_path)

    if num_attributes != test_num_attributes:
        raise ValueError(
            f"Train and test files have different vocabularies: "
            f"{num_attributes} vs {test_num_attributes} attributes"
        )

    model = model_class()
    model.fit(train_docs, train_labels, num_attributes)
    predictions = model.predict(test_docs)

    return {
        "num_attributes": num_attributes,
        "train_docs": len(train_docs),
        "test_docs": len(test_docs),
        "classes": len(model.classes),
        "accuracy": accuracy(predictions, test_labels),
    }