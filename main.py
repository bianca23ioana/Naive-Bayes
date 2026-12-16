from evaluation import run_experiment
from naive_bayes import BernoulliNaiveBayes, MultinomialNaiveBayes

# (name, training file, testing file)
EXPERIMENTS = [
    ("100 attributes",  "data/MultiClass_IG_Training_Chose_100.0.arff",  "data/MultiClass_IG_Testing_Chose_100.0.arff"),
    ("1309 attributes", "data/MultiClass_IG_Training_Chose_1309.0.arff", "data/MultiClass_IG_Testing_Chose_1309.0.arff"),
]

MODELS = {
    "1": ("Bernoulli",   [BernoulliNaiveBayes]),
    "2": ("Multinomial", [MultinomialNaiveBayes]),
    "3": ("Both",        [BernoulliNaiveBayes, MultinomialNaiveBayes]),
}

def choose_models():
    print("Choose the Naive Bayes model:")
    for key, (name, _) in MODELS.items():
        print(f"  {key}. {name}")

    while True:
        choice = input("Your choice: ").strip()
        if choice in MODELS:
            return MODELS[choice][1]
        print(f"Invalid option. Please enter one of: {', '.join(MODELS)}")

def main():
    model_classes = choose_models()
    print()

    for name, train_path, test_path in EXPERIMENTS:
        for model_class in model_classes:
            model_name = model_class.__name__.replace("NaiveBayes", "")

            print(f"=== {name} | {model_name} ===")
            results = run_experiment(train_path, test_path, model_class)

            print(f"Attributes:         {results['num_attributes']}")
            print(f"Training documents: {results['train_docs']}")
            print(f"Testing documents:  {results['test_docs']}")
            print(f"Classes (train):    {results['classes']}")
            print(f"Accuracy:           {results['accuracy']:.2%}")
            print()


if __name__ == "__main__":
    main()