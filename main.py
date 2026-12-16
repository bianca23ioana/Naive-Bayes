from evaluation import run_experiment

# (name, training file, testing file)
EXPERIMENTS = [
    ("100 attributes",  "data/MultiClass_IG_Training_Chose_100.0.arff",  "data/MultiClass_IG_Testing_Chose_100.0.arff"),
    ("1309 attributes", "data/MultiClass_IG_Training_Chose_1309.0.arff", "data/MultiClass_IG_Testing_Chose_1309.0.arff"),
]


def main():
    for name, train_path, test_path in EXPERIMENTS:
        print(f"=== {name} ===")
        results = run_experiment(train_path, test_path)

        print(f"Attributes:         {results['num_attributes']}")
        print(f"Training documents: {results['train_docs']}")
        print(f"Testing documents:  {results['test_docs']}")
        print(f"Classes (train):    {results['classes']}")
        print(f"Accuracy:           {results['accuracy']:.2%}")
        print()


if __name__ == "__main__":
    main()