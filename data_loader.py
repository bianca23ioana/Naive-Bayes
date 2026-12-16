#Loading of the Reuters files (modified ARFF format with sparse vectors).
# 1. binary representation (any frequency >= 1 becomes 1)
# 2. only the first topic of each document is kept



def parse_data_line(line):
    # "0:1,1:1,2:2,3:1,6:1 # c51, c525"  ->  ({0, 1, 2, 3, 6}, "c51")

    if "#" not in line:
        raise ValueError(f"Line without '#': {line!r}")

    vector_part, topics_part = line.split("#", 1)

    # WORDS
    words = set()
    for pair in vector_part.replace(",", " ").split():
        index, frequency = pair.split(":")
        if int(frequency) > 0:
            words.add(int(index))

    # TOPICS
    topics = topics_part.replace(",", " ").split()
    first_topic = topics[0] if topics else None

    return words, first_topic


def load_dataset(path):

    num_attributes = 0
    documents = []
    labels = []
    in_data_section = False

    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if in_data_section:
                words, topic = parse_data_line(line)
                if topic is None:
                    continue  # document without a topic: cannot be used
                documents.append(words)
                labels.append(topic)
                continue

            lower = line.lower()
            if lower.startswith("@attribute"):
                num_attributes += 1
            elif lower.startswith("@data"):
                in_data_section = True
            # header lines starting with "#" and "@topics" lines are not needed here

    return num_attributes, documents, labels


if __name__ == "__main__":
    n_attr, docs, labs = load_dataset("data/MultiClass_IG_Training_Chose_100.0.arff")
    print("Attributes:", n_attr)
    print("Documents:", len(docs))
    print("First document:", sorted(docs[0]), "->", labs[0])