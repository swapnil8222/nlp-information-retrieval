# Add your import statements here
import ast
from nltk.corpus import stopwords

def findDocumentFreq(documents):

    df = {}

    for doc in documents:

        unique_terms = set()

        for sentence in doc:
            for token in sentence:
                unique_terms.add(token.lower())

        for term in unique_terms:
            df[term] = df.get(term, 0) + 1

    return df

def findStopwords(documents, threshold_ratio=0.8):

    df = findDocumentFreq(documents)

    N = len(documents)
    threshold = threshold_ratio * N

    corpus_stopwords = set()

    for word, freq in df.items():
        if freq >= threshold:
            corpus_stopwords.add(word)

    return corpus_stopwords


def compareStopwordRemoval():

    with open("output/tokenized_docs.txt", "r", encoding="utf-8") as f:
        documents = ast.literal_eval(f.read())

    stop_words = set(stopwords.words("english"))

    corpus_swords = findStopwords(documents,0.6)
    with open("corpus_stopwords.txt", "w") as f:
        for word in sorted(corpus_swords):
            f.write(word + "\n")

    with open("stopword_counts.txt", "w") as f:
        f.write(f"NLTK Stopwords Count: {len(stop_words)}\n")
        f.write(f"Corpus Stopwords Count: {len(corpus_swords)}\n")

    overlap = stop_words.intersection(corpus_swords)
    with open("stopword_overlap.txt", "w") as f:
        f.write(f"Overlap Count: {len(overlap)}\n\n")
        for word in sorted(overlap):
            f.write(word + "\n")

    only_nltk = stop_words - corpus_swords
    with open("only_nltk_stopwords.txt", "w") as f:
        for word in sorted(only_nltk):
            f.write(word + "\n")

    only_corpus = corpus_swords - stop_words
    with open("only_corpus_stopwords.txt", "w") as f:
        for word in sorted(only_corpus):
            f.write(word + "\n")

def get_vocabulary(docs):

    vocab = set()

    for doc in docs:
        for sentence in doc:
            for token in sentence:
                vocab.add(token.lower())
    with open("reduced_vocab.txt","w") as f:
        for word in sorted(vocab):
            f.write(word + "\n")
    return vocab            