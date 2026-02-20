import nltk
from collections import defaultdict, Counter
from nltk.corpus import gutenberg
from nltk.tokenize import RegexpTokenizer

# Download dataset
nltk.download('gutenberg')

tokenizer = RegexpTokenizer(r'\w+')


class BayesianPredictiveTextModel:
    def __init__(self, alpha=0.5):
        self.alpha = alpha

        self.unigram = Counter()
        self.bigram = defaultdict(Counter)
        self.trigram = defaultdict(Counter)

        self.bigram_context = Counter()
        self.trigram_context = Counter()

        self.vocab = set()

    def preprocess(self, text):
        return tokenizer.tokenize(text.lower())

    def train(self, tokens):
        self.unigram.update(tokens)
        self.vocab = set(tokens)

        # Bigrams
        for i in range(len(tokens) - 1):
            ctx = (tokens[i],)
            self.bigram[ctx][tokens[i + 1]] += 1
            self.bigram_context[ctx] += 1

        # Trigrams
        for i in range(len(tokens) - 2):
            ctx = (tokens[i], tokens[i + 1])
            self.trigram[ctx][tokens[i + 2]] += 1
            self.trigram_context[ctx] += 1

    def _bayesian_probability(self, count, total):
        V = len(self.vocab)
        return (count + self.alpha) / (total + self.alpha * V)

    def predict_next_word(self, text, top_k=3):
        tokens = self.preprocess(text)

        # Trigram
        if len(tokens) >= 2:
            ctx = (tokens[-2], tokens[-1])
            if ctx in self.trigram:
                total = self.trigram_context[ctx]
                return self._rank(self.trigram[ctx], total, top_k)

        # Bigram
        if len(tokens) >= 1:
            ctx = (tokens[-1],)
            if ctx in self.bigram:
                total = self.bigram_context[ctx]
                return self._rank(self.bigram[ctx], total, top_k)

        # Unigram fallback
        total = sum(self.unigram.values())
        return self._rank(self.unigram, total, top_k)

    def _rank(self, counts, total, top_k):
        preds = []

        for word, c in counts.items():
            prob = self._bayesian_probability(c, total)
            preds.append((word, prob))

        preds.sort(key=lambda x: x[1], reverse=True)
        return preds[:top_k]


# 🔥 TRAIN MODEL ON STARTUP
print("Training model...")

corpus_text = gutenberg.raw("austen-emma.txt")

model = BayesianPredictiveTextModel(alpha=0.5)
tokens = model.preprocess(corpus_text)
model.train(tokens)

print("Model ready!")
