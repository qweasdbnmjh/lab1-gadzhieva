import json
import math
import urllib.request
from collections import Counter, defaultdict

import numpy as np

from run import (
    ARTIFACTS,
    HERE,
    WORD_RE,
    BPETokenizer,
    BigramLanguageModel,
    load_words,
)

SECOND_CORPUS = HERE / "corpus_dostoevsky.txt"
SECOND_CORPUS_URL = (
    "https://raw.githubusercontent.com/"
    "nevmenandr/word2vec-russian-novels/master/books_before/CrimeAndPunishment.txt"
)


def load_second_corpus() -> list[str]:
    if not SECOND_CORPUS.exists():
        print(f"Скачиваю второй корпус из {SECOND_CORPUS_URL}...")
        urllib.request.urlretrieve(SECOND_CORPUS_URL, SECOND_CORPUS)
    text = SECOND_CORPUS.read_text(encoding="utf-8").lower().replace("ё", "е")
    return WORD_RE.findall(text)


class TrigramBackoffLanguageModel:
    def __init__(self, bigram_lm: BigramLanguageModel, alpha: float = 0.01) -> None:
        self.bigram_lm = bigram_lm
        self.alpha = alpha
        self.trigram_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.bigram_context_counts: Counter[tuple[str, str]] = Counter()

    def fit(self, words: list[str]) -> "TrigramBackoffLanguageModel":
        for w1, w2, w3 in zip(words, words[1:], words[2:]):
            self.trigram_counts[(w1, w2)][w3] += 1
            self.bigram_context_counts[(w1, w2)] += 1
        return self

    def prob(self, w1: str, w2: str, w3: str, alpha: float | None = None) -> float:
        a = self.alpha if alpha is None else alpha
        ctx = (w1, w2)
        c_ctx = self.bigram_context_counts.get(ctx, 0)
        if c_ctx > 0:
            c_tri = self.trigram_counts[ctx].get(w3, 0)
            return (c_tri + a) / (c_ctx + a * self.bigram_lm.vocab_size)
        return self.bigram_lm.prob(w2, w3, alpha=a)

    def perplexity(self, words: list[str], alpha: float | None = None) -> float:
        n = len(words) - 2
        a = self.alpha if alpha is None else alpha
        total = sum(
            math.log(self.prob(w1, w2, w3, alpha=a))
            for w1, w2, w3 in zip(words, words[1:], words[2:])
        )
        return math.exp(-total / n)

    def generate(self, start: str, length: int = 30, temperature: float = 1.0) -> str:
        rng = np.random.default_rng(42)
        vocab_arr = np.array(self.bigram_lm.vocab)
        v_len = self.bigram_lm.vocab_size
        a = self.alpha

        result = self.bigram_lm.generate(
            start=start, length=2, temperature=temperature, rng=rng
        ).split()

        for _ in range(length - 2):
            w1, w2 = result[-2], result[-1]
            ctx = (w1, w2)
            c_ctx = self.bigram_context_counts.get(ctx, 0)
            if c_ctx > 0:
                denom = c_ctx + a * v_len
                probs = np.full(v_len, a / denom, dtype=np.float64)
                row = self.trigram_counts[ctx]
                next_words = list(row.keys())
                indices = np.searchsorted(vocab_arr, next_words)
                counts = np.array([row[w] for w in next_words], dtype=np.float64)
                probs[indices] = (counts + a) / denom
            else:
                c_v = self.bigram_lm.unigram_counts.get(w2, 0)
                denom = c_v + a * v_len
                probs = np.full(v_len, a / denom, dtype=np.float64)
                if w2 in self.bigram_lm.bigram_counts:
                    row = self.bigram_lm.bigram_counts[w2]
                    next_words = list(row.keys())
                    indices = np.searchsorted(vocab_arr, next_words)
                    counts = np.array([row[w] for w in next_words], dtype=np.float64)
                    probs[indices] = (counts + a) / denom

            log_probs = np.log(probs) / temperature
            log_probs -= np.max(log_probs)
            scaled = np.exp(log_probs)
            scaled /= np.sum(scaled)
            result.append(str(vocab_arr[rng.choice(v_len, p=scaled)]))

        return " ".join(result)


class NaiveBayesAuthorClassifier:
    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.class_word_counts: dict[str, Counter[str]] = {}
        self.class_total_words: dict[str, int] = {}
        self.class_priors: dict[str, float] = {}
        self.vocab: set[str] = set()

    def fit(self, corpora: dict[str, list[str]]) -> "NaiveBayesAuthorClassifier":
        total_docs = sum(len(words) for words in corpora.values())
        for author, words in corpora.items():
            counts = Counter(words)
            self.class_word_counts[author] = counts
            self.class_total_words[author] = len(words)
            self.class_priors[author] = math.log(len(words) / total_docs)
            self.vocab.update(counts.keys())
        return self

    def predict(self, words: list[str]) -> str:
        v_size = len(self.vocab)
        best_author = ""
        best_score = -float("inf")
        for author, prior in self.class_priors.items():
            score = prior
            counts = self.class_word_counts[author]
            denom = self.class_total_words[author] + self.alpha * v_size
            for w in words:
                score += math.log((counts.get(w, 0) + self.alpha) / denom)
            if score > best_score:
                best_score = score
                best_author = author
        return best_author


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    words = load_words()
    total_words = len(words)
    val_size = int(round(total_words * 0.1))
    train_words = words[:-val_size]
    val_words = words[-val_size:]
    word_counts = Counter(words)
    total_chars = sum(len(w) * freq for w, freq in word_counts.items())

    # Бонус 1: Триграммы с откатом на биграммы
    bi_lm = BigramLanguageModel(alpha=0.01).fit(train_words)
    tri_lm = TrigramBackoffLanguageModel(bi_lm, alpha=0.01).fit(train_words)
    tri_ppl = {
        "1": round(tri_lm.perplexity(val_words, alpha=1.0), 1),
        "0.1": round(tri_lm.perplexity(val_words, alpha=0.1), 1),
        "0.01": round(tri_lm.perplexity(val_words, alpha=0.01), 1),
    }
    tri_gen = {
        "T=0.5_князь": tri_lm.generate("князь", length=30, temperature=0.5),
        "T=1.0_князь": tri_lm.generate("князь", length=30, temperature=1.0),
    }

    # Бонус 2: Сравнение BPE на 300 и 5000 слияниях
    bpe_sizes = {}
    rare_words = ["неудовольствие", "главнокомандующий", "штаб-ротмистр", "преосвященство"]
    for merges_cnt, min_f in ((300, 3), (5000, 5)):
        tok = BPETokenizer().fit(words, num_merges=merges_cnt, min_freq=min_f)
        cache = {w: tok.encode_word(w) for w in word_counts}
        t_bpe = sum(len(cache[w]) * freq for w, freq in word_counts.items())
        bpe_sizes[str(merges_cnt)] = {
            "vocab_size": tok.vocab_size,
            "tokens_per_word": round(t_bpe / total_words, 3),
            "compression_vs_chars": round(total_chars / t_bpe, 3),
            "rare_examples": {w: tok.encode_word(w) for w in rare_words},
        }

    # Бонус 3: Наивный Байес (Толстой против Достоевского)
    dost_words = load_second_corpus()
    dost_val_size = int(round(len(dost_words) * 0.1))
    dost_train = dost_words[:-dost_val_size]
    dost_val = dost_words[-dost_val_size:]

    nb = NaiveBayesAuthorClassifier(alpha=0.5).fit(
        {"Tolstoy": train_words, "Dostoevsky": dost_train}
    )

    chunk_size = 30
    correct = 0
    total_chunks = 0
    samples = []
    for author_label, val_seq in (("Tolstoy", val_words), ("Dostoevsky", dost_val)):
        for i in range(0, len(val_seq) - chunk_size, chunk_size):
            chunk = val_seq[i : i + chunk_size]
            pred = nb.predict(chunk)
            if pred == author_label:
                correct += 1
            total_chunks += 1
            if i == 0:
                samples.append(
                    {
                        "true_author": author_label,
                        "predicted": pred,
                        "fragment": " ".join(chunk[:12]) + "...",
                    }
                )

    bonus_data = {
        "bonus_1_trigrams": {"perplexity": tri_ppl, "generation": tri_gen},
        "bonus_2_bpe_sizes": bpe_sizes,
        "bonus_3_naive_bayes": {
            "second_corpus": SECOND_CORPUS_URL,
            "dostoevsky_words": len(dost_words),
            "chunk_size_words": chunk_size,
            "total_val_chunks": total_chunks,
            "accuracy": round(correct / total_chunks, 4),
            "examples": samples,
        },
    }
    (ARTIFACTS / "bonus.json").write_text(
        json.dumps(bonus_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Готово! Бонусы сохранены в pt01/artifacts/bonus.json")


if __name__ == "__main__":
    main()
