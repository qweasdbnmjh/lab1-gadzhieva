"""Работа 1 заочного отделения.

Запуск:
    python pt01/run.py          # полный прогон (1500 слияний BPE)
    python pt01/run.py --fast   # быстрый режим для CI (200 слияний BPE)

Артефакты bigram.json и bpe.json сохраняются в pt01/artifacts/.
"""
import argparse
import json
import math
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"
CORPUS_URL = (
    "https://raw.githubusercontent.com/"
    "nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
)

WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")


def load_words() -> list[str]:
    """Скачивает корпус при необходимости, нормализует текст и извлекает слова."""
    if not CORPUS.exists():
        print(f"Скачиваю корпус из {CORPUS_URL}...")
        urllib.request.urlretrieve(CORPUS_URL, CORPUS)

    text = CORPUS.read_text(encoding="utf-8")
    text = text.lower().replace("ё", "е")
    return WORD_RE.findall(text)


class BigramLanguageModel:
    """Биграммная языковая модель со сглаживанием Лапласа."""

    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha
        self.unigram_counts: Counter[str] = Counter()
        self.bigram_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocab: list[str] = []
        self.vocab_size: int = 0

    def fit(self, words: list[str]) -> "BigramLanguageModel":
        """Подсчитывает униграммы и биграммы на обучающей выборке."""
        self.unigram_counts = Counter(words)
        self.bigram_counts = defaultdict(Counter)
        for prev_w, next_w in zip(words, words[1:]):
            self.bigram_counts[prev_w][next_w] += 1

        self.vocab = sorted(self.unigram_counts.keys())
        self.vocab_size = len(self.vocab)
        return self

    def prob(self, v: str, w: str, alpha: float | None = None) -> float:
        """Возвращает сглаженную вероятность P(w | v) = (c(v, w) + a) / (c(v) + a * V)."""
        a = self.alpha if alpha is None else alpha
        c_v = self.unigram_counts.get(v, 0)
        c_vw = self.bigram_counts[v].get(w, 0) if v in self.bigram_counts else 0
        return (c_vw + a) / (c_v + a * self.vocab_size)

    def logprob(self, words: list[str], alpha: float | None = None) -> float:
        """Считает суммарный логарифм правдоподобия последовательности слов (начиная со 2-го)."""
        if len(words) < 2:
            return 0.0
        a = self.alpha if alpha is None else alpha
        total = 0.0
        for prev_w, next_w in zip(words, words[1:]):
            total += math.log(self.prob(prev_w, next_w, alpha=a))
        return total

    def perplexity(self, words: list[str], alpha: float | None = None) -> float:
        """Вычисляет перплексию exp(-1/N * sum log P(w_t | w_{t-1}))."""
        n = len(words) - 1
        if n <= 0:
            return float("inf")
        lp = self.logprob(words, alpha=alpha)
        return math.exp(-lp / n)

    def generate(
        self,
        start: str,
        length: int = 30,
        temperature: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> str:
        """Генерирует текст заданной длины от стартового слова с температурой T."""
        if rng is None:
            rng = np.random.default_rng(42)

        vocab_arr = np.array(self.vocab)
        v_len = self.vocab_size
        a = self.alpha
        result = [start]

        for _ in range(length - 1):
            curr = result[-1]
            c_v = self.unigram_counts.get(curr, 0)
            denom = c_v + a * v_len

            # Базовое распределение P(w | curr) со сглаживанием Лапласа
            probs = np.full(v_len, a / denom, dtype=np.float64)
            if curr in self.bigram_counts:
                row = self.bigram_counts[curr]
                # Находим индексы встретившихся продолжений в отсортированном словаре
                next_words = list(row.keys())
                indices = np.searchsorted(vocab_arr, next_words)
                counts = np.array([row[w] for w in next_words], dtype=np.float64)
                probs[indices] = (counts + a) / denom

            # Применяем температуру: возводим вероятности в степень 1/T и перенормируем
            # В лог-пространстве это численно устойчивее при малых T
            log_probs = np.log(probs) / temperature
            log_probs -= np.max(log_probs)
            scaled = np.exp(log_probs)
            scaled /= np.sum(scaled)

            next_idx = rng.choice(v_len, p=scaled)
            result.append(str(vocab_arr[next_idx]))

        return " ".join(result)


class BPETokenizer:
    """Токенизатор Byte-Pair Encoding (BPE) поверх символов слова с маркером </w>."""

    def __init__(self) -> None:
        self.merges: list[tuple[str, str]] = []
        self.ranks: dict[tuple[str, str], int] = {}
        self.vocab_size: int = 0

    def fit(
        self,
        words: list[str],
        num_merges: int = 1500,
        min_freq: int = 3,
    ) -> "BPETokenizer":
        """Обучает таблицу слияний на частотном словаре корпуса."""
        word_freqs = Counter(words)

        # Начальный алфавит считаем по всем словам корпуса, чтобы знать точный vocab_size
        base_chars: set[str] = {"</w>"}
        for w in word_freqs:
            base_chars.update(w)

        # Для ускорения обучения берём слова, встретившиеся не реже min_freq раз
        vocab_splits: dict[tuple[str, ...], int] = {}
        for w, freq in word_freqs.items():
            if freq >= min_freq:
                symbols = tuple(list(w) + ["</w>"])
                vocab_splits[symbols] = freq

        # Первичный подсчёт частот соседних пар символов
        pair_freqs: Counter[tuple[str, str]] = Counter()
        for symbols, freq in vocab_splits.items():
            for a, b in zip(symbols, symbols[1:]):
                pair_freqs[(a, b)] += freq

        self.merges = []
        self.ranks = {}

        for step in range(num_merges):
            if not pair_freqs:
                break

            # Выбираем самую частую пару (при равенстве частот — лексикографически для детерминизма)
            best_pair, best_freq = max(pair_freqs.items(), key=lambda x: (x[1], x[0]))
            if best_freq < 1:
                break

            self.merges.append(best_pair)
            self.ranks[best_pair] = step

            merged_sym = best_pair[0] + best_pair[1]
            new_splits: dict[tuple[str, ...], int] = {}
            new_pair_freqs: Counter[tuple[str, str]] = Counter()

            for symbols, freq in vocab_splits.items():
                # Сливаем best_pair внутри слова, если она там присутствует
                if len(symbols) >= 2 and best_pair[0] in symbols:
                    merged: list[str] = []
                    i = 0
                    n = len(symbols)
                    while i < n:
                        if (
                            i < n - 1
                            and symbols[i] == best_pair[0]
                            and symbols[i + 1] == best_pair[1]
                        ):
                            merged.append(merged_sym)
                            i += 2
                        else:
                            merged.append(symbols[i])
                            i += 1
                    updated = tuple(merged)
                else:
                    updated = symbols

                new_splits[updated] = freq
                for a, b in zip(updated, updated[1:]):
                    new_pair_freqs[(a, b)] += freq

            vocab_splits = new_splits
            pair_freqs = new_pair_freqs

        self.vocab_size = len(base_chars) + len(self.merges)
        return self

    def encode_word(self, word: str) -> list[str]:
        """Разбивает одно слово на BPE-токены по выученным рангам слияний."""
        sym = list(word) + ["</w>"]
        while len(sym) > 1:
            ranked = [
                (self.ranks[pair], i)
                for i, pair in enumerate(zip(sym, sym[1:]))
                if pair in self.ranks
            ]
            if not ranked:
                break
            _, i = min(ranked)
            sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2 :]
        return sym


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    # 1. Загрузка и разбиение корпуса (90% train / 10% val)
    words = load_words()
    total_words = len(words)
    val_size = int(round(total_words * 0.1))
    train_size = total_words - val_size

    train_words = words[:train_size]
    val_words = words[train_size:]

    word_counts = Counter(words)
    top20 = [[w, c] for w, c in word_counts.most_common(20)]

    # 2. Обучение биграммной модели и расчёт метрик
    lm = BigramLanguageModel(alpha=0.01).fit(train_words)

    perplexity_dict = {
        "1": round(lm.perplexity(val_words, alpha=1.0), 1),
        "0.1": round(lm.perplexity(val_words, alpha=0.1), 1),
        "0.01": round(lm.perplexity(val_words, alpha=0.01), 1),
    }

    # Правдоподобие первых 12 слов отложенной выборки и их перемешанной версии
    sentence_words = val_words[:12]
    shuffled_words = list(sentence_words)
    shuf_rng = random.Random(42)
    while shuffled_words == sentence_words:
        shuf_rng.shuffle(shuffled_words)

    unseen_pairs = sum(
        1
        for v, w in zip(sentence_words, sentence_words[1:])
        if lm.bigram_counts[v].get(w, 0) == 0
    )

    likelihood_dict = {
        "sentence": " ".join(sentence_words),
        "shuffled": " ".join(shuffled_words),
        "alpha": 0.01,
        "logprob_sentence": round(lm.logprob(sentence_words, alpha=0.01), 2),
        "logprob_shuffled": round(lm.logprob(shuffled_words, alpha=0.01), 2),
        "unseen_pairs_in_sentence": unseen_pairs,
        "note": "без сглаживания хотя бы одна пара дает log 0, сравнение невозможно",
    }

    # Генерация образцов текста с температурой
    gen_rng = np.random.default_rng(42)
    generation_list = []
    for temp in (0.5, 1.0, 2.0):
        for start_word in ("князь", "она"):
            text_sample = lm.generate(
                start=start_word,
                length=30,
                temperature=temp,
                rng=gen_rng,
            )
            generation_list.append(
                {
                    "temperature": temp,
                    "start": start_word,
                    "text": text_sample,
                }
            )

    bigram_artifact = {
        "corpus": CORPUS_URL,
        "words": total_words,
        "train_words": train_size,
        "val_words": val_size,
        "vocab_size": lm.vocab_size,
        "top20": top20,
        "perplexity": perplexity_dict,
        "likelihood": likelihood_dict,
        "generation": generation_list,
    }
    (ARTIFACTS / "bigram.json").write_text(
        json.dumps(bigram_artifact, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3. Обучение и оценка BPE-токенизатора
    num_merges = 200 if args.fast else 1500
    min_freq = 5 if args.fast else 3
    bpe = BPETokenizer().fit(words, num_merges=num_merges, min_freq=min_freq)

    # Кэшируем разбиение уникальных слов для быстрого подсчёта по всему корпусу
    encoded_cache = {w: bpe.encode_word(w) for w in word_counts}
    total_chars = sum(len(w) * freq for w, freq in word_counts.items())
    total_tokens_bpe = sum(len(encoded_cache[w]) * freq for w, freq in word_counts.items())

    example_words = ["наполеон", "андрей", "сказала", "неудовольствие", "лошадь"]
    examples_dict = {w: bpe.encode_word(w) for w in example_words}

    bpe_artifact = {
        "vocab_size": bpe.vocab_size,
        "num_merges": len(bpe.merges),
        "merges": [[a, b] for a, b in bpe.merges],
        "stats": {
            "chars": total_chars,
            "words": total_words,
            "tokens_bpe": total_tokens_bpe,
            "tokens_per_word": round(total_tokens_bpe / total_words, 3),
            "compression_vs_chars": round(total_chars / total_tokens_bpe, 3),
        },
        "examples": examples_dict,
    }
    (ARTIFACTS / "bpe.json").write_text(
        json.dumps(bpe_artifact, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Готово! Режим: {'fast' if args.fast else 'full'}. Артефакты сохранены в {ARTIFACTS}")


if __name__ == "__main__":
    main()
