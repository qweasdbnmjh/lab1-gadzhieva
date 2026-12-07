import argparse
import csv
import json
import math
import random
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE_DEFAULT = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS_LOCAL = HERE / "corpus.txt"
CORPUS_PT01 = HERE.parent / "pt01" / "corpus.txt"
CORPUS_URL = (
    "https://raw.githubusercontent.com/"
    "nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
)

WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_words() -> list[str]:
    if CORPUS_PT01.exists():
        text = CORPUS_PT01.read_text(encoding="utf-8")
    else:
        if not CORPUS_LOCAL.exists():
            urllib.request.urlretrieve(CORPUS_URL, CORPUS_LOCAL)
        text = CORPUS_LOCAL.read_text(encoding="utf-8")
    return WORD_RE.findall(text.lower().replace("ё", "е"))
class BigramLanguageModel:
    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha
        self.unigram_counts: Counter[str] = Counter()
        self.bigram_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocab_size: int = 0

    def fit(self, words: list[str]) -> "BigramLanguageModel":
        self.unigram_counts = Counter(words)
        self.bigram_counts = defaultdict(Counter)
        for v, w in zip(words, words[1:]):
            self.bigram_counts[v][w] += 1
        self.vocab_size = len(self.unigram_counts)
        return self

    def prob(self, v: str, w: str, alpha: float | None = None) -> float:
        a = self.alpha if alpha is None else alpha
        c_v = self.unigram_counts.get(v, 0)
        c_vw = self.bigram_counts[v].get(w, 0) if v in self.bigram_counts else 0
        return (c_vw + a) / (c_v + a * self.vocab_size)

    def nll_total(self, words: list[str], alpha: float | None = None) -> float:
        a = self.alpha if alpha is None else alpha
        return sum(-math.log(self.prob(v, w, alpha=a)) for v, w in zip(words, words[1:]))


class BPECodec:
    def __init__(self, bpe_path: Path) -> None:
        data = json.loads(bpe_path.read_text(encoding="utf-8"))
        self.num_merges: int = int(data["num_merges"])
        self.merges: list[tuple[str, str]] = [(a, b) for a, b in data["merges"]]
        self.ranks: dict[tuple[str, str], int] = {pair: i for i, pair in enumerate(self.merges)}
        self.word_cache: dict[str, list[str]] = {}
        self.tok2id: dict[str, int] = {}
        self.id2tok: list[str] = []

    def encode_word_tokens(self, word: str) -> list[str]:
        if word in self.word_cache:
            return self.word_cache[word]
        sym = list(word) + ["</w>"]
        while len(sym) > 1:
            ranked = [(self.ranks[p], i) for i, p in enumerate(zip(sym, sym[1:])) if p in self.ranks]
            if not ranked:
                break
            _, i = min(ranked)
            sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2 :]
        self.word_cache[word] = sym
        return sym

    def build_vocab(self, all_words: list[str]) -> None:
        tokens_set: set[str] = {"</w>"}
        for a, b in self.merges:
            tokens_set.update((a, b, a + b))
        for w in set(all_words):
            tokens_set.update(self.encode_word_tokens(w))
        self.id2tok = sorted(tokens_set)
        self.tok2id = {tok: idx for idx, tok in enumerate(self.id2tok)}

    @property
    def vocab_size(self) -> int:
        return len(self.id2tok)

    def encode_words(self, words: list[str]) -> list[int]:
        return [self.tok2id[tok] for w in words for tok in self.encode_word_tokens(w)]

    def encode_text(self, text: str) -> list[int]:
        return self.encode_words(WORD_RE.findall(text.lower().replace("ё", "е")))

    def decode_ids(self, ids: list[int]) -> str:
        pieces = [self.id2tok[i] for i in ids if 0 <= i < len(self.id2tok)]
        return "".join(pieces).replace("</w>", " ").strip()

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, context: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        mask = torch.triu(torch.ones(context, context, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, context: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ff2(F.gelu(self.ff1(self.ln2(x))))


class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 4, n_heads: int = 4, d_ff: int = 512, context: int = 128) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.context = context
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, context) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = idx.shape
        pos = torch.arange(seq_len, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


def sample_batch(data: torch.Tensor, batch_size: int, context: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = data.size(0) - context - 1
    starts = torch.randint(0, max_start, (batch_size,), generator=gen)
    offsets = torch.arange(context + 1).unsqueeze(0)
    seqs = data[starts.unsqueeze(1) + offsets]
    return seqs[:, :-1], seqs[:, 1:]


@torch.no_grad()
def evaluate_val_windows(model: TinyTransformerLM, val_windows_x: torch.Tensor, val_windows_y: torch.Tensor) -> float:
    model.eval()
    logits = model(val_windows_x)
    loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), val_windows_y.reshape(-1))
    model.train()
    return float(loss.item())
@torch.no_grad()
def generate(
    model: TinyTransformerLM,
    codec: BPECodec,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float | None = None,
    gen: torch.Generator | None = None,
) -> tuple[str, list[int]]:
    """Генерирует max_new_tokens токенов от затравки с поддержкой greedy, temperature и top-p."""
    model.eval()
    device = next(model.parameters()).device
    prompt_ids = codec.encode_text(prompt)
    ctx_ids = list(prompt_ids)
    new_ids: list[int] = []

    for _ in range(max_new_tokens):
        window = torch.tensor([ctx_ids[-model.context :]], dtype=torch.long, device=device)
        logits = model(window)[0, -1, :]

        if temperature == 0.0:
            next_id = int(torch.argmax(logits).item())
        else:
            scaled_logits = logits / temperature
            probs = F.softmax(scaled_logits, dim=-1)

            if top_p is not None:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove_mask = (cum_probs - sorted_probs) >= top_p
                sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum()
                sampled_pos = int(torch.multinomial(sorted_probs, num_samples=1, generator=gen).item())
                next_id = int(sorted_indices[sampled_pos].item())
            else:
                next_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

        ctx_ids.append(next_id)
        new_ids.append(next_id)

    model.train()
    return codec.decode_ids(new_ids), new_ids


def first_repeat(ids: list[int], n: int = 4) -> int | None:
    """Находит индекс начала первой повторившейся n-граммы токенов."""
    seen: set[tuple[int, ...]] = set()
    for i in range(n, len(ids) + 1):
        gram = tuple(ids[i - n : i])
        if gram in seen:
            return i - n
        seen.add(gram)
    return None


@torch.no_grad()
def evaluate_transformer_nll(
    model: TinyTransformerLM, token_ids: list[int]
) -> tuple[float, int]:
    """Считает точную сумму -log P(x_t | x_{<t}) по всем токенам последовательности."""
    model.eval()
    device = next(model.parameters()).device
    data = torch.tensor(token_ids, dtype=torch.long, device=device)
    total_tokens = data.size(0)
    context = model.context

    total_nll = 0.0
    evaluated_tokens = 0

    first_len = min(total_tokens, context + 1)
    if first_len > 1:
        inp = data[: first_len - 1].unsqueeze(0)
        tgt = data[1:first_len]
        logits = model(inp)
        total_nll += float(F.cross_entropy(logits.squeeze(0), tgt, reduction="sum").item())
        evaluated_tokens += tgt.size(0)

    if total_tokens > context + 1:
        num_rem = total_tokens - (context + 1)
        batch_eval = 128
        for start in range(0, num_rem, batch_eval):
            end = min(start + batch_eval, num_rem)
            idx_range = torch.arange(start + 1, end + 1, device=device)
            windows = data[idx_range.unsqueeze(1) + torch.arange(context, device=device).unsqueeze(0)]
            targets = data[idx_range + context]
            logits = model(windows)[:, -1, :]
            total_nll += float(F.cross_entropy(logits, targets, reduction="sum").item())
            evaluated_tokens += targets.size(0)

    return total_nll, evaluated_tokens
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--bpe", type=Path, default=BPE_DEFAULT, help="путь к bpe.json из работы 1")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    seed = 0
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    words = load_words()
    total_words = len(words)
    val_word_count = int(round(total_words * 0.1))
    train_words = words[:-val_word_count]
    val_words = words[-val_word_count:]

    codec = BPECodec(args.bpe)
    codec.build_vocab(words)

    train_ids = codec.encode_words(train_words)
    val_ids = codec.encode_words(val_words)

    train_data = torch.tensor(train_ids, dtype=torch.long, device=device)
    val_data = torch.tensor(val_ids, dtype=torch.long, device=device)

    d_model = 128
    n_layers = 4
    n_heads = 4
    d_ff = 512
    context = 128
    lr = 1e-3

    steps = 200 if args.fast else 2000
    batch_size = 16 if args.fast else 32
    eval_interval = 25 if args.fast else 100
    sample_steps = {0, 50, 100, steps} if args.fast else {0, 100, 500, steps}
    max_new_gen = 40 if args.fast else 80
    eval_words_limit = 300 if args.fast else 2000

    model = TinyTransformerLM(
        vocab_size=codec.vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        context=context,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    val_gen = torch.Generator(device=device)
    val_gen.manual_seed(seed + 100)
    val_x, val_y = sample_batch(val_data, 20, context, val_gen)

    train_gen = torch.Generator(device=device)
    train_gen.manual_seed(seed)

    curve_rows: list[dict[str, float | int]] = []
    samples_list: list[dict[str, str | int]] = []
    sample_prompt = "князь андрей"
    sample_temp = 0.8

    init_x, init_y = sample_batch(train_data, batch_size, context, train_gen)
    with torch.no_grad():
        init_logits = model(init_x)
        init_train_loss = float(
            F.cross_entropy(init_logits.reshape(-1, model.vocab_size), init_y.reshape(-1)).item()
        )
    init_val_loss = evaluate_val_windows(model, val_x, val_y)
    curve_rows.append(
        {
            "step": 0,
            "train_loss": round(init_train_loss, 4),
            "val_loss": round(init_val_loss, 4),
        }
    )

    s_gen = torch.Generator(device=device)
    s_gen.manual_seed(seed + 42)
    gen_text, _ = generate(model, codec, sample_prompt, max_new_tokens=60, temperature=sample_temp, gen=s_gen)
    samples_list.append({"step": 0, "text": f"{sample_prompt} {gen_text}".strip()})

    t0 = time.perf_counter()
    running_loss = 0.0
    running_count = 0

    for step in range(1, steps + 1):
        xb, yb = sample_batch(train_data, batch_size, context, train_gen)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), yb.reshape(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        running_loss += float(loss.item())
        running_count += 1

        if step % eval_interval == 0:
            avg_train_loss = running_loss / running_count
            val_loss = evaluate_val_windows(model, val_x, val_y)
            curve_rows.append(
                {
                    "step": step,
                    "train_loss": round(avg_train_loss, 4),
                    "val_loss": round(val_loss, 4),
                }
            )
            running_loss = 0.0
            running_count = 0
            print(f"Step {step}/{steps} | train_loss={avg_train_loss:.4f} | val_loss={val_loss:.4f}")

        if step in sample_steps:
            s_gen = torch.Generator(device=device)
            s_gen.manual_seed(seed + 42)
            gen_text, _ = generate(
                model, codec, sample_prompt, max_new_tokens=60, temperature=sample_temp, gen=s_gen
            )
            samples_list.append({"step": step, "text": f"{sample_prompt} {gen_text}".strip()})

    train_minutes = round((time.perf_counter() - t0) / 60.0, 2)

    tiny_config = {
        "vocab_size": codec.vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "context": context,
        "steps": steps,
        "batch": batch_size,
        "lr": lr,
        "seed": seed,
        "n_params": n_params,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "train_minutes": train_minutes,
        "device": device.type,
        "bpe_merges": codec.num_merges,
    }
    (ARTIFACTS / "tiny_config.json").write_text(
        json.dumps(tiny_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with open(ARTIFACTS / "train_curve.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(curve_rows)

    samples_artifact = {
        "prompt": sample_prompt,
        "temperature": sample_temp,
        "samples": samples_list,
    }
    (ARTIFACTS / "samples.json").write_text(
        json.dumps(samples_artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    runs_list = []
    for mode_name, temp, p_val in modes:
        mode_gen = torch.Generator(device=device)
        mode_gen.manual_seed(seed + 7)
        text_out, ids_out = generate(
            model,
            codec,
            sample_prompt,
            max_new_tokens=max_new_gen,
            temperature=temp,
            top_p=p_val,
            gen=mode_gen,
        )
        run_entry: dict[str, object] = {
            "name": mode_name,
            "temperature": temp,
            "top_p": p_val,
            "text": text_out,
            "ids": ids_out,
            "n_tokens": len(ids_out),
        }
        if mode_name == "greedy":
            run_entry["loop_start"] = first_repeat(ids_out, n=4)
        runs_list.append(run_entry)

    generation_artifact = {
        "model": "tiny",
        "prompt": sample_prompt,
        "max_new_tokens": max_new_gen,
        "runs": runs_list,
    }
    (ARTIFACTS / "generation.json").write_text(
        json.dumps(generation_artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    eval_words = val_words[:eval_words_limit]
    bigram_lm = BigramLanguageModel(alpha=0.01).fit(train_words)
    bg_nats_total = bigram_lm.nll_total(eval_words, alpha=0.01)
    bg_nats_per_word = bg_nats_total / len(eval_words)

    eval_token_ids = codec.encode_words(eval_words)
    tf_nats_total, tf_eval_tokens = evaluate_transformer_nll(model, eval_token_ids)
    tf_nats_per_word = tf_nats_total / len(eval_words)

    eval_artifact = {
        "words": len(eval_words),
        "bigram": {
            "alpha": 0.01,
            "tokens": len(eval_words) - 1,
            "nats_total": round(bg_nats_total, 2),
            "nats_per_word": round(bg_nats_per_word, 4),
            "ppl_per_word": round(math.exp(bg_nats_per_word), 2),
        },
        "tiny": {
            "tokens": tf_eval_tokens,
            "nats_total": round(tf_nats_total, 2),
            "nats_per_word": round(tf_nats_per_word, 4),
            "ppl_per_word": round(math.exp(tf_nats_per_word), 2),
        },
    }
    (ARTIFACTS / "eval.json").write_text(
        json.dumps(eval_artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Готово! Режим: {'fast' if args.fast else 'full'}. Артефакты сохранены в {ARTIFACTS}")


if __name__ == "__main__":
    main()
