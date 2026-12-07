import csv
import json
import math
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from run import (
    ARTIFACTS,
    BPE_DEFAULT,
    HERE,
    BPECodec,
    TinyTransformerLM,
    evaluate_val_windows,
    generate,
    load_words,
    sample_batch,
    set_seed,
)

MODEL_NAME = "Qwen/Qwen3-0.6B-Base"


@torch.no_grad()
def qwen_generate_kv(
    model, tokenizer, prompt: str, max_new_tokens: int = 30, use_cache: bool = True
) -> tuple[list[int], list[int]]:
    """Генерация на Qwen3-0.6B-Base: с KV-кэшем (use_cache=True) и без него."""
    device = next(model.parameters()).device
    prompt_ids: list[int] = tokenizer.encode(prompt, add_special_tokens=False)
    generated: list[int] = []

    if use_cache:
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model(input_ids=input_ids, use_cache=True)
        past = out.past_key_values
        next_token = int(torch.argmax(out.logits[0, -1, :]).item())
        generated.append(next_token)

        for _ in range(max_new_tokens - 1):
            step_ids = torch.tensor([[next_token]], dtype=torch.long, device=device)
            out = model(input_ids=step_ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_token = int(torch.argmax(out.logits[0, -1, :]).item())
            generated.append(next_token)
    else:
        ctx = list(prompt_ids)
        for _ in range(max_new_tokens):
            input_ids = torch.tensor([ctx], dtype=torch.long, device=device)
            out = model(input_ids=input_ids, use_cache=False)
            next_token = int(torch.argmax(out.logits[0, -1, :]).item())
            ctx.append(next_token)
            generated.append(next_token)

    return prompt_ids, generated


@torch.no_grad()
def run_qwen_bonuses(val_words: list[str], eval_word_count: int) -> None:
    print(f"Загружаю {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).eval()

    # Бонус 1: Третья точка qwen в eval.json на тех же 2000 словах валидации
    eval_text = " ".join(val_words[:eval_word_count])
    enc = tokenizer(eval_text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"]
    total_tokens = input_ids.size(1)

    total_nll = 0.0
    evaluated = 0
    chunk_len = 512
    for start in range(0, total_tokens - 1, chunk_len):
        end = min(start + chunk_len + 1, total_tokens)
        sub = input_ids[:, start:end]
        logits = model(input_ids=sub, use_cache=False).logits[:, :-1, :]
        targets = sub[:, 1:]
        total_nll += float(
            F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item()
        )
        evaluated += targets.size(1)

    nats_per_word = total_nll / eval_word_count
    eval_path = ARTIFACTS / "eval.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    eval_data["qwen"] = {
        "model": MODEL_NAME,
        "tokens": evaluated,
        "nats_total": round(total_nll, 2),
        "nats_per_word": round(nats_per_word, 4),
        "ppl_per_word": round(math.exp(nats_per_word), 2),
    }
    eval_path.write_text(json.dumps(eval_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # Бонус 2: Сверка жадной генерации с model.generate и замер скорости кэша
    prompt = "Князь Андрей вошел в комнату и"
    n_new = 30

    t0 = time.perf_counter()
    prompt_ids, ours_ids = qwen_generate_kv(model, tokenizer, prompt, max_new_tokens=n_new, use_cache=True)
    sec_cache = time.perf_counter() - t0

    t1 = time.perf_counter()
    _, no_cache_ids = qwen_generate_kv(model, tokenizer, prompt, max_new_tokens=n_new, use_cache=False)
    sec_no_cache = time.perf_counter() - t1

    ids_tensor = torch.tensor([prompt_ids])
    hf_out = model.generate(
        ids_tensor, do_sample=False, max_new_tokens=n_new, pad_token_id=tokenizer.eos_token_id
    )
    hf_ids = hf_out[0, ids_tensor.size(1) :].tolist()

    greedy_check = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "ours_ids": ours_ids,
        "hf_ids": hf_ids,
        "match": (ours_ids == hf_ids),
    }
    (ARTIFACTS / "greedy_check.json").write_text(
        json.dumps(greedy_check, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with open(ARTIFACTS / "speed.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "new_tokens", "seconds", "tokens_per_second"])
        writer.writeheader()
        writer.writerow(
            {
                "mode": "cache",
                "new_tokens": n_new,
                "seconds": round(sec_cache, 4),
                "tokens_per_second": round(n_new / sec_cache, 2),
            }
        )
        writer.writerow(
            {
                "mode": "no_cache",
                "new_tokens": n_new,
                "seconds": round(sec_no_cache, 4),
                "tokens_per_second": round(n_new / sec_no_cache, 2),
            }
        )
def run_scaling_law(train_data: torch.Tensor, val_data: torch.Tensor, vocab_size: int) -> dict:
    """Бонус 3: Сравнение моделей с шириной 64, 128 и 256 при одинаковых данных и числе шагов."""
    print("Запускаю эксперимент по закону масштабирования (d_model = 64, 128, 256)...")
    steps = 500
    batch_size = 32
    context = 128
    results = {}

    val_gen = torch.Generator()
    val_gen.manual_seed(100)
    val_x, val_y = sample_batch(val_data, 20, context, val_gen)

    for d_model in (64, 128, 256):
        set_seed(0)
        n_heads = 4
        model = TinyTransformerLM(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=4,
            n_heads=n_heads,
            d_ff=d_model * 4,
            context=context,
        )
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        t_gen = torch.Generator()
        t_gen.manual_seed(0)

        curve = [{"step": 0, "val_loss": round(evaluate_val_windows(model, val_x, val_y), 4)}]
        for step in range(1, steps + 1):
            xb, yb = sample_batch(train_data, batch_size, context, t_gen)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0:
                curve.append({"step": step, "val_loss": round(evaluate_val_windows(model, val_x, val_y), 4)})

        results[str(d_model)] = {"n_params": n_params, "val_curve": curve}
        print(f"d_model={d_model} ({n_params} params) -> final val_loss={curve[-1]['val_loss']}")

    return results


def run_python_code_corpus() -> dict:
    """Бонус 4: Обучение такой же модели и BPE на исходниках Python (репозиторий psf/requests)."""
    print("Запускаю обучение на корпусе исходников Python...")
    zip_path = HERE / "requests_src.zip"
    zip_url = (
        "https://github.com/"
        "psf/requests/archive/refs/heads/main.zip"
    )
    if not zip_path.exists():
        urllib.request.urlretrieve(zip_url, zip_path)

    py_texts: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".py"):
                py_texts.append(zf.read(name).decode("utf-8", errors="ignore"))

    full_code = "\n".join(py_texts)
    # Токенизация слов/идентификаторов и знаков пунктуации кода
    import re
    tokens_raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\n|    |[^\sA-Za-z0-9_]", full_code)
    word_freqs = Counter(tokens_raw)

    # Обучаем BPE на 800 слияний поверх токенов кода
    splits = {tuple(list(w) + ["</w>"]): freq for w, freq in word_freqs.items() if freq >= 2}
    merges: list[tuple[str, str]] = []
    for _ in range(800):
        pair_freqs: Counter[tuple[str, str]] = Counter()
        for sym, freq in splits.items():
            for a, b in zip(sym, sym[1:]):
                pair_freqs[(a, b)] += freq
        if not pair_freqs:
            break
        best_pair, _ = max(pair_freqs.items(), key=lambda x: (x[1], x[0]))
        merges.append(best_pair)
        merged_str = best_pair[0] + best_pair[1]
        new_splits = {}
        for sym, freq in splits.items():
            out, i, n = [], 0, len(sym)
            while i < n:
                if i < n - 1 and sym[i] == best_pair[0] and sym[i + 1] == best_pair[1]:
                    out.append(merged_str)
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            new_splits[tuple(out)] = freq
        splits = new_splits

    # Сохраняем временный BPE и переиспользуем BPECodec
    tmp_bpe = HERE / "tmp_py_bpe.json"
    tmp_bpe.write_text(json.dumps({"num_merges": len(merges), "merges": merges}), encoding="utf-8")
    py_codec = BPECodec(tmp_bpe)
    py_codec.build_vocab(tokens_raw)
    tmp_bpe.unlink(missing_ok=True)

    code_ids = py_codec.encode_words(tokens_raw)
    data = torch.tensor(code_ids, dtype=torch.long)

    set_seed(0)
    model = TinyTransformerLM(vocab_size=py_codec.vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=512, context=128)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    t_gen = torch.Generator()
    t_gen.manual_seed(0)

    samples_by_step = {}
    prompt = "def send"
    for step in range(0, 401):
        if step in (0, 100, 400):
            s_gen = torch.Generator()
            s_gen.manual_seed(42)
            # Декодируем с сохранением переносов строк и отступов
            p_ids = [py_codec.tok2id[t] for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\n|    |[^\sA-Za-z0-9_]", prompt) for t in py_codec.encode_word_tokens(w)]
            ctx = list(p_ids)
            out_ids = []
            model.eval()
            with torch.no_grad():
                for _ in range(50):
                    logits = model(torch.tensor([ctx[-128:]]))[0, -1, :]
                    probs = F.softmax(logits / 0.8, dim=-1)
                    nxt = int(torch.multinomial(probs, 1, generator=s_gen).item())
                    ctx.append(nxt)
                    out_ids.append(nxt)
            model.train()
            raw_str = "".join(py_codec.id2tok[i] for i in out_ids).replace("</w>", " ")
            samples_by_step[str(step)] = f"{prompt} {raw_str}"

        if step == 400:
            break
        xb, yb = sample_batch(data, 32, 128, t_gen)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, py_codec.vocab_size), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return {
        "total_code_tokens": len(code_ids),
        "vocab_size": py_codec.vocab_size,
        "samples": samples_by_step,
    }


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    words = load_words()
    val_word_count = int(round(len(words) * 0.1))
    train_words = words[:-val_word_count]
    val_words = words[-val_word_count:]

    # 1. Бонусы с Qwen3-0.6B-Base (eval.json, greedy_check.json, speed.csv)
    run_qwen_bonuses(val_words, eval_word_count=2000)

    # 2. Закон масштабирования и второй корпус (Python-код)
    codec = BPECodec(BPE_DEFAULT)
    codec.build_vocab(words)
    train_data = torch.tensor(codec.encode_words(train_words), dtype=torch.long)
    val_data = torch.tensor(codec.encode_words(val_words), dtype=torch.long)

    scaling_res = run_scaling_law(train_data, val_data, codec.vocab_size)
    python_res = run_python_code_corpus()

    (ARTIFACTS / "bonus_experiments.json").write_text(
        json.dumps(
            {"scaling_law": scaling_res, "python_corpus": python_res},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Готово! Все бонусы второй работы выполнены.")


if __name__ == "__main__":
    main()