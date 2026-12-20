"""Train the two custom models and fine-tune mT0."""

import json
import math
import sys

import time
from data import load_rows
from models import INPUT, OUTPUT
from models import RESULTS, WEIGHTS, create_model, device, nn, sp, torch, use_bf16


def train_text(rows):
    for row in rows:
        if row["split"] == "train":
            yield row["q"]
            yield row["a"]


def make_batches(rows, tokenizer, name):
    groups = {"train": [], "val": []}
    for row in rows:
        split, question, answer = row["split"], row["q"], row["a"]
        if split == "test":
            continue
        if name == "MT0":
            x = tokenizer.encode(question, truncation=True, max_length=INPUT)
            y = tokenizer.encode(answer, truncation=True, max_length=OUTPUT)
        else:
            # 1 starts the reply. 2 ends a sequence. 0 is reserved for padding.
            x = tokenizer.encode(question)[: INPUT - 1] + [2]
            y = [1] + tokenizer.encode(answer)[: OUTPUT - 1] + [2]
        groups[split].append((torch.tensor(x), torch.tensor(y)))
    size = 6 if name == "MT0" else 64
    for split in groups:
        groups[split] = torch.utils.data.DataLoader(
            groups[split],
            batch_size=size,
            shuffle=split == "train",
            collate_fn=pad_batch,
        )
    return groups


def pad_batch(batch):
    questions, answers = zip(*batch)
    x = nn.utils.rnn.pad_sequence(questions, batch_first=True)
    y = nn.utils.rnn.pad_sequence(answers, batch_first=True)
    return x, y


def batch_loss(name, model, x, y):
    if name == "MT0":
        # Hugging Face shifts the target internally and ignores labels set to -100.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            result = model(
                input_ids=x, attention_mask=x.ne(0), labels=y.masked_fill(y == 0, -100)
            )
        return result.loss, y.ne(0).sum().item()
    # Predict the next token from the preceding answer tokens.
    logits = model(x, y[:, :-1])
    target = y[:, 1:]
    loss = nn.functional.cross_entropy(logits.transpose(1, 2), target, ignore_index=0)
    return loss, target.ne(0).sum().item()


def run_epoch(name, model, batches, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0
    tokens = 0
    with torch.set_grad_enabled(training):
        for x, y in batches:
            loss, count = batch_loss(name, model, x.to(device), y.to(device))
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            total += loss.item() * count
            tokens += count
    return total / tokens


def fit(rows, name, rates, epochs):
    trials = []
    best = math.inf
    for rate in rates:
        torch.manual_seed(7)
        model, tok = create_model(name)
        if name == "MT0":
            model.config.use_cache = False
        model.to(device)
        batches = make_batches(rows, tok, name)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=rate)
        count = sum(p.numel() for p in params)
        total = sum(p.numel() for p in model.parameters())
        start = time.perf_counter()
        history = []
        stale = 0
        lowest = math.inf
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(name, model, batches["train"], optimizer)
            val_loss = run_epoch(name, model, batches["val"])
            if not math.isfinite(val_loss):
                raise ValueError("Invalid validation loss")
            history.append([train_loss, val_loss])
            print(
                name,
                rate,
                epoch,
                round(train_loss, 4),
                round(val_loss, 4),
                round(time.perf_counter() - start),
                flush=True,
            )
            if val_loss < best:
                best = val_loss
                choice = [rate, epoch]
                weights = {
                    k: p.detach().cpu()
                    for k, p in model.named_parameters()
                    if p.requires_grad
                }
                torch.save(weights, WEIGHTS / (name + ".pt"))
            if val_loss < lowest:
                lowest = val_loss
                stale = 0
            else:
                stale += 1
                if stale >= 2:
                    break
        trials.append(
            dict(rate=rate, history=history, seconds=time.perf_counter() - start)
        )
        stats = dict(
            trials=trials,
            choice=choice,
            best=best,
            trainable=count,
            total=total,
            gpu=torch.cuda.get_device_name(),
        )
        (RESULTS / (name + ".json")).write_text(json.dumps(stats, indent=2))
        del optimizer, model, params


if __name__ == "__main__":
    if device != "cuda":
        sys.exit("Training requires CUDA.")
    print(torch.cuda.get_device_name(), flush=True)
    rows = load_rows()
    RESULTS.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    if "mt0" not in sys.argv:
        sp.SentencePieceTrainer.train(
            sentence_iterator=train_text(rows),
            model_prefix=str(WEIGHTS / "travel"),
            vocab_size=1600,
            pad_id=0,
            bos_id=1,
            eos_id=2,
            unk_id=3,
            minloglevel=2,
            num_threads=1,
            shuffle_input_sentence=False,
        )
        fit(rows, "GRU", [0.003, 0.001], 16)
        fit(rows, "Scratch", [0.001, 0.0005], 16)
    if "small" not in sys.argv:
        fit(rows, "MT0", [0.0001, 0.0003], 3)
