"""Three encoder-decoder models for travel follow-up questions."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "runtime/gpu_lib"))
sys.path.insert(1, str(ROOT / "runtime/packages"))
import torch
import sentencepiece as sp
from torch import nn

torch.set_num_threads(3)
device = "cuda" if torch.cuda.is_available() else "cpu"
use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
NAMES = ["GRU", "Scratch", "MT0"]
WIDTH = 128
INPUT = 80
OUTPUT = 40


class GRU(nn.Module):
    """Read both directions. Each decoder step attends to the input."""

    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size, WIDTH, padding_idx=0)
        self.encoder = nn.GRU(WIDTH, 64, batch_first=True, bidirectional=True)
        self.decoder = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.drop = nn.Dropout(0.15)
        self.out = nn.Linear(2 * WIDTH, size)

    def forward(self, x, y):
        lengths = x.ne(0).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.drop(self.emb(x)), lengths, batch_first=True, enforce_sorted=False
        )
        states, last = self.encoder(packed)
        memory, _ = nn.utils.rnn.pad_packed_sequence(states, batch_first=True)
        start = torch.cat([last[0], last[1]], dim=1).unsqueeze(0)
        decoded, _ = self.decoder(self.drop(self.emb(y)), start)
        scores = decoded @ memory.transpose(1, 2)
        weights = scores.masked_fill(x[:, None, :] == 0, -torch.inf).softmax(-1)
        context = weights @ memory
        return self.out(torch.cat([decoded, context], dim=-1))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(WIDTH, WIDTH)
        self.k = nn.Linear(WIDTH, WIDTH)
        self.v = nn.Linear(WIDTH, WIDTH)
        self.merge = nn.Linear(WIDTH, WIDTH)

    def heads(self, tensor):
        return tensor.reshape(len(tensor), -1, 4, WIDTH // 4).transpose(1, 2)

    def forward(self, query, memory, mask):
        q = self.heads(self.q(query))
        k = self.heads(self.k(memory))
        v = self.heads(self.v(memory))
        scores = q @ k.transpose(-1, -2) / (WIDTH // 4) ** 0.5
        weights = scores.masked_fill(mask, -torch.inf).softmax(-1)
        context = (weights @ v).transpose(1, 2).reshape_as(query)
        return self.merge(context)


def feedforward():
    return nn.Sequential(
        nn.Linear(WIDTH, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, WIDTH)
    )


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.ff = feedforward()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)

    def forward(self, x, padding):
        x = self.norm1(x + self.attention(x, x, padding))
        return self.norm2(x + self.ff(x))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.cross = Attention()
        self.ff = feedforward()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.norm3 = nn.LayerNorm(WIDTH)

    def forward(self, y, memory, padding, mask):
        y = self.norm1(y + self.attention(y, y, mask))
        y = self.norm2(y + self.cross(y, memory, padding))
        return self.norm3(y + self.ff(y))


class Scratch(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size, WIDTH, padding_idx=0)
        self.positions = nn.Embedding(INPUT, WIDTH)
        self.dropout = nn.Dropout(0.1)
        self.encoders = nn.ModuleList([Encoder(), Encoder()])
        self.decoders = nn.ModuleList([Decoder(), Decoder()])
        self.out = nn.Linear(WIDTH, size)

    def embed(self, tokens):
        positions = torch.arange(tokens.size(1), device=tokens.device)
        return self.dropout(self.emb(tokens) + self.positions(positions))

    def forward(self, x, y):
        padding = x[:, None, None, :] == 0
        future = torch.ones(
            y.size(1), y.size(1), dtype=torch.bool, device=y.device
        ).triu(1)
        mask = future | (y[:, None, None, :] == 0)
        memory = self.embed(x)
        for encoder in self.encoders:
            memory = encoder(memory, padding)
        output = self.embed(y)
        for decoder in self.decoders:
            output = decoder(output, memory, padding, mask)
        return self.out(output)


def create_model(name):
    if name == "MT0":
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        path = WEIGHTS / "mt0"
        tokenizer = AutoTokenizer.from_pretrained(path)
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=dtype)
        model.requires_grad_(False)
        for block in model.decoder.block[-2:]:
            block.float().requires_grad_(True)
    else:
        tokenizer = sp.SentencePieceProcessor(model_file=str(WEIGHTS / "travel.model"))
        model = GRU(len(tokenizer)) if name == "GRU" else Scratch(len(tokenizer))
    return model, tokenizer


loaded = {}


def load(name):
    if name not in loaded:
        model, tok = create_model(name)
        state = torch.load(
            WEIGHTS / (name + ".pt"), map_location="cpu", weights_only=True
        )
        required = {k for k, p in model.named_parameters() if p.requires_grad}
        if required != set(state):
            raise ValueError("Unexpected checkpoint for " + name)
        model.load_state_dict(state, strict=name != "MT0")
        if name == "MT0" and use_bf16:
            model.bfloat16()
        loaded[name] = model.to(device).eval(), tok
    return loaded[name]


@torch.inference_mode()
def reply(name, questions):
    from data import clean

    questions = [clean(q) for q in questions]
    model, tok = load(name)
    if name == "MT0":
        batch = tok(
            questions,
            padding=True,
            truncation=True,
            max_length=INPUT,
            return_tensors="pt",
        ).to(device)
        ids = model.generate(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            max_new_tokens=OUTPUT,
            no_repeat_ngram_size=3,
        )
        return tok.batch_decode(ids, skip_special_tokens=True)
    xs = [torch.tensor(tok.encode(q)[: INPUT - 1] + [2]) for q in questions]
    x = nn.utils.rnn.pad_sequence(xs, batch_first=True).to(device)
    y = torch.ones(len(x), 1, dtype=torch.long, device=device)
    for step in range(OUTPUT):
        logits = model(x, y)[:, -1]
        logits[:, [0, 1, 3]] = -torch.inf
        y = torch.cat([y, logits.argmax(1, keepdim=True)], 1)
        if y.eq(2).any(1).all():
            break
    answers = []
    for row in y[:, 1:].tolist():
        if 2 in row:
            row = row[: row.index(2)]
        answers.append(tok.decode(row))
    return answers
