"""Router D: Qwen3-0.6B fine-tuned with LoRA to answer the four yes/no signals.

A classification layer replaces text generation, so one pass gives a score for each signal.
Needs the `train` packages: `uv sync --group train`.
"""

import gc
import random
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from awc_router_finetune.agent_code import RouteSignals
from awc_router_finetune.dataset import SIGNALS
from awc_router_finetune.tuning import Settings, to_signals

BASE_MODEL = "Qwen/Qwen3-0.6B"
BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
# The last token is the one the classification layer reads, so end with the same words every time.
TEMPLATE = "Customer message: {question}\nRoute signals:"
MAX_TOKENS = 256


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, padding_side="right")


def load_base_model():
    return AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        num_labels=len(SIGNALS),
        id2label=dict(enumerate(SIGNALS)),
        label2id={signal: n for n, signal in enumerate(SIGNALS)},
        problem_type="multi_label_classification",
        dtype=torch.float32,
    )


def encode(tokenizer, questions: list[str], device: str):
    texts = [TEMPLATE.format(question=question) for question in questions]
    # Cutting off the end would remove the token the classification layer reads.
    batch = tokenizer(texts, padding=True, return_tensors="pt")
    if batch["input_ids"].shape[1] > MAX_TOKENS:
        raise ValueError(f"A question is longer than {MAX_TOKENS} tokens")
    return batch.to(device)


@torch.inference_mode()
def predict_scores(model, tokenizer, questions: list[str]) -> list[list[float]]:
    """A score from 0 to 1 for each signal of each question."""
    model.eval()
    scores = []
    for start in range(0, len(questions), 32):
        batch = encode(tokenizer, questions[start : start + 32], model.device)
        scores += torch.sigmoid(model(**batch).logits.float()).tolist()
    return scores


def train(
    rows: list[dict],
    settings: Settings,
    after_epoch: Callable[[int, float, PeftModel, object], None] = lambda *_: None,
):
    """Returns the model and tokenizer. `after_epoch` gets the epoch, its mean loss and both."""
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    device = best_device()
    tokenizer = load_tokenizer()
    base = load_base_model()
    base.config.pad_token_id = tokenizer.pad_token_id
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=settings.rank,
        lora_alpha=2 * settings.rank,
        lora_dropout=settings.dropout,
        target_modules=[f"{name}_proj" for name in ("q", "k", "v", "o", "gate", "up", "down")],
    )
    model = get_peft_model(base, lora).to(device)

    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        weights, lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    steps = settings.epochs * -(-len(rows) // settings.batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, int(settings.warmup * steps), steps)
    order = list(rows)
    for epoch in range(1, settings.epochs + 1):
        model.train()
        random.shuffle(order)
        total = 0.0
        for start in range(0, len(order), settings.batch_size):
            group = order[start : start + settings.batch_size]
            labels = torch.tensor(
                [[float(row[s]) for s in SIGNALS] for row in group], device=device
            )
            batch = encode(tokenizer, [row["question"] for row in group], device)
            loss = model(**batch, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            total += loss.item() * len(group)
        after_epoch(epoch, total / len(rows), model, tokenizer)
    return model, tokenizer


def environment() -> dict:
    return {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "device": best_device(),
        **{package: version(package) for package in ("torch", "transformers", "peft")},
    }


def free_memory() -> None:
    gc.collect()
    if best_device() == "mps":
        torch.mps.empty_cache()


class FineTunedRouter:
    models = ()

    def __init__(self, adapter: Path, cutoff: float = 0.5):
        self.tokenizer = load_tokenizer()
        base = load_base_model()
        base.config.pad_token_id = self.tokenizer.pad_token_id
        # Merging adds the LoRA weights to the base model, so it runs as fast as the original.
        model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
        self.model = model.to(best_device())
        weights = [
            Path(hf_hub_download(BASE_MODEL, "model.safetensors", revision=BASE_REVISION)),
            adapter / "adapter_model.safetensors",
        ]
        self.size_bytes = sum(file.stat().st_size for file in weights)
        self.details = environment() | {"adapter": adapter.name, "cutoff": cutoff}
        self.cutoff = cutoff

    def signals(self, question: str) -> RouteSignals:
        [scores] = predict_scores(self.model, self.tokenizer, [question])
        return to_signals(scores, self.cutoff)
