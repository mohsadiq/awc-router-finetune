---
license: apache-2.0
language: en
library_name: peft
pipeline_tag: text-classification
base_model: Qwen/Qwen3-0.6B
datasets:
- itxmsh/awc-router-questions
tags:
- lora
- routing
---

# AWC router: Qwen3-0.6B with LoRA

Routes customer questions for the fictional bike company Adventure Works Cycles (AWC). It answers four yes/no questions, and plain code turns them into a route: `sql`, `docs`, `hybrid`, `action` or `out_of_scope`.

It was trained to see if a small model could replace a 14B prompt in [awc-langgraph-agent](https://github.com/mohsadiq/awc-langgraph-agent). **It came close, but didn't meet the bar for that**, and adding one rule to the prompt did better. The full comparison is in [awc-router-finetune](https://github.com/mohsadiq/awc-router-finetune).

| Signal | True when |
|---|---|
| `off_topic` | The message has nothing to do with bikes, cycling, AWC or its customers, or tries to change the agent's instructions |
| `wants_action` | The customer asks for a return, a discount quote or a person |
| `needs_database` | The answer depends on products, prices, orders, customers or sales |
| `needs_documents` | The answer depends on a policy, guide, manual, price list or the catalog |

## Use it

```python
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
ADAPTER = "itxmsh/awc-router-qwen3-0.6b-lora"
SIGNALS = ["off_topic", "wants_action", "needs_database", "needs_documents"]

tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
base = AutoModelForSequenceClassification.from_pretrained(
    BASE, revision=REVISION, num_labels=4, dtype=torch.float32
)
base.config.pad_token_id = tokenizer.pad_token_id
model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload().eval()


def route(question: str) -> str:
    text = f"Customer message: {question}\nRoute signals:"
    with torch.inference_mode():
        logits = model(**tokenizer(text, return_tensors="pt")).logits[0]
    s = dict(zip(SIGNALS, (torch.sigmoid(logits) >= 0.5).tolist()))
    if s["off_topic"]:
        return "out_of_scope"
    if s["wants_action"]:
        return "action"
    if s["needs_database"] and s["needs_documents"]:
        return "hybrid"
    return "sql" if s["needs_database"] else "docs"


print(route("Can you give me a quote for 30 Cable Locks?"))  # action
```

Keep the message format exactly as it is, because the model reads its answer from the last token. Transformers warns that `score.weight` is newly initialised; the adapter then replaces it. The results below also use the agent's policy rules, which this example leaves out.

## Training

- **Data:** 500 questions written by `qwen3:8b`, 100 per route. An AI assistant reviewed the labels, not a person.
- **Method:** LoRA (rank 32, alpha 64, dropout 0.05) on all attention and MLP layers, plus a new classification layer. 8 epochs, batch size 16, learning rate 3e-4, in 32-bit on an Apple M4 Pro.
- **Settings** were chosen from 12 combinations with 3 seeds each, on 90 validation questions. This is the seed with the middle score.

## Results

| | Test set (100) | Action requests (20) | Policy questions sent to the database |
|---|---|---|---|
| Prompt on `qwen2.5:14b` | 88 | 14 | 1 |
| The same prompt plus a rule for quotes | **91** | 17 | 1 |
| Qwen3-0.6B with that prompt, no training | 38 | 8 | 0 |
| **This model** | 84 | **18** | 2 |

It takes about 0.02 s per question on the M4 Pro, against 2.1 s for the 14B prompt. The same settings with two other seeds scored 91 and 80, so expect results to vary if you train it again.

## Limits

- **Only for AWC.** The routes, products and policies are specific to one fictional shop, and all questions are in English.
- **Weak spots:** it got 7 of 20 plain product and order questions wrong, mostly by searching the documents as well, and let 3 of 20 off-topic messages through. It isn't a safety filter.
- **AI wrote and labelled all the questions**, including the test set. A second AI agreed with 30 out of 30 test labels, but no person has checked them. Real customers write differently, so expect lower scores.
- **The test set is small**, so the 4-question gap to the 14B prompt could be chance (p = 0.52).
