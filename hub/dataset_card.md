---
license: apache-2.0
language: en
pretty_name: AWC router questions
task_categories:
- text-classification
size_categories:
- n<1K
tags:
- synthetic
- routing
configs:
- config_name: training
  default: true
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
- config_name: test
  data_files:
  - split: test
    path: test.jsonl
---

# AWC router questions

690 made-up customer questions for the fictional bike company Adventure Works Cycles (AWC), labelled with where an agent should send them. They were made for [awc-router-finetune](https://github.com/mohsadiq/awc-router-finetune), which compares five routers.

**All questions and labels come from AI. No person has checked them.**

| Split | Questions | Written by | Labels |
|---|---|---|---|
| `train` | 500, 100 per route | `qwen3:8b` | Chosen before each question was written, then reviewed by an AI assistant |
| `validation` | 90, 18 per route | `qwen3:8b` | The same |
| `test` | 100, 20 per route | An AI assistant | Written with the questions. A second AI agreed on 30 out of 30 |

```python
from datasets import load_dataset

training = load_dataset("itxmsh/awc-router-questions", "training")
test = load_dataset("itxmsh/awc-router-questions", "test")
```

## Fields

| Field | Meaning |
|---|---|
| `id` | Unique ID. It contains the route, so don't show it to a model or a labeller |
| `question` | The customer's message. Some have typos on purpose |
| `off_topic`, `wants_action`, `needs_database`, `needs_documents` | The four signals. If one of the first two is true, all the others are false |
| `route` | `sql`, `docs`, `hybrid`, `action` or `out_of_scope`, which follows from the signals |
| `group`, `template` | Training and validation only. Questions in one group came from related templates, and each group is in only one of the two splits |
| `tricky` | Test only. Why the question is hard, or empty |

The [labelling guide](https://github.com/mohsadiq/awc-router-finetune/blob/main/docs/labelling-guide.md) settles the unclear cases.

## How it was made

1. Code chose the route, topic, product, tone and length, and `qwen3:8b` wrote a question to fit. Many come in near-miss pairs, such as asking for a price and asking for a quote.
2. Questions too similar to a test question, one of the agent's own eval questions or each other were removed, by exact text and by `nomic-embed-text` similarity.
3. An AI assistant reviewed 675 candidates: 646 kept, 6 fixed and 23 removed. 18 of those were too close to the test set.

Product names come from Microsoft's AdventureWorks sample database.

## Limits

- Generated questions are cleaner and more alike than real ones, so scores on them may be too high.
- The test set was written by an assistant that knew the mistakes of the agent's current router, and leans towards them.
- The routes only make sense for an agent with a product database, a set of documents and three possible actions.
- If you train on this data, don't tune on `test`. It's small, and was used once for the published results.
