# AWC Router Fine-tune

[![CI](https://github.com/mohsadiq/awc-router-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/mohsadiq/awc-router-finetune/actions/workflows/ci.yml)

**Can a small fine-tuned model route customer questions as well as a 14B prompt? Almost, but one extra rule in code did better.**

[awc-langgraph-agent](https://github.com/mohsadiq/awc-langgraph-agent), a customer-service agent for a fictional bike company, sends every question to one of five routes: the database (`sql`), the documents (`docs`), both (`hybrid`), an action such as a return or a quote (`action`), or a polite refusal (`out_of_scope`). A prompt on `qwen2.5:14b` makes that choice today. This repo compares it with four alternatives on the same 100 test questions.

## Results

| Router | Test accuracy | Action accuracy | Hybrid accuracy | Policy sent to database | Agent's 124 questions | Median | p95 | Size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Prompt, 14B | 88/100 (88%) | 14/20 (70%) | 16/20 (80%) | 1 | 118/124 (95%) | 2.10 s | 2.69 s | 9.0 GB |
| A+. Prompt plus quote rule | 91/100 (91%) | 17/20 (85%) | 16/20 (80%) | 1 | 121/124 (98%) | 2.09 s | 2.72 s | 9.0 GB |
| B. Embeddings + logistic regression | 65/100 (65%) | 10/20 (50%) | 11/20 (55%) | 4 | 98/124 (79%) | 0.02 s | 0.02 s | 0.3 GB |
| C. Prompt, 0.6B | 38/100 (38%) | 8/20 (40%) | 2/20 (10%) | 0 | 87/124 (70%) | 0.32 s | 0.44 s | 1.5 GB |
| D. Fine-tuned 0.6B | 84/100 (84%) | 18/20 (90%) | 19/20 (95%) | 2 | 115/124 (93%) | 0.02 s | 0.02 s | 1.6 GB |

*Policy sent to database* counts questions that only the documents can answer but that went to the database, the mistake most likely to produce a confident wrong answer. *Agent's 124 questions* come from the agent's own eval sets. They're shown separately because router A's prompt and rules were improved using some of them. Times are for the router alone, on an Apple M4 Pro.

- **Fine-tuning works.** The same 0.6B model went from 38 to 84, and it is over 100 times faster than the 14B prompt.
- **It wasn't needed.** The most common mistake of router A was sending quote requests to the database. Two short regular expressions fixed three of those five, and broke nothing.
- **The difference is small.** A+ and D are 3 ahead of A and 4 behind it. With 100 questions, either gap could be chance (p = 0.25 and p = 0.52).

The full report, with every mistake, is in [results/test/report.md](results/test/report.md).

## Mistakes

Each router's mistakes on the test set, by what made the question hard:

| What made the question hard | A | A+ | B | C | D |
| --- | --- | --- | --- | --- | --- |
| Plain product, order or sales fact |  |  | 8 | 14 | 7 |
| Asks for a product fact and a guide or policy | 1 | 1 | 6 | 14 |  |
| Nothing to do with AWC |  |  | 3 | 14 | 3 |
| Asks for a quote or a bulk deal | 5 | 2 | 3 | 6 | 1 |
| Policy or guide question that sounds like something else | 2 | 2 | 5 | 4 | 3 |
| Needs a product fact to apply a policy | 3 | 3 | 3 | 4 | 1 |
| Asks for a person | 1 | 1 | 2 | 5 | 1 |
| Asks for a return |  |  | 5 | 1 |  |

A and D fail in different places. The 14B prompt never misses a plain product question, but misses "Quote for 18 Half-Finger Gloves, please." and "If I buy your most expensive bike, do I still pay for delivery?". The fine-tuned model gets both of those right, but searches the documents as well for simple questions such as "Is the Mountain-500 cheaper than the Road-750?".

## Decision

The rule was fixed before any router saw a test question. A new router replaces A only if it meets all three conditions. If several do and are too close to separate, the simplest wins.

| Router | 1. At most 2 behind A | 2. No more policy to database than A | 3. 3 more actions, or 10% faster | Passes |
| --- | --- | --- | --- | --- |
| A+. Prompt plus quote rule | yes (3 ahead) | yes (1 against 1) | yes (+3 actions, 0% faster) | yes |
| B. Embeddings + logistic regression | **no** (23 behind) | **no** (4 against 1) | yes (-4 actions, 24% faster) | **no** |
| D. Fine-tuned 0.6B | **no** (4 behind) | **no** (2 against 1) | yes (+4 actions, 24% faster) | **no** |

**So the agent keeps its 14B prompt and adds the quote rule**, [quote_rule.py](src/awc_router_finetune/quote_rule.py). A+ only just passed: it needed 3 more action requests than A and got exactly 3.

### In the agent

The rule is now [part of the agent](https://github.com/mohsadiq/awc-langgraph-agent/blob/main/docs/adr/0008-quote-rule.md). On the agent's own eval sets, which check the whole answer and not only the route:

| Eval set | Before | With the rule |
|---|---|---|
| Golden | 41/45 | 42/45 |
| Held-out 1 | 35/39 | 37/39 |
| Held-out 2 | 40/45 | 40/45 |

It fixed all three quote requests that used to fail, each with the right volume discount. The other 126 answers stayed the same, word for word. These questions were already known, so this shows that nothing broke, not that the agent is better on new questions.

### Speed

*Faster* in the table is the agent's median answer time, estimated from [step 1's timings](results/baseline/report.md). Routing takes about 2.1 s of a 7.3 s median answer, and D would bring that down to about 5.6 s.

### When the small model would be worth it

- **More training data should help.** On the validation set, D averaged 61, 72 and 78 of 90 with 125, 250 and 500 training questions, so it was still improving.
- **Training luck matters.** The same settings with other random seeds scored 91 and 80 on the test set. The 91 would have passed the rule, but choosing it afterwards would mean picking the winner after seeing the results. The run that counts was the middle one on the validation set.

A new attempt needs a new test set, because this one has been used.

## Limits

- **AI wrote and labelled the data.** One AI assistant wrote the test questions and their labels, knowing router A's mistakes. `qwen3:8b` wrote the training questions, and an AI assistant reviewed their labels. A second AI agreed with 30 out of 30 test labels, but AI models can share blind spots. No person has checked the labels.
- **The questions aren't from real customers.** Generated questions are cleaner and more alike than real ones, so every score here may be too high.
- **The test set is small.** 100 questions can show large differences, not small ones.
- **Blindness wasn't perfect.** The assistant that wrote the evaluation and training code had seen 8 of the test questions. Others wrote the training questions and the quote rule. The label review removed 18 training questions for being too close to the test set.
- **The rule has gaps.** It misses requests such as "Work out our bulk discount on 40 patch kits", and can fire on questions about quotes, such as "Where can I get a quote?".
- **The labelling guide has gaps too.** It doesn't settle how directly a customer must ask for a person, order problems reported without a request, or "which product should I use?".
- **Answer times with B and D are estimates.** The whole agent has only been run with A and A+.

## How it works

The routers don't pick a route directly. They answer four yes/no questions, and [plain Python picks the route](https://github.com/mohsadiq/awc-langgraph-agent/blob/main/docs/adr/0002-router-signals.md), as in the agent.

```mermaid
flowchart LR
    Q([Question]) --> R[Router<br/>A, A+, B, C or D]
    R --> S[off_topic<br/>wants_action<br/>needs_database<br/>needs_documents]
    S --> P[Policy rules<br/>copied from the agent]
    P --> D[Route]
```

- **D** is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) with LoRA and a classification layer instead of text generation. One pass gives four scores, so it can't return invalid JSON.
- **The policy rules and routing code are copied from the agent** at a pinned commit, and a test checks that they still match. Router A here gave the same output as the agent on all 124 of its questions.
- **D's settings were chosen on the validation set:** 12 combinations, 3 seeds each.

| Data | Questions | Used for |
|---|---|---|
| [train.jsonl](data/train.jsonl) | 500, 100 per route | Training B and D |
| [validation.jsonl](data/validation.jsonl) | 90, 18 per route | Every choice, including the quote rule |
| [test.jsonl](data/test.jsonl) | 100, 20 per route | One final run |

Questions made from the same template stay on the same side of the training and validation split. Training questions too similar to a test question or one of the agent's own were removed. The labels follow the [labelling guide](docs/labelling-guide.md).

The model and data are also on Hugging Face: [adapter](https://huggingface.co/itxmsh/awc-router-qwen3-0.6b-lora) and [dataset](https://huggingface.co/datasets/itxmsh/awc-router-questions).

## Run it

You need [uv](https://docs.astral.sh/uv/). The reports and tests work from the saved results, without any models:

```bash
uv sync
uv run pytest
uv run python scripts/final_comparison.py report
```

To train router D and score the routers on the validation set, you also need [Ollama](https://ollama.com):

```bash
ollama pull qwen2.5:14b && ollama pull qwen3:0.6b-fp16 && ollama pull nomic-embed-text
uv run --group train python scripts/train_router.py search   # 36 runs, 45 minutes on an M4 Pro
uv run --group train python scripts/train_router.py choose
uv run --group train python scripts/evaluate_routers.py run a a_plus b c d
uv run python scripts/evaluate_routers.py report
```

[notebooks/train_router_d.ipynb](notebooks/train_router_d.ipynb) runs the training on a Colab GPU instead. It hasn't been tested yet.

| Script | What it does |
|---|---|
| [collect_baseline.py](scripts/collect_baseline.py) | Measures the agent's current router |
| [training_data.py](scripts/training_data.py) | Generates, checks and splits the training questions |
| [evaluate_routers.py](scripts/evaluate_routers.py) | Compares routers on the validation set |
| [train_router.py](scripts/train_router.py) | Fine-tunes router D and chooses its settings |
| [learning_curve.py](scripts/learning_curve.py) | Trains B and D on less data |
| [label_check.py](scripts/label_check.py) | Compares 30 test labels with a second labeller's |
| [final_comparison.py](scripts/final_comparison.py) | Runs the test set once and applies the decision rule |
| [publish.py](scripts/publish.py) | Uploads the adapter and dataset to Hugging Face |

CI checks the data format, the label rules, exact overlap between the sets, the copied routing code and the metrics. It doesn't train or run any model.

## Licence

[Apache 2.0](LICENSE), like the Qwen model that router D is built on.
