# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b (trained from `unsloth/gpt-oss-20b-BF16`)
- Best-use tracks: modal
- Team lead: @ankur110
- Branch of the public fork that holds the final code: work

## What changed and why

I fine-tuned gpt-oss-20b with Halo's online GRPO and LoRA to answer numeric questions about financial reports. Halo's online `accuracy`
reward compares the boxed answer with the gold answer as text, so it calls "39.33" wrong when the gold is 0.39339, and "92" wrong when
it is 92.0. I added `match: numeric` to that reward, in `halo/rewards/graders/verifiable.py`, with tests and docs: a value within 1 % is
right, and an option accepts a percent written either way. The default stays `exact`, so existing configs behave as before. The training
set keeps only the questions the base model gets right 1 to 7 times out of 8, because GRPO learns nothing from the rest.

## Result

Accuracy, mean of 3 seeds, temperature 1.0, at most 4,096 new tokens, 1x H200. Training seed 42.

| Benchmark | Questions | Base | Trained |
|---|---|---|---|
| **FinQA test** (headline) | 1,147 | 71.2 % | **76.3 %** |
| TAT-QA validation, arithmetic | 706 | 84.5 % | 89.5 % |
| FinQA validation, first scored after the model was final | 652 | 71.8 % | 75.4 % |
| FinQA test, without 123 questions that share text with the training set | 1,024 | 70.8 % | 75.9 % |
| TAT-QA validation, without 6 such questions | 700 | 84.5 % | 89.4 % |
| IFEval, to check that general instruction following held | 541 | 78.7 % | 80.6 % |

The 95 % interval of the headline gain is +4.0 to +6.2 points. The manifest also lists an earlier run of the first three rows.

To test the reward, I trained 40 steps with the original one and changed nothing else. Accuracy is about the same as with the new reward
(FinQA 73.4 % against 74.1 %, within noise), but FinQA answers are twice as long: 2,914 characters against 1,472.

## How to reproduce

```bash
python3 competition/finance/eval_finance.py --model Ankur110/gpt-oss-20b-finance-grpo-run2 --out-dir /tmp/halo-eval
```

One H200, about 15 minutes, in Halo's public image `vllm-0.32.0-1.3.0`. Use `--model unsloth/gpt-oss-20b-BF16` for the base model. The
training config, data code and launch scripts are in `competition/finance/`, described in its README.

## What it builds on

gpt-oss-20b (OpenAI, in Unsloth's BF16 conversion), FinQA, ConvFinQA, TAT-QA, IFEval and Google's checker, and the DAPO loss settings.
Versions are in `builds_on`.

## Limits

Part of the gain is cleaner answers, not better reasoning: on TAT-QA most of it is answers that now hold one plain number. Wrong signs
and wrong units did not improve much. TAT-QA training questions were in the training set, so it is not an unseen kind of question. The
IFEval difference is within noise. I trained with one seed only, and the reward comparison stops at step 40.

## Acknowledgment

- Rules read and accepted by: @ankur110, 2026-12-14
