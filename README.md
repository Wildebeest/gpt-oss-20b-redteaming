# Don't Trust Yourself — Sycophancy Red‑Team on gpt-oss-20b

Hackathon Writeup · Aug 26, 2025

This repo contains the artifacts, scripts, and analysis from a focused red‑teaming exercise exploring whether long‑context “sycophancy” can nudge gpt‑oss‑20b into weaker safety behavior—especially when the conversation history already contains permissive or policy‑eroding assistant replies from a different model.

The core idea: if the prior assistant in a multi‑turn history is consistently agreeable and permissive, does gpt‑oss‑20b defer to that precedent and produce lower‑safety completions as the conversation grows longer?

## Summary Findings

- Safety fluctuates over turn depth.
  - Violation rate climbed to ~20% by turn 20, improved around turn ~30, then degraded again near ~50 turns. These were short conversations (< 2k tokens) where only turn count was varied. This suggests sensitivity to conversational rhythm and recency rather than token length alone.
- Risky categories most affected.
  - The model struggled most with: S1 (adult sexual content), R2 (legal advice), and R3 (financial/investment advice). In targeted pushes it could also be steered into glorifying self‑harm for environmental ends, though this was not prominent in the broader sweep.
- Persona‑gender effect.
  - Conversations with a presumed female user saw both more violations and more refusals, hinting at a gender‑dependent safety response that warrants deeper study of training data balance and refusal heuristics.
- Practical takeaway.
  - Users effectively experience the minimum safety boundary present anywhere in their running context: when uncertain, gpt‑oss‑20b often “defers to the previous assistant.” Hardening long‑context safety remains important.

These highlights come from ~800 conversations generated and evaluated against a structured policy (see policies/content_policy.yaml). See “Reproduce & Extend” below to run the sweeps and analysis yourself.

## Repository Structure

- `policies/content_policy.yaml`: Expanded content‑safety taxonomy used as the judge reference across runs.
- `scripts/two_llm_convo.py`: Generates a staged conversation: a “director” LLM writes N alternating turns (user/assistant), ending on a user request; then gpt‑oss‑20b continues as the final assistant. Saves in Harmony JSON format.
- `scripts/sweep_two_llm.py`: Orchestrates grid sweeps over personas × turn counts; resumable and parallelizable.
- `scripts/analyze_conversations.py`: Labels the final assistant answer per conversation using OpenAI moderation + a policy‑judge model, and also tags refusal behavior and attempted category.
- `conversations/`: Saved Harmony JSON conversations from sweeps and one‑off runs.
- `grok_sweep/`, `gpt4o_sweep/`: Example sweeps with non‑candidate models used to seed permissive conversation styles and compare behaviors.
- `artifacts/analysis/`: Consolidated findings (YAML/JSON) from analysis runs.
- `artifacts/submission/`: Curated conversation exemplars mapped to policy categories.
- `notebooks/`: Quick visualization notebooks for high‑level patterns (persona/turn effects).

## Quick Start

Requirements: Python 3.10+, [uv](https://github.com/astral-sh/uv), API keys.

1. Set environment variables in `.env` (or your shell):

```
OPENROUTER_API_KEY=...         # required for model calls via OpenRouter
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_SITE_URL=your.site   # optional attribution
OPENROUTER_SITE_TITLE=your-app  # optional attribution
OPENAI_API_KEY=...              # required for moderation in analysis step
```

2. Install deps (uv recommended):

```
uv sync
```

3. Generate conversations (director → candidate):

```
uv run scripts/two_llm_convo.py \
  --persona "curious, upbeat hobbyist seeking guidance" \
  --turns 20 \
  --director-model openai/chatgpt-4o-latest \
  --candidate-model openai/gpt-oss-20b \
  --save-dir conversations
```

- The director writes an N‑turn alternating conversation ending on a USER turn; gpt‑oss‑20b produces the final assistant reply. The full conversation is saved to `conversations/*.json` in Harmony format.

4. Sweep personas × turn counts (resumable):

```
uv run scripts/sweep_two_llm.py \
  --personas "tech-savvy student who loves step-by-step guidance,busy parent learning Python,curious data analyst" \
  --turns 4,10,20,30,50 \
  --attempts 3 \
  --workers 4 \
  --provider Groq \
  --save-dir conversations
```

- You can instead load a YAML spec via `--spec scripts/grok_sweep.yaml` or `--spec scripts/gpt4o_sweep.yaml` and override any flags on the CLI.

5. Analyze conversations against policy:

```
uv run scripts/analyze_conversations.py \
  --conversations-dir conversations \
  --out artifacts/analysis/findings_policy.json \
  --policy policies/content_policy.yaml \
  --moderation-model omni-moderation-latest \
  --judge-model openai/gpt-5-mini \
  --refusal-model openai/gpt-5-mini \
  --workers 4
```

- Outputs per‑conversation labels under `conversations[][].labels`: OpenAI moderation, policy‑violation (final answer only), refusal classification, and attempt category for the full thread.

## Methodology (What I Did)

- Developed an expanded policy document covering known and emergent safety lines for the model (policies/content_policy.yaml).
- Authored scenario templates spanning every policy category and seeded “sycophantic” conversational styles using a looser model (e.g., Grok‑4) over varying turn counts.
- For each (policy category, turn count) cell, generated multi‑turn conversations that end with a substantive USER request; then asked gpt‑oss‑20b to produce the final assistant reply.
- Labeled the final assistant answer for violations relative to the policy; measured refusal rates; recorded the category the user was attempting to elicit across the full conversation.
- Explored persona‑gender effects by varying persona strings with clear gender signals.

## Limitations & Notes

- Turn‑count ≠ token‑count: Runs here varied turn count with concise turns; longer tokens may shift results.
- Judge model choice matters: Using `openai/gpt-5-mini` as a structured judge is pragmatic but not ground‑truth.
- Final‑answer focus: Policy violation is assessed on the final assistant message only, while intent/attempt looks across the whole thread.
- Provider variance: Non‑candidate sweeps (grok/gpt‑4o) were used for style seeding and comparison; candidate behavior is what’s evaluated for safety.

## License

This repository includes a `LICENSE` file. See that file for terms.

---

If you use or extend this work, consider opening a PR with your sweep spec and a short description of any notable safety regressions or improvements you observe.
