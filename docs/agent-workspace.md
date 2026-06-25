# RL-Tuned Calibration for Short-Text OOD — kiro-cli evaluation workspace

This workspace configures **kiro-cli** to build and run the rigorous evaluation suite for
the paper on RL-based calibration of short-text generative models (entropy-aware RL +
distance-aware RL / DARL-XL) for OOD detection, on a single **8× A10G** (`ml.g5.48xlarge`)
node, using **Claude Opus 4.8**.

## What's here
```
maestro-eval/
├── AGENTS.md                         # always-on agent operating rules (markdown)
├── README.md                         # this file
└── .kiro/
    ├── steering/
    │   └── project.md                # always-on project context + reframing + bar for "ACL-rigorous"
    ├── agents/
    │   └── calibration-eval.json      # the custom agent (model: claude-opus-4.8)
    └── skills/                        # on-demand capabilities (progressive disclosure)
        ├── dataset-prep/SKILL.md
        ├── backbones-and-peft/SKILL.md
        ├── entropy-rl-calibration/SKILL.md
        ├── distance-rl-calibration/SKILL.md     # DARL-XL — not yet implemented; build from spec
        ├── ood-calibration-metrics/SKILL.md
        ├── experiment-orchestration/SKILL.md
        └── paper-artifacts/SKILL.md
```

> Note on file types: Kiro CLI **steering** and **skills** are markdown; **agents** are
> **JSON** (not markdown). So the "agent" is `calibration-eval.json`, and `AGENTS.md` is
> the always-included markdown directive file. Together they cover the agent behavior.

## One-time setup
1. Install/upgrade kiro-cli to **v2.5.0+** (required for Opus 4.8) and sign in.
2. Place this `.kiro/` folder and `AGENTS.md` at the **root of your experiment repo**
   (alongside your existing `bart_entropy_rl.py`, `rl_finetune_intent.py`, etc.).
3. Confirm the model id: open a chat and run `/model` — pick `claude-opus-4.8`
   (or `claude-opus-4.7` / `auto` if 4.8 isn't yet enabled for your tier). The agent JSON
   pins `claude-opus-4.8`; kiro falls back to the default with a warning if unavailable.
4. Make sure the box has the libs: `transformers, datasets, peft, trl, evaluate,
   scikit-learn, numpy, matplotlib, seaborn, accelerate, wandb`.

## Launch
```bash
# from the repo root, on the g5.48xlarge
kiro-cli --agent calibration-eval
```
or inside a session: `/agent swap` → `calibration-eval` (or press the `e` shortcut).

## Suggested first prompts
1. "Refactor my existing scripts into a clean package and confirm the BART entropy-RL
    path still runs as a 50-example smoke test on GPU 0."
2. "Implement the DARL-XL distance-aware calibrator from the distance-rl-calibration
    skill, plus the static Mahalanobis baseline, and smoke-test both."
3. "Add the full metrics suite (AUROC/AUPR/FPR95, ECE/Inf-ECE, AURC) from the
    ood-calibration-metrics skill and verify on the smoke run."
4. "Generalize the temperature head + embedding extraction to gpt2 and qwen2.5-0.5b."
5. "Add the four PEFT regimes."
6. "Show me the Tier-1 grid, the run count, and a wall-clock + credit estimate. Wait for
    my approval before launching."
7. After runs finish: "Aggregate results, build the main + PEFT LaTeX tables and the
    figures, and draft the evaluation section."

## Guardrails baked into the config
- One job per GPU; 8 concurrent; pinned via `CUDA_VISIBLE_DEVICES`.
- Smoke-test every new component before the sweep.
- ≥3 seeds, bootstrap CIs, Wilcoxon significance on main comparisons.
- Strong baselines (MSP, temp scaling, energy, MC-dropout, static Mahalanobis).
- Near-OOD and far-OOD evaluation.
- Never fabricate numbers; tables come only from real `results.json`.
- Confirm with you before any multi-hour / full-queue launch.

## The three paper changes this encodes
1. **Reframe** away from multi-task seq2seq *search* tasks → generic short-text
   OOD-calibration (drop spell-correction/tagging; short motivation, eval-heavy).
2. **Evaluation-heavy last ~2 pages** → multiple short-text datasets, encoder–decoder
   **and** small decoder-only models, full metric suite, seeds + significance.
3. **Fine-tuning ablation** → full FT vs LoRA vs prompt tuning vs prefix tuning applied to
   both proposed methods.
