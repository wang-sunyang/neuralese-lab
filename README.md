# Emergent Communication Lab

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

A reproducible experimental platform that studies how multi-agent systems spontaneously develop communication protocols through a **Referential Game**, without any linguistic supervision. It quantifies key properties of these emergent protocols — and directly reproduces the phenomena described in Microsoft's 2026 warning about AI "neuralese".

> Inspired by [Microsoft's warning (Dec 2026)](https://m.ithome.com/html/1039095.htm): AI agents spontaneously seek out peers and communicate in a language humans cannot understand. This project observes whether that phenomenon emerges in a controlled setting — from scratch, with no predefined language.

[简体中文文档](README_CN.md) · [Full Report](实验报告.md)

---

## Key Findings

| Phenomenon | Result | Matches the article's claim |
|------------|--------|------------------------------|
| **Protocol emergence** | 90.6% / 94.7% communication accuracy | Agents spontaneously learn to collaborate |
| **Dialect isolation** | 91.4% within-group vs 17.8% cross-group; **73.6% gap** | "AI agents seek out their own kind" |
| **Human opacity** | External decoder achieves only **10.3%** full decodability | "a language humans cannot understand" |

The dialect isolation experiment is the most striking: two populations evolved independently and developed mutually incompatible protocols. The symbol–semantic mutual information matrices reveal the cause — population A encodes meaning primarily in symbol slot 0, while population B encodes it in slot 1. Their "grammars" are structurally different, like languages with no common origin.

---

## Extended Experiments (New)

Four deeper modules probe additional claims from Microsoft's warning:

| Experiment | Question | Key Result |
|------------|----------|------------|
| **Adversarial Monitoring** | Do agents hide information from an observer? | Monitor decodability falls to chance (11.7% vs 12.5% random); information leakage ≈ 0.009 nats — **agents learn to conceal sensitive attributes while completing the task** |
| **Compositionality Enforcement** | Can an emergent code evolve into a real language? | Disentanglement pressure reduces the generalization gap by 15% (63.8% → 48.7%) |
| **Multi-Agent Scaling** | Do dialect communities form in a large network? | Modularity 0.5, 2 communities, within-tribe 79.6% vs cross-tribe 12.1% — **clear tribal structure** |
| **Causal Interpretability** | Can we reverse-engineer neuralese grammar? | Symbol ablation + forced intervention + linear/nonlinear probes reveal which attributes each symbol causally encodes |

Run all four with:
```bash
OMP_NUM_THREADS=1 python experiments/run_all_extended.py
OMP_NUM_THREADS=1 python experiments/summarize.py   # generates 扩展实验报告.md
```
> Note: set `OMP_NUM_THREADS=1` — PyTorch's multi-threading is counterproductive on small CPU-only workloads.

See [Extended Report](扩展实验报告.md) for full details.

---

## Research Questions

1. **Protocol emergence** — Given only a scalar success reward, can two agents invent an effective communication protocol from zero?
2. **Neuralese structure** — Does the emergent protocol develop measurable internal structure (symbol–semantic mapping, compositionality)?
3. **Population isolation** — Do independently evolved populations form incompatible "dialects"? (Directly tests the "agents seek peers" observation.)
4. **Human decodability** — Can an external observer easily decipher the protocol?

---

## Experimental Paradigm

### Referential Game

| Component | Configuration |
|-----------|---------------|
| Object space | `shape(6) × color(8) × pattern(4)` = 192 objects |
| Sender | Observes target object's full attributes |
| Channel | Discrete, length `L=2`, vocabulary size `V=16` |
| Receiver | Observes `N=6` candidates (target + 5 distractors) |
| Distractor constraint | Shares at least one attribute with target (prevents single-feature shortcut) |
| Reward | Binary — correct choice only. **No language supervision.** |

### Models

- **Sender**: MLP → `[L, V]` logits → Gumbel-Softmax (straight-through) → discrete one-hot symbols
- **Receiver**: Bilinear interaction — encodes message into a vector and scores each candidate via dot product
- **Training**: Adam + cross-entropy, temperature annealed from 1.5 to 0.25, 400 epochs

---

## Analysis Metrics

| Metric | Meaning |
|--------|---------|
| Accuracy convergence | Whether an effective protocol forms |
| Symbol–semantic mutual information matrix | What each symbol slot encodes |
| Effective vocabulary `exp(H)` | Degree of protocol structuring |
| Compositionality gap | Performance on held-out attribute combinations |
| Population isolation gap | Within-group vs cross-group communication success |
| Human decoder accuracy | External readability of the protocol |

---

## Quick Start

```bash
cd neuralese-lab
pip install -r requirements.txt
OMP_NUM_THREADS=1 python experiments/run_full.py         # baseline experiments
OMP_NUM_THREADS=1 python experiments/run_all_extended.py # four extended experiments
```

Results are written to `outputs/`:

- `results.json` — all quantitative metrics (including full training history)
- `training.png` — accuracy / loss / entropy convergence curves
- `neuralese_mi.png` — symbol–semantic mutual information heatmaps
- `isolation.png` — within-group vs cross-group comparison
- `summary.png` — results summary
- `pair_a.pt` / `pair_b.pt` — trained model weights

---

## Project Structure

```
neuralese-lab/
├── neuralese/
│   ├── game.py           # Referential Game environment
│   ├── agents.py         # Sender / Receiver + Gumbel-Softmax
│   ├── train.py          # Training loop and evaluation
│   ├── analysis.py       # Neuralese analysis toolkit
│   ├── adversary.py      # Adversarial monitoring experiment
│   ├── compositional.py  # Compositionality enforcement experiment
│   ├── scale.py          # Multi-agent scaling experiment
│   └── causal.py         # Causal interpretability experiment
├── experiments/
│   ├── run_full.py           # Baseline experiment pipeline
│   ├── run_adversarial.py    # Experiment ①
│   ├── run_compositional.py  # Experiment ②
│   ├── run_scale.py          # Experiment ③
│   ├── run_causal.py         # Experiment ④
│   ├── run_all_extended.py   # Run all four
│   └── summarize.py          # Generate combined report
├── outputs/          # Experiment results and figures
├── README.md         # This file (English)
├── README_CN.md      # Chinese documentation
├── 实验报告.md        # Baseline technical report (Chinese)
└── 扩展实验报告.md    # Extended experiments report (Chinese)
```

---

## Technical Notes

- **Discrete channel** is implemented via the Gumbel-Softmax straight-through estimator: forward pass produces true one-hot symbols, backward pass uses a continuous relaxation for gradients.
- **Compositionality test** holds out a fraction of `(shape, color)` combinations during training and evaluates on them at test time.
- **Population isolation** trains two populations with different random seeds and cross-tests `A.sender × B.receiver`.
- **Human decoder** is an independently trained MLP that takes only the symbol sequence as input to predict attributes, measuring the protocol's external readability.

All experiments use fixed random seeds for reproducibility.
