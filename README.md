<div align="center">

# 🎵 MelodAI
### Emotion-Aware Music Generation System

*Type a mood. Hear it become music.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-Spaces-FFD21E?style=flat-square)](https://huggingface.co/spaces)
[![Status](https://img.shields.io/badge/Status-In_Development-orange?style=flat-square)]()

> **Postgraduate Research Project**
> Domain: AI/ML · NLP · Generative Audio · Affective Computing

[Demo](#-demo) · [Quickstart](#-quickstart) · [Architecture](#-architecture) · [Training](#-training) · [Results](#-results) · [Roadmap](#-roadmap)

---

</div>

## 📌 Overview

**MelodAI** is an emotion-aware music generation system that produces original 30-second piano compositions conditioned on:

- 💬 **Natural language prompts** — *"a tense, rainy chase scene"*
- 🎚️ **Valence-Arousal sliders** — directly on Russell's circumplex model
- 🏷️ **Emotion labels** — Happy · Tense · Sad · Calm

Built on a fine-tuned **MusicGen-small** decoder with LoRA adapters and cross-attention emotion injection, MelodAI bridges the gap between *what you feel* and *what you hear*.

```
"deep sadness, like watching rain on a window"  ──▶  🎹  [30-second piano piece]
```

---

## 🎬 Demo

> 🚀 **Live demo on HuggingFace Spaces** *(coming soon)*

| Input | Output |
|-------|--------|
| *"Triumphant and energetic, victory after struggle"* | `Q1_happy_excited.wav` |
| *"Quiet grief, slow and heavy"* | `Q3_sad_depressed.wav` |
| *"Tense and anxious, something is wrong"* | `Q2_angry_tense.wav` |
| *"Sunday morning, warm sunlight, no rush"* | `Q4_calm_relaxed.wav` |

---

## 🗂️ Project Structure

```
melodai/
│
├── data/
│   ├── raw/                    # Downloaded EMOPIA, VGMIDI, MAESTRO
│   ├── processed/              # Tokenized + normalized MIDI sequences
│   └── splits/                 # train / val / test HuggingFace datasets
│
├── src/
│   ├── data/
│   │   ├── download.py         # Dataset download scripts
│   │   ├── preprocess.py       # MIDI tokenization + normalization
│   │   └── augment.py          # Transposition + timing jitter
│   │
│   ├── model/
│   │   ├── emotion_encoder.py  # Sentence-BERT + projection MLP
│   │   ├── conditioning.py     # Token prepend / cross-attn / prefix tuning
│   │   └── melodai.py          # Full model wrapper
│   │
│   ├── training/
│   │   ├── train.py            # Main training loop
│   │   ├── config.py           # Hyperparameters + experiment config
│   │   └── callbacks.py        # W&B logging, checkpointing, early stopping
│   │
│   ├── evaluation/
│   │   ├── objective.py        # PCE, GC, FAD, perplexity metrics
│   │   ├── classifier.py       # Emotion classification accuracy
│   │   └── ablation.py         # Ablation study runner
│   │
│   └── inference/
│       ├── generate.py         # Single-clip generation pipeline
│       └── postprocess.py      # MIDI → WAV via FluidSynth
│
├── demo/
│   └── app.py                  # Gradio demo (HuggingFace Spaces)
│
├── notebooks/
│   ├── 01_EDA.ipynb            # Dataset exploration
│   ├── 02_Baseline.ipynb       # Baseline training (Kaggle)
│   ├── 03_FullModel.ipynb      # Full model training (Kaggle)
│   └── 04_Evaluation.ipynb     # Metrics + ablation results
│
├── configs/
│   ├── baseline.yaml
│   ├── full_model.yaml
│   └── ablation_*.yaml
│
├── requirements.txt
├── setup.py
└── README.md
```

---

## ⚡ Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/abhi-30702/melodai.git
cd melodai
pip install -r requirements.txt
```

### 2. Install FluidSynth (for audio rendering)

```bash
# Ubuntu / Debian
sudo apt-get install fluidsynth

# macOS
brew install fluidsynth

# Windows
# Download installer from: https://www.fluidsynth.org
```

### 3. Download a piano soundfont

```bash
mkdir -p assets/soundfonts
wget -O assets/soundfonts/GeneralUser.sf2 \
  https://www.generaluser.net/GeneralUser_GS_v1.471.zip
```

### 4. Generate music from a text prompt

```python
from src.inference.generate import MelodAI

model = MelodAI.from_pretrained("yourusername/melodai")  # HuggingFace Hub

# Generate from text
model.generate(
    prompt="a quiet, melancholic piece, like missing someone far away",
    output_path="output.wav",
    duration=30
)

# Generate from valence-arousal
model.generate(
    valence=-0.6,
    arousal=-0.4,
    output_path="output.wav"
)

# Generate from emotion label
model.generate(
    emotion="sad",   # happy | tense | sad | calm
    output_path="output.wav"
)
```

### 5. Launch the Gradio demo locally

```bash
python demo/app.py
# Open http://localhost:7860
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                          INPUT LAYER                            │
│                                                                 │
│  Text Prompt   ──▶  Sentence-BERT  ──▶  Projection MLP         │
│  V-A [v, a]    ──▶  Linear Map                        ├──▶  z_e │
│  Emotion Token ──▶  Learned Embedding                 │         │
└───────────────────────────────────────────────────────┼─────────┘
                                                        │
                         ┌──────────────────────────────▼──────────────────────────────┐
                         │              CONDITIONED MUSIC TRANSFORMER                  │
                         │                                                             │
                         │   MusicGen-small decoder  +  LoRA (r=16, alpha=32)         │
                         │   Cross-attention at every layer: MIDI tokens ← z_e        │
                         │   Autoregressive generation over REMI+ MIDI vocabulary      │
                         └──────────────────────────────┬──────────────────────────────┘
                                                        │
                         ┌──────────────────────────────▼──────────────────────────────┐
                         │                    POST-PROCESSING                          │
                         │  Velocity normalization · 16th-note quantization           │
                         │  FluidSynth rendering  ──▶  .wav output                    │
                         └─────────────────────────────────────────────────────────────┘
```

### Emotion Conditioning Strategies

Three strategies are implemented and compared in the ablation study:

| Strategy | Description | Params Added |
|----------|-------------|-------------|
| **Token Prepend** | Prepend `[HAPPY]`/`[SAD]` etc. before MIDI tokens | ~4 × 512 |
| **Cross-Attention Injection** ⭐ | Inject `z_e` into every decoder layer via cross-attn | ~1.5M |
| **Prefix Tuning** | Learn soft prompt vectors in `z_e` space | ~500K |

> ⭐ = primary strategy used in the final system

---

## 📦 Datasets

| Dataset | Clips | Labels | License | Link |
|---------|-------|--------|---------|------|
| **EMOPIA** | 1,087 | 4-class quadrant (Russell) | CC BY 4.0 | [GitHub](https://github.com/emotions-lab/EMOPIA) |
| **VGMIDI** | 200 | Valence + Arousal (continuous) | MIT | [GitHub](https://github.com/lucasnfe/vgmidi) |
| **MAESTRO v3** | ~1,200 | None (style only) | CC BY 4.0 | [magenta.tensorflow.org](https://magenta.tensorflow.org/datasets/maestro) |
| **PMEmo** | 794 | Crowd-sourced V-A | Free | [Request form](https://github.com/greenbeing0/PMEmo) |

### Download datasets

```bash
python src/data/download.py --datasets emopia vgmidi
python src/data/preprocess.py --input data/raw --output data/processed
```

---

## 🏋️ Training

### On Kaggle (recommended — free T4 GPU)

1. Upload `notebooks/02_Baseline.ipynb` to Kaggle
2. Enable **GPU accelerator** (T4 × 2)
3. Mount your Google Drive for checkpoint saving
4. Run all cells

### Locally

```bash
# Baseline (token prepend conditioning)
python src/training/train.py --config configs/baseline.yaml

# Full model (cross-attention conditioning)
python src/training/train.py --config configs/full_model.yaml

# Run all ablations
python src/evaluation/ablation.py --configs configs/ablation_*.yaml
```

### Key hyperparameters (`configs/full_model.yaml`)

```yaml
model:
  base: facebook/musicgen-small
  lora_r: 16
  lora_alpha: 32
  conditioning: cross_attention      # token_prepend | cross_attention | prefix_tuning

training:
  learning_rate: 1.0e-4
  lr_schedule: cosine
  warmup_steps: 200
  batch_size: 8
  gradient_accumulation: 4
  max_steps: 5000
  early_stopping_patience: 500
  seed: 42

data:
  max_seq_len: 1024
  augment: true
  transpose_range: [-2, 2]

logging:
  wandb_project: melodai
  save_every: 500
  keep_best: 3
```

---

## 📊 Results

> Results will be updated as training completes.

### Objective Metrics (Ablation Study)

| Model | Emotion Acc ↑ | PCE ↑ | Groove ↑ | Perplexity ↓ | FAD ↓ |
|-------|--------------|-------|----------|-------------|-------|
| Baseline (unconditional) | — | — | — | — | — |
| Ablation A (token prepend) | — | — | — | — | — |
| Ablation B (V-A cross-attn) | — | — | — | — | — |
| Ablation C (text cross-attn) | — | — | — | — | — |
| **Full Model** | — | — | — | — | — |

### Human Listening Study (n ≥ 25)

| Emotion Class | Emotional Match /5 | Musical Quality /5 | Preference /5 |
|---------------|-------------------|-------------------|---------------|
| Happy / Excited | — | — | — |
| Angry / Tense | — | — | — |
| Sad / Depressed | — | — | — |
| Calm / Relaxed | — | — | — |
| **Average** | — | — | — |

---

## 🗓️ Roadmap

- [x] Project scoping & PRD
- [ ] Dataset download & preprocessing pipeline
- [ ] MIDI tokenization + EDA notebook
- [ ] Baseline model (token prepend) training
- [ ] Cross-attention conditioning implementation
- [ ] Sentence-BERT text encoder integration
- [ ] Full ablation study (5 variants)
- [ ] Gradio demo UI
- [ ] HuggingFace Spaces deployment
- [ ] Human listening study (n ≥ 25)
- [ ] Statistical analysis & results
- [ ] Thesis writeup
- [ ] Final presentation

---

## 🧰 Requirements

```
torch>=2.0.0
transformers>=4.35.0
peft>=0.6.0                  # LoRA fine-tuning
audiocraft>=1.0.0             # MusicGen
miditok>=2.1.0                # MIDI tokenization
pretty_midi>=0.2.10           # MIDI parsing
midi2audio>=0.1.1             # MIDI → audio
sentence-transformers>=2.2.0  # Sentence-BERT
gradio>=4.0.0                 # Demo UI
wandb>=0.16.0                 # Experiment tracking
numpy>=1.24.0
scipy>=1.11.0
mir_eval>=0.7.0               # Music evaluation metrics
```

Install all:

```bash
pip install -r requirements.txt
```

---

## 💻 Free Compute Guide

This project is designed to run **entirely for free**:

| Task | Platform | Free Quota |
|------|----------|-----------|
| Model training | Kaggle Notebooks | 30 hrs/week (T4 × 2) |
| Experimentation | Google Colab | 12 hr sessions (T4) |
| Model storage | HuggingFace Hub | Unlimited (public) |
| Dataset storage | Google Drive | 15 GB |
| Demo hosting | HuggingFace Spaces | Free (CPU/T4) |
| **Total cost** | | **₹0** |

---

## 📖 Citation

If you use MelodAI in your research, please cite:

```bibtex
@misc{melodai2026,
  title     = {MelodAI: Emotion-Aware Music Generation via Conditioned Transformer Decoding},
  author    = {Abhishek K},
  year      = {2026},
  note      = {Postgraduate Research Project},
  url       = {https://github.com/abhi-30702/MELODAI}
}
```

---

## 📚 References

- Copet et al. (2023). *Simple and Controllable Music Generation.* NeurIPS 2023.
- Hung et al. (2021). *EMOPIA: A Multi-Modal Pop Piano Dataset.* ISMIR 2021.
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Russell, J. A. (1980). *A circumplex model of affect.* J. Personality & Social Psychology.

---

## 📄 License

© 2026 Abhishek. All rights reserved.

This project is submitted as a postgraduate research project. Redistribution, reuse, or reproduction of any part of this codebase without explicit written permission from the author is not permitted.

Training datasets retain their original licenses (CC BY 4.0 / MIT).

---

<div align="center">

Made with 🎹 and a lot of ☕

**MelodAI · Abhishek K · Postgraduate Research Project · 2026**

</div>
