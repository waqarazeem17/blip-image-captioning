# BLIP Image Captioning with LoRA

Fine-tuning **BLIP** (`Salesforce/blip-image-captioning-base`) on **Flickr30k**
for image captioning using **LoRA** (Low-Rank Adaptation, PEFT) — including a
full training pipeline, an inference notebook, a **Gradio** web demo and a
**live webcam captioning** app.

## Overview

Instead of fine-tuning all 247M parameters of BLIP, LoRA injects small trainable
low-rank matrices into the attention projections, making fine-tuning feasible on
a single consumer GPU.

### Training (`training.ipynb`)

- **Dataset:** Flickr30k — 31,783 images × 5 captions (158,915 caption pairs).
- **Preprocessing:** lowercasing, special-character cleanup, short-caption
  filtering, dropping missing images.
- **Image-level split** (no image shared between splits) → 80% train / 10% val /
  10% test (25,426 / 3,178 / 3,179 images; 127,120 / 15,888 / 15,892 captions).
- **Baseline:** zero-shot BLIP BLEU-1 on 6 samples = 0.4982.
- **LoRA configuration** (custom `LoraLinear` wrapper):
  - rank `r = 16`, `alpha = 32`, dropout = 0.05
  - 48 LoRA layers injected, **1.18M trainable parameters (0.47%)**
- **Training setup:** 10 epochs, batch size 16, gradient accumulation 2
  (effective batch 32), LR `5e-4` with cosine schedule + 5% warmup, weight
  decay 0.01, fp16 mixed precision, best checkpoint by eval loss.
- **Result:** best eval loss **2.5936** (epoch 4).
- Model merged back into base weights and saved for deployment.

### Inference (`test.ipynb`)

- Loads the merged fine-tuned BLIP model from local disk.
- `caption_image(...)` generates captions with beam search (5 beams, max 50 new
  tokens).
- Upload widget (ipywidgets) to caption any uploaded image.

### Apps

| File | Description |
|---|---|
| `caption_gui.py` | **Gradio** web UI — upload an image and see the **top-5 captions with confidence bars**. |
| `live.py` | **Live webcam captioning** with OpenCV — captions refresh every 3 seconds, `SPACE` freezes/unfreezes the frame, `Q` quits. A translucent panel overlays the top-5 captions with confidence bars on the live feed. |

> Both scripts load the merged model from `MODEL_DIR` at the top of the file —
> update it to point to your merged model folder before running.

## Repository structure

```
blip-image-captioning/
├── training.ipynb      # data prep, LoRA setup, training loop, checkpointing
├── test.ipynb          # load fine-tuned model + caption an uploaded image
├── caption_gui.py      # Gradio UI with top-5 captions and confidence bars
└── live.py             # real-time webcam captioning with OpenCV
```

## Getting started

Install dependencies:

```bash
pip install -r requirements.txt
```

- **Training:** download the Flickr30k dataset (images + `captions.txt`) and
  update the dataset path at the top of `training.ipynb`. Run on a GPU (originally
  trained on Kaggle with CUDA).
- **Inference:** set `MODEL_DIR` in `test.ipynb` / `caption_gui.py` / `live.py`
  to your fine-tuned merged model folder, then:

  ```bash
  python caption_gui.py   # Gradio app on http://localhost:7860
  python live.py          # webcam captioning
  ```

## Tech stack

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · Gradio · OpenCV ·
Matplotlib · Kaggle

## Author

**M. Waqar Azeem** — [@waqarazeem17](https://github.com/waqarazeem17)
