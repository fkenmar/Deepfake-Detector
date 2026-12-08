# Deepfake Detector

**A two-branch vision + frequency deepfake detector engineered to generalize across unseen generative models and social-media compression—not just pristine benchmark splits.**

### [▶ Try the live demo on Hugging Face Spaces](https://huggingface.co/spaces/knmrfr/deepfake-detector-demo)

## Why I built this

Standard pixel-space classifiers easily hit high accuracy on a single dataset, then collapse the moment an image comes from a different generator family (GAN vs. face-swap vs. diffusion) or passes through Instagram/TikTok JPEG recompression.

I built Deepfake Detector to attack that generalization gap directly from both the representation and data-pipeline sides: fusing a **DoRA-fine-tuned CLIP ViT-L/14** backbone (spatial semantics) with a lightweight **2D FFT magnitude-spectrum CNN** (frequency artifacts), trained under **Supervised Contrastive + Cross-Entropy loss** with simulated social-media degradation, and shipped as a self-contained **Dockerized Flask + React/Vite** web app with zero PEFT overhead at serve time.

## Architecture

```mermaid
flowchart LR
  A["Uploaded Image"] --> B["Branch 1: CLIP ViT-L/14<br/>(DoRA r=16, merged weights)"]
  A --> C["Branch 2: 2D FFT<br/>(log1p + fftshift → CNN)"]
  B --> D["Feature Concatenation<br/>+ Fusion MLP Head"]
  C --> D
  D --> E["Flask API (/predict)<br/>Whole-image · torch.no_grad"]
  E --> F["React + Vite Frontend<br/>Label + Softmax Confidence"]

```

## Engineering Decisions & Training Recipe

* **Two-Branch Spatial + Spectral Fusion:** CLIP (`openai/clip-vit-large-patch14`) captures high-level semantic inconsistencies; the parallel 2D FFT branch (`log1p` + `fftshift` magnitude spectrum → small CNN) captures spectral peaks and blending artifacts invisible in pixel space.

* **Parameter-Efficient Adaptation (`DoRA`):** Applied Weight-Decomposed Low-Rank Adaptation (`r=16`, `α=32`, dropout `0.1`) to all CLIP attention projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`) while freezing the 300M+ backbone weights. At the end of training, adapters are folded into the base model via `merge_and_unload`, so `app.py` serves a plain `CLIPVisionModel` with no PEFT dependency.

* **Cross-Generator Representation (`SupCon` + `CE`):** Combined `0.7 × Supervised Contrastive Loss` (128-d L2-normalized training-only projection head) with `0.3 × Cross-Entropy` (label smoothing `0.1`) so real and fake samples cluster by authenticity rather than memorizing dataset-specific artifacts.

* **Balanced Multi-Generator Data Pipeline:** Trained across three datasets spanning GANs (`xhlulu 140k` StyleGAN), face-swaps, and diffusion (`OpenRL DeepFakeFace` + `manjilkarki` mixed Kaggle) using a balanced 6-group batch sampler (3 datasets × 2 classes, 12 samples/group, batch size 72).

* **In-the-Wild Robustness:** CPU-side Albumentations pipeline simulating social-media transcoding (`downscale → JPEG 20–70 → upscale → blur`), Gaussian blur, color jitter, and a stochastic high-pass filter (`p=0.15`).

* **Training & Reproducibility:** `AdamW` (`lr=2e-4`, weight decay `0.01`, grad clip `1.0`), `CosineAnnealingWarmRestarts` (`T_0=5`, `η_min=1e-6`), float16 AMP with automatic `CUDA → MPS → CPU` selection, early stopping on validation ROC-AUC (`patience=3`), versioned per-epoch snapshots (`dora_epoch{N}_auc{X}`), and resumable `train_state.pt`.

* **Evaluation Protocol:** Evaluates **ROC-AUC**, **EER**, classification report, and confusion matrix across three modes—pooled, per-dataset, and **Leave-One-Out cross-generator** (train on two generator families, test on the held-out third)—with horizontal-flip Test-Time Augmentation (TTA).

## Screenshots

![Deepfake Detector UI][image1]
![Prediction result view][image2]

## ![Detection breakdown][image3] Try the Demo

1. Open the [Hugging Face Space](https://huggingface.co/spaces/knmrfr/deepfake-detector-demo) (click **Restart Space** if sleeping).

2. Test a synthetic portrait (e.g., [This Person Does Not Exist](https://thispersonnotexist.org/)) against a real portrait you own.

>
> **Note:** This demo is a research experiment; predictions can misclassify images and are not forensic proof of authenticity.

## Local Setup

```
pip install -r requirements.txt

# Configure Hugging Face auth (required to pull CLIP weights)
cp .env.example .env
# Edit .env and set HF_TOKEN=<your-token>

# One-time: prep the OpenRL DeepFakeFace diffusion dataset
python scripts/download_deepfakeface.py

python train.py       # Fine-tune DoRA + FFT fusion model
python evaluate.py    # Run pooled, per-dataset, and Leave-One-Out eval
python app.py         # Start Flask API at http://127.0.0.1:5001

# Frontend (optional)
cd frontend && npm install && npm run dev

```

## Key References

* **CLIP (ViT-L/14):** Radford et al., *ICML 2021* (`openai/clip-vit-large-patch14`)

* **UnivFD:** Ojha, Li, Lee, *Towards Universal Fake Image Detectors that Generalize Across Generative Models*, CVPR 2023

* **DoRA:** Liu et al., *Weight-Decomposed Low-Rank Adaptation*, ICML 2024

* **Supervised Contrastive Learning:** Khosla et al., *NeurIPS 2020*

## License

For research and educational use. Upstream weights and datasets remain subject to their respective licenses (OpenAI CLIP MIT, Kaggle, and OpenRL DeepFakeFace).

Built by [Kenmar Francisco](https://www.kenmar.dev).

[image1]: https://github.com/user-attachments/assets/9d42a6aa-5242-41f9-ab88-6c8be1085c31
[image2]: https://github.com/user-attachments/assets/6b0ff9f3-dc4b-42b7-99db-289b5f283c2a
[image3]: https://github.com/user-attachments/assets/e9a9665d-5ee1-4379-9038-fc4164849f89
