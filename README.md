# Pocket AI

A small local chatbot and prompt-to-image app, plus a trained MNIST digit-recognition example.

## Pocket AI app

- Chat model: Qwen2.5 0.5B Instruct (runs on CPU).
- Image model: Segmind Tiny-SD (uses NVIDIA CUDA when available, with CPU offload).
- Image files are exported at 1280×720 by upscaling a compact 512×512 generation and center-cropping to 16:9. This is not native-detail 720p.
- Model weights download from Hugging Face on first use.

### Run

Use Python 3.11+ and an appropriate PyTorch build for your machine. For an NVIDIA GPU, install the matching CUDA-enabled PyTorch build from https://pytorch.org/get-started/locally/ first.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -r chatbot-requirements.txt
    ./run-chatbot.sh

Open http://127.0.0.1:7860. The launcher currently listens on all network interfaces for LAN access; anyone on that LAN can use it without signing in. To keep it local-only, set the POCKET_AI_HOST environment variable to 127.0.0.1 before starting. Do not expose this unauthenticated app directly to the public internet; add authentication, rate limits, and an HTTPS reverse proxy first.

Generated images are saved under generated/.

## Digit recognizer

The included checkpoint digit_model.pt was trained on MNIST. Its recorded held-out test accuracy is 97.61%.

    .venv/bin/python cli.py path/to/digit.png

For interactive terminal mode, run .venv/bin/python cli.py. To train again, run .venv/bin/python train.py --epochs 5 --batch-size 128.
