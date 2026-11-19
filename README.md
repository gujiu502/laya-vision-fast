# Laya Vision Fast

A local image decision system for choice, yes/no and counting questions. Release **v0.1.0** installs **5.39 GiB** of weights and runs through the pinned Windows Vulkan/CUDA stack. It combines a Qwen 3.5 trunk with a 62-row output head, CLIP, and two OCR sentiment experts. The release was assembled without training.

## Install on Windows

Python 3.12, a compatible NVIDIA driver and Vulkan support, and [Tesseract 5.4 for Windows](https://tesseract-ocr.github.io/tessdoc/Installation.html#windows) are required for the tested configuration. The test GPU was an RTX 5070 Ti Laptop with 12 GiB of VRAM. Allow about 16 GiB of free space for the model, download cache and installation.

From the release source directory in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe install.py
.venv/Scripts/python.exe predict.py examples/three-squares.png examples/questions.json
```

The example scores the count from zero through five. The expected highest-probability option is `3`. Set `TESSERACT_PATH` to your installed executable if it is outside `C:\Program Files\Tesseract-OCR`.

`install.py` gets the core binaries from the tagged GitHub Release and the expert checkpoints from their pinned upstream revisions. It verifies the downloaded files, reconstructs the quantized experts locally and verifies their tensor payloads. The installer also retrieves and checks the official llama.cpp b12503 Windows Vulkan archive. The installed model runs with a loopback inference server.

## Results

| Metric | Result |
|---|---:|
| Frozen Vision Index | **86.1% (861/1,000)** |
| Jev 1.14 on that same Vision Index | 85.1% (851/1,000) |
| Installed weights | 5.39 GiB |
| Local paired latency P50 / P95 | 81.4 / 725.1 ms |

Accuracy covers the five frozen Vision Index suites. The latency numbers use 60 matched images, single-image requests after warmup and counterbalanced order on the same machine. The earlier 6.07 GiB version measured 213.5 / 745.4 ms in that comparison. Use the published OpenRouter record to interpret Jev's cloud timings in their own environment. [Local scoring](evidence/vision_metrics.json) · [Local timing](evidence/paired-latency.json) · [Frozen benchmark](https://github.com/alilibx/system-one-bench/blob/40d9b094b51f177b483136ff8441614661ab48a3/results_vision.json)

The compact output head is for the existing single-token visual decision interface. The benchmark and example use choice, yes/no and count outputs.

See [third-party notices](THIRD-PARTY-NOTICES.md), [model provenance](model-provenance.json) and [upstream checksums](upstream-sources.json) for the pinned components.
