# Laya Vision Fast

**r2-temporal-v1** runs local typed decisions on Windows. It adds a 344-byte time readout to the r2 model. The readout estimates motion from two positions and schedules rhythm-game key presses. All model edits were made without training. [Public release](https://github.com/gujiu502/laya-vision-fast/releases/tag/r2-temporal-v1) · [Game setup](GAME-DEMOS.md)

## Install on Windows

The tested setup used Python 3.12.10, a compatible NVIDIA driver, Vulkan and [Tesseract 5.4](https://tesseract-ocr.github.io/tessdoc/Installation.html#windows). The model uses about 5.27 GiB on disk. Allow about 16 GiB for the model and installation cache.

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe install.py
.venv/Scripts/python.exe predict.py examples/three-squares.png examples/questions.json
```

The expected top answer in the sample is `3`. The installer verifies the public Qwen shards from v0.1.0, the new core asset, pinned experts from their original publishers and llama.cpp b12503. It packs the experts locally and installs the result in `models/laya-vision-fast-r2`. Set `TESSERACT_PATH` if your executable is installed outside the default Program Files directory.

## Results

| Local test | Result |
| --- | --- |
| Frozen r2 Vision Index | 861/1,000 |
| Jev 1.14 on the same frozen data | 851/1,000 |
| Four-key rhythm game | Four consecutive charts and a newly generated fifth chart at 100% |
| Breakout | 15 bricks in 240 decisions, three lives left |
| Tetris at low speed | 46 pieces, two lines, 200 points, then top-out |

The rhythm game measures screen positions and uses a live audio clock. Breakout uses the published game engine with seed 1. The Tetris engine reports reachable placements and their resulting board features to the decision readout. [Vision metrics](evidence/r2-vision-metrics.json) · [Game results](evidence/game-results.json) · [Third-party notices](THIRD-PARTY-NOTICES.md)
