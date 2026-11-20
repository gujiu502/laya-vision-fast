# Changelog

## r2-temporal-v1

- Published the r2 projector and integer English OCR model.
- Added the 344-byte time readout and playable demos for rhythm, Breakout and Tetris.
- Reused the checksummed Qwen shards from v0.1.0 and the pinned upstream expert sources.

## v0.1.0

- First public Windows release of the 5.39 GiB model for single-token visual decisions.
- Qwen output head reduced to the 62 answer rows used by the runtime.
- In-process Tesseract and CUDA sentiment inference on the tested hardware.
- 861 correct answers on the 1,000 frozen Vision Index questions. Local paired P50 and P95 were 81.4 ms and 725.1 ms.
- Tagged release assets, auditable source revisions and SHA-256 verification for installation.

See the [install and usage guide](README.md) and [third-party notices](THIRD-PARTY-NOTICES.md).
