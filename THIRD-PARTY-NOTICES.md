# Third-party notices

- The Qwen trunk and 62-row head are derived from Qwen3.5-9B's IQ4_XS GGUF conversion. The vision projector was quantized to mixed Q4_0/Q8_0. These modified artifacts use Apache-2.0. [Qwen](https://huggingface.co/Qwen/Qwen3.5-9B) · [Pinned Unsloth conversion](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5)
- The Apache-2.0 English and Arabic OCR models are from Tesseract's `tessdata_best` at revision `e12c65a915945e4c28e237a9b52bc4a8f39a0cec`. [Tesseract language-data license](https://github.com/tesseract-ocr/tessdata_best/blob/e12c65a915945e4c28e237a9b52bc4a8f39a0cec/LICENSE)
- The entropy-confidence convention is adapted from the Apache-2.0 Laya Vision code at revision `9e1e2419d855ad3e1a2af4d4bd1ef6be5418842c`. [Upstream source and license](https://github.com/r33drichards/laya-vision/tree/9e1e2419d855ad3e1a2af4d4bd1ef6be5418842c)
- The installer fetches CLIP, CardiffNLP XLM-T Sentiment and SiEBERT directly from their upstream authors. Their model cards and source terms apply. The installer packs their tensors locally and removes the recorded SiEBERT FFN channels. [CLIP](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) · [XLM-T](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment/tree/f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8) · [SiEBERT](https://huggingface.co/siebert/sentiment-roberta-large-english/tree/74cea614e245b0832c770ec9aa51bd58df965b9c)
- The runtime installer fetches llama.cpp directly from its upstream release. [llama.cpp b12503](https://github.com/ggml-org/llama.cpp/releases/tag/b12503)

The [Apache-2.0 license text](LICENSE-APACHE-2.0.txt) accompanies the assets that use it.

The English OCR network in r2 was converted to integer weights. The game demos use the pinned MIT-licensed rhythm-rs and TypeSafe Arcade engines and python-tetris. [rhythm-rs](https://github.com/JacobLinCool/rhythm-rs/tree/689d23d2fa46a2249cffa850099e252af88e7865) · [TypeSafe Arcade](https://github.com/TypeSafeAI/typesafe-playground/tree/61e697085f3106aee27a7bb96be4c2d6a986ec7d) · [python-tetris](https://pypi.org/project/tetris/1.0.0a0/)
