# Laya local workflow and evaluation views

The CLI can validate file paths and question JSON before importing Torch or starting the model. Use `python predict.py fixture.png questions.json --validate-only`. The normal model invocation and JSON output remain compatible.

The original Pygame evaluation monitors now use a shared status layout and a real Close control. Escape continues to work during active demos. Model startup shows a dedicated loading view. The four rhythm lane positions and the exact framebuffer sample marker color are preserved.

| ImgGen reference | Native screen states |
| --- | --- |
| [Rhythm](laya-rhythm.png) | Loading, active rhythm, scored completion |
| [Arcade](laya-arcade.png) | Paddle and block demo ready / active / end, falling-block telemetry |

Install `requirements-demos.txt` alongside the existing model requirements when running the Pygame demos.

## Verification

Three focused tests cover CLI validation and invalid JSON, active and complete frame marker locations, and mouse plus Escape activation. Actual Pygame frame captures use synthetic charts and boards. The live GPU runtime, heavyweight model checkpoints, third-party game engines and audio timing were outside this offline verification.
