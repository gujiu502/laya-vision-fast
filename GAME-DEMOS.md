# Game demonstrations

[Rhythm video](https://github.com/gujiu502/laya-vision-fast/releases/download/r2-temporal-v1/rhythm-demo.mp4) · [Breakout video](https://github.com/gujiu502/laya-vision-fast/releases/download/r2-temporal-v1/breakout-demo.mp4) · [Tetris video](https://github.com/gujiu502/laya-vision-fast/releases/download/r2-temporal-v1/tetris-demo.mp4)

Install the model as documented in [README.md](README.md). The demos record the game window with FFmpeg. The rhythm demo uses Rust and Cargo, and Breakout requires Node.js 25.

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-games.txt
$run = Join-Path $env:TEMP ('laya-arcade-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $run | Out-Null
$model = Join-Path $PWD 'models/laya-vision-fast-r2'
$weights = Join-Path $PWD 'weights/live-timing.safetensors'
```

## Rhythm game

```powershell
$env:CARGO_TARGET_DIR = Join-Path $run 'cargo-target'
cargo build --manifest-path rhythm-bridge/Cargo.toml --release --locked
$bridge = Join-Path $env:CARGO_TARGET_DIR 'release/laya-rhythm-bridge.exe'
$results = Join-Path $run 'rhythm'
New-Item -ItemType Directory -Path $results | Out-Null
Copy-Item -LiteralPath $weights -Destination $results
.venv/Scripts/python.exe -B play_rhythm_live.py qualify $bridge $model $results $run
.venv/Scripts/python.exe -B play_rhythm_live.py final $bridge $model $results $run
```

The final stage generates a new, unseen fifth chart once the frozen version completes the four qualification charts again.

## Breakout and Tetris

```powershell
$engine = Join-Path $run 'arcade'
New-Item -ItemType Directory -Path $engine | Out-Null
$src = 'https://raw.githubusercontent.com/TypeSafeAI/typesafe-playground/61e697085f3106aee27a7bb96be4c2d6a986ec7d/'
foreach ($file in 'breakout.ts','jev.ts','random.ts','types.ts') {
    Invoke-WebRequest -Uri ($src + 'lib/arcade/' + $file) -OutFile (Join-Path $engine $file)
}
Invoke-WebRequest -Uri ($src + 'LICENSE') -OutFile (Join-Path $engine 'LICENSE')
.venv/Scripts/python.exe -B play_arcade_live.py breakout $model $weights $run (Join-Path $run 'breakout')
.venv/Scripts/python.exe -B play_arcade_live.py blocks $model $weights $run (Join-Path $run 'tetris')
```

The two output directories contain the recorded window, the game result and the replay inputs.
