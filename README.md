# Crosstalk Cancellation

A Python script that automatically removes crosstalk from stereo phone call recordings — the bleed of one speaker's voice into the other speaker's channel.

Works directly with MP3, WAV, FLAC, OGG and any other format supported by ffmpeg, with no manual parameter tuning required.

## How it works

1. **Measures leakage automatically** — scans the first 60 seconds of the file, finds windows where one channel clearly dominates, and computes the median leakage ratio for both directions (L→R and R→L)
2. **Finds delay** — uses cross-correlation to detect any sample-level timing offset between the leakage and the original signal
3. **Subtracts** — shifts the leakage copy by the found delay, scales it by the measured coefficient, and subtracts it from the contaminated channel
4. **Hard gate** — applies a noise gate with smoothed envelope to silence any residual artifacts below the threshold

The output file keeps the same name as the input with a `_cleaned` suffix and the same format (e.g. `call.mp3` → `call_cleaned.mp3`).

## Requirements

- Python 3.8+
- [ffmpeg](https://ffmpeg.org/) (must be available in `PATH`)

## Installation

```bash
pip install numpy soundfile
```

Install ffmpeg if you don't have it:

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows — download from https://ffmpeg.org/download.html and add to PATH
```

## Usage

```bash
python3 crosstalk_delay.py input.mp3
# output: input_cleaned.mp3

python3 crosstalk_delay.py input.wav
# output: input_cleaned.wav

python3 crosstalk_delay.py input.mp3 output.wav
# explicit output path
```

### Example output

```
Reading file: call.mp3
  Sample rate: 8000 Hz
Leakage L→R: coeff=0.2007 (-13.9 dB), delay=0 samples (0.00 ms), correlation=0.993  [149 windows]
Leakage R→L: coeff=0.2005 (-14.0 dB), delay=0 samples (0.00 ms), correlation=0.993  [334 windows]
  ✓  L→R: correlation 0.993 — good, subtraction will work
  ✓  R→L: correlation 0.993 — good, subtraction will work

Processing: call.mp3 → call_cleaned.mp3
Done: call_cleaned.mp3
```

The correlation score tells you how effective the cancellation will be:
- **≥ 0.7** — good, subtraction will work well
- **0.3 – 0.7** — partial, result will be imperfect
- **< 0.3** — signals are not well correlated; consider an AEC solution instead

## Tuning

All parameters are at the top of the script:

| Parameter | Default | Description |
|---|---|---|
| `MEASURE_DURATION` | 60 s | How many seconds to analyse for coefficient measurement |
| `WINDOW_MS` | 100 ms | Analysis window size |
| `DOMINANCE_DB` | 10 dB | Min level difference to consider a channel dominant |
| `MAX_DELAY_MS` | 50 ms | Search range for leakage delay |
| `GATE_THRESHOLD` | 0.02 (~-34 dB) | Gate open threshold |
| `GATE_ATTACK_MS` | 10 ms | Gate open time |
| `GATE_RELEASE_MS` | 100 ms | Gate close time |

If the script fails with _"Could not find enough windows"_, try lowering `DOMINANCE_DB` (e.g. to 6) or increasing `MEASURE_DURATION`.

## License

MIT — see [LICENSE](LICENSE).

Dependencies: [numpy](https://numpy.org/) (BSD-3-Clause), [soundfile](https://python-soundfile.readthedocs.io/) (BSD-3-Clause), [ffmpeg](https://ffmpeg.org/) (called as external process, not linked).
