#!/usr/bin/env python3
# Crosstalk cancellation with auto-measured coefficients and delay
# Usage: python3 crosstalk_delay.py input.[wav|mp3|...] [output.[wav|mp3|...]]
#
# Dependencies: pip install soundfile numpy  (ffmpeg required for MP3 and other formats)

import numpy as np
import soundfile as sf
import subprocess
import sys
import os
import json

# Formats that soundfile can read/write directly (without ffmpeg)
_SOUNDFILE_EXTS = {'.wav', '.flac', '.ogg', '.aiff', '.aif', '.au', '.w64'}

# ── Measurement parameters ─────────────────────────────────────────────────────
MEASURE_DURATION   = 60     # seconds from file start used for measurement
WINDOW_MS          = 100    # analysis window size in ms
DOMINANCE_DB       = 10     # min dB difference to consider a channel dominant
MAX_DELAY_MS       = 50     # maximum expected leakage delay in ms

# ── Output gate parameters ─────────────────────────────────────────────────────
GATE_THRESHOLD     = 0.02   # ~-34 dB; raise if noise remains, lower if voice is cut
GATE_ATTACK_MS     = 10
GATE_RELEASE_MS    = 100

# ──────────────────────────────────────────────────────────────────────────────

COHERENCE_WARN  = 0.3   # below this — subtraction likely won't help
COHERENCE_OK    = 0.7   # above this — good


def read_audio(filename):
    """
    Reads an audio file into a float32 ndarray.
    WAV/FLAC/OGG etc. — via soundfile; MP3 and others — via ffmpeg pipe.
    Returns (audio: ndarray [N x channels], sr: int).
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext in _SOUNDFILE_EXTS:
        audio, sr = sf.read(filename, dtype='float32')
        return audio, sr

    probe = subprocess.run(
        ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_streams', filename],
        capture_output=True, text=True, check=True
    )
    streams = json.loads(probe.stdout)['streams']
    audio_info = next(s for s in streams if s['codec_type'] == 'audio')
    sr = int(audio_info['sample_rate'])
    channels = int(audio_info['channels'])

    result = subprocess.run(
        ['ffmpeg', '-v', 'quiet', '-i', filename,
         '-f', 'f32le', '-acodec', 'pcm_f32le', '-'],
        capture_output=True, check=True
    )
    audio = np.frombuffer(result.stdout, dtype=np.float32)
    if channels > 1:
        audio = audio.reshape(-1, channels)
    return audio, sr


def get_mp3_bitrate(filename):
    """Returns bitrate string (e.g. '64k') from source file, or '128k' as fallback."""
    try:
        probe = subprocess.run(
            ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_streams', filename],
            capture_output=True, text=True, check=True
        )
        streams = json.loads(probe.stdout)['streams']
        audio_info = next(s for s in streams if s['codec_type'] == 'audio')
        br = audio_info.get('bit_rate')
        if br:
            return f"{int(br) // 1000}k"
    except Exception:
        pass
    return '128k'


def write_audio(output_file, audio, sr, source_file=None):
    """
    Writes audio to file.
    WAV/FLAC/OGG etc. — via soundfile.
    MP3 — via ffmpeg pipe, matching source bitrate if source_file is provided.
    """
    ext = os.path.splitext(output_file)[1].lower()
    if ext != '.mp3':
        sf.write(output_file, audio, sr)
        return

    bitrate = get_mp3_bitrate(source_file) if source_file else '128k'
    channels = audio.shape[1] if audio.ndim > 1 else 1
    raw = audio.astype(np.float32).tobytes()

    subprocess.run(
        ['ffmpeg', '-y', '-v', 'quiet',
         '-f', 'f32le', '-ar', str(sr), '-ac', str(channels), '-i', 'pipe:0',
         '-codec:a', 'libmp3lame', '-b:a', bitrate,
         output_file],
        input=raw, check=True
    )


def measure_coherence(dominant, leakage, delay):
    """
    Pearson correlation between dominant and leakage shifted by delay.
    Shows how similar the signals are after delay alignment.
    +1.0 = fully in phase, 0 = no relation, -1.0 = opposite phase.
    """
    n = len(dominant)
    if delay >= 0:
        d = dominant[delay:]
        l = leakage[:n - delay]
    else:
        d = dominant[:n + delay]
        l = leakage[-delay:]
    if len(d) < 10:
        return 0.0
    return float(np.corrcoef(d, l)[0, 1])


def find_delay(dominant, leakage, max_delay_samples):
    """
    Finds leakage delay relative to the dominant channel via cross-correlation.
    Returns delay in samples (can be negative).
    """
    n = min(len(dominant), len(leakage))
    d = dominant[:n]
    l = leakage[:n]

    # Normalize so amplitude doesn't affect peak search
    d = d / (np.std(d) + 1e-10)
    l = l / (np.std(l) + 1e-10)

    correlation = np.correlate(l, d, mode='full')
    center = len(correlation) // 2

    # Search peak only within ±max_delay_samples
    search_start = max(0, center - max_delay_samples)
    search_end   = min(len(correlation), center + max_delay_samples + 1)

    local_corr = correlation[search_start:search_end]
    peak_idx = np.argmax(np.abs(local_corr))
    delay = (search_start + peak_idx) - center

    return delay


def measure_crosstalk_with_delay(filename):
    """
    Measures leakage coefficients and delays for both directions.
    Returns: (coeff_lr, delay_lr, coeff_rl, delay_rl)
    """
    print(f"Reading file: {filename}")
    audio, sr = read_audio(filename)

    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("File must be stereo")

    print(f"  Sample rate: {sr} Hz")

    samples = min(int(MEASURE_DURATION * sr), len(audio))
    audio = audio[:samples]

    L = audio[:, 0]
    R = audio[:, 1]

    window    = int(WINDOW_MS * sr / 1000)
    max_delay = int(MAX_DELAY_MS * sr / 1000)

    l_to_r_coeffs     = []
    l_to_r_delays     = []
    l_to_r_coherences = []
    r_to_l_coeffs     = []
    r_to_l_delays     = []
    r_to_l_coherences = []

    for i in range(0, len(L) - window, window):
        l_chunk = L[i:i+window]
        r_chunk = R[i:i+window]

        l_rms = np.sqrt(np.mean(l_chunk**2))
        r_rms = np.sqrt(np.mean(r_chunk**2))

        if l_rms < 1e-6 or r_rms < 1e-6:
            continue

        ratio_db = 20 * np.log10(l_rms / r_rms)

        if ratio_db > DOMINANCE_DB:
            # L dominates → R is leakage from L
            delay = find_delay(l_chunk, r_chunk, max_delay)
            coherence = measure_coherence(l_chunk, r_chunk, delay)
            l_to_r_coeffs.append(r_rms / l_rms)
            l_to_r_delays.append(delay)
            l_to_r_coherences.append(coherence)

        elif ratio_db < -DOMINANCE_DB:
            # R dominates → L is leakage from R
            delay = find_delay(r_chunk, l_chunk, max_delay)
            coherence = measure_coherence(r_chunk, l_chunk, delay)
            r_to_l_coeffs.append(l_rms / r_rms)
            r_to_l_delays.append(delay)
            r_to_l_coherences.append(coherence)

    if not l_to_r_coeffs or not r_to_l_coeffs:
        raise ValueError(
            "Could not find enough windows with clear channel dominance. "
            "Try lowering DOMINANCE_DB or increasing MEASURE_DURATION."
        )

    coeff_lr = float(np.median(l_to_r_coeffs))
    coeff_rl = float(np.median(r_to_l_coeffs))
    delay_lr = int(np.median(l_to_r_delays))
    delay_rl = int(np.median(r_to_l_delays))
    coh_lr   = float(np.median(l_to_r_coherences))
    coh_rl   = float(np.median(r_to_l_coherences))

    delay_lr_ms = delay_lr / sr * 1000
    delay_rl_ms = delay_rl / sr * 1000

    print(f"Leakage L→R: coeff={coeff_lr:.4f} ({20*np.log10(coeff_lr):.1f} dB), "
          f"delay={delay_lr} samples ({delay_lr_ms:.2f} ms), "
          f"correlation={coh_lr:.3f}  [{len(l_to_r_coeffs)} windows]")
    print(f"Leakage R→L: coeff={coeff_rl:.4f} ({20*np.log10(coeff_rl):.1f} dB), "
          f"delay={delay_rl} samples ({delay_rl_ms:.2f} ms), "
          f"correlation={coh_rl:.3f}  [{len(r_to_l_coeffs)} windows]")

    for direction, coh in [("L→R", coh_lr), ("R→L", coh_rl)]:
        if coh < COHERENCE_WARN:
            print(f"  ⚠️  {direction}: correlation {coh:.3f} — signals poorly correlated, "
                  f"subtraction likely won't help, AEC needed")
        elif coh < COHERENCE_OK:
            print(f"  ⚠️  {direction}: correlation {coh:.3f} — partial correlation, "
                  f"result will be imperfect")
        else:
            print(f"  ✓  {direction}: correlation {coh:.3f} — good, subtraction will work")

    return coeff_lr, delay_lr, coeff_rl, delay_rl


def apply_crosstalk_cancellation(filename, output_file, coeff_lr, delay_lr, coeff_rl, delay_rl):
    """
    Processes the file: shifts the leakage channel by the found delay, scales, subtracts.
    Done in numpy — ffmpeg is inconvenient for sample-accurate delay handling.
    """
    audio, sr = read_audio(filename)
    L = audio[:, 0].copy()
    R = audio[:, 1].copy()
    n = len(L)

    def shift(signal, delay):
        """Shifts signal by delay samples (positive = forward)."""
        if delay == 0:
            return signal.copy()
        out = np.zeros_like(signal)
        if delay > 0:
            out[delay:] = signal[:n - delay]
        else:
            out[:n + delay] = signal[-delay:]
        return out

    # R_clean = R - L_shifted * coeff_lr
    L_shifted_for_R = shift(L, delay_lr)
    R_clean = R - L_shifted_for_R * coeff_lr

    # L_clean = L - R_shifted * coeff_rl
    R_shifted_for_L = shift(R, delay_rl)
    L_clean = L - R_shifted_for_L * coeff_rl

    def hard_gate(signal, threshold=GATE_THRESHOLD, attack_ms=GATE_ATTACK_MS,
                  release_ms=GATE_RELEASE_MS, sr=8000):
        attack_samples  = int(attack_ms  * sr / 1000)
        release_samples = int(release_ms * sr / 1000)
        envelope = np.abs(signal)

        smoothed = np.zeros_like(envelope)
        for i in range(1, len(envelope)):
            if envelope[i] > smoothed[i-1]:
                coeff = np.exp(-1.0 / attack_samples)
            else:
                coeff = np.exp(-1.0 / release_samples)
            smoothed[i] = coeff * smoothed[i-1] + (1 - coeff) * envelope[i]

        # Hard gate: below threshold → full silence
        gain = np.where(smoothed > threshold, 1.0, 0.0)
        return signal * gain

    L_gated = hard_gate(L_clean, sr=sr)
    R_gated = hard_gate(R_clean, sr=sr)

    out = np.stack([L_gated, R_gated], axis=1)
    out = np.clip(out, -1.0, 1.0)

    write_audio(output_file, out, sr, source_file=filename)
    print(f"Done: {output_file}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 crosstalk_delay.py input.[wav|mp3|...] [output.[wav|mp3|...]]")
        sys.exit(1)

    input_file = sys.argv[1]

    if not os.path.exists(input_file):
        print(f"File not found: {input_file}")
        sys.exit(1)

    base, ext = os.path.splitext(input_file)
    output_file = sys.argv[2] if len(sys.argv) > 2 else f"{base}_cleaned{ext}"

    coeff_lr, delay_lr, coeff_rl, delay_rl = measure_crosstalk_with_delay(input_file)

    print(f"\nProcessing: {input_file} → {output_file}")
    apply_crosstalk_cancellation(input_file, output_file,
                                  coeff_lr, delay_lr,
                                  coeff_rl, delay_rl)


if __name__ == "__main__":
    main()
