"""Virtual audition engine: minimum-phase FIR generation, pink noise, and WAV rendering."""

import wave
from pathlib import Path
from typing import Union

import numpy as np

try:
    import winsound  # Windows stdlib audio playback
except ImportError:  # pragma: no cover
    winsound = None  # type: ignore[assignment]


def design_minimum_phase_fir(
    freqs: np.ndarray,
    spl_db: np.ndarray,
    fs: int = 48000,
    num_taps: int = 511,
) -> np.ndarray:
    """Design a causal minimum-phase FIR filter matching the relative FR (1 kHz = 0 dB)."""
    freqs = np.asarray(freqs, dtype=float)
    spl_db = np.asarray(spl_db, dtype=float)

    idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    rel_db = spl_db - float(spl_db[idx_1k])
    rel_db = np.clip(rel_db, -24.0, 18.0)

    n_fft = 4096
    f_pos = np.linspace(0.0, fs * 0.5, n_fft // 2 + 1)
    safe_f = np.maximum(f_pos, freqs[0])
    mag_db = np.interp(np.log10(safe_f), np.log10(freqs), rel_db)

    # Mirror spectrum for real-valued impulse response
    full_db = np.concatenate([mag_db, mag_db[-2:0:-1]])
    ln_mag = full_db * (np.log(10.0) / 20.0)
    from scipy.signal import hilbert  # deferred: slow to import at app startup

    min_phase = -np.imag(hilbert(ln_mag))
    h_spec = np.exp(ln_mag + 1j * min_phase)

    ir = np.fft.ifft(h_spec).real[:num_taps]
    win = np.hanning(num_taps * 2)[num_taps:]
    ir = ir * win
    peak = float(np.max(np.abs(ir)))
    if peak > 1e-12:
        # Normalize roughly to unity midband energy
        mag_1k = float(np.abs(np.sum(ir * np.exp(-1j * 2.0 * np.pi * 1000.0 * np.arange(num_taps) / fs))))
        if mag_1k > 1e-6:
            ir = ir / mag_1k
        else:
            ir = ir / peak
    return ir.astype(np.float64)


def design_complex_iem_fir(
    freqs: np.ndarray,
    pressure_complex: np.ndarray,
    fs: int = 48000,
    num_taps: int = 511,
) -> np.ndarray:
    """Design a phase-accurate FIR filter preserving true crossover phase and group delay."""
    freqs = np.asarray(freqs, dtype=float)
    p = np.asarray(pressure_complex, dtype=np.complex128)
    if freqs.size < 2 or p.size != freqs.size:
        return design_minimum_phase_fir(freqs, 20.0 * np.log10(np.maximum(np.abs(p), 1e-12)), fs=fs, num_taps=num_taps)

    mag_db_raw = 20.0 * np.log10(np.maximum(np.abs(p), 1e-12))
    idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    rel_db = np.clip(mag_db_raw - float(mag_db_raw[idx_1k]), -24.0, 18.0)
    phase_unw = np.unwrap(np.angle(p))

    n_fft = 4096
    f_pos = np.linspace(0.0, fs * 0.5, n_fft // 2 + 1)
    log_f = np.log10(np.maximum(f_pos, max(float(freqs[0]), 1.0)))
    src_log_f = np.log10(np.maximum(freqs, 1.0))

    mag_db = np.interp(log_f, src_log_f, rel_db)
    phase_i = np.interp(log_f, src_log_f, phase_unw)
    h_pos = (10.0 ** (mag_db / 20.0)) * np.exp(1j * phase_i)
    h_pos[0] = float(np.real(h_pos[0]))
    h_pos[-1] = float(np.real(h_pos[-1]))

    ir_full = np.fft.irfft(h_pos, n=n_fft)
    shift = max(num_taps // 4, 1)
    ir = np.roll(ir_full, shift)[:num_taps]
    win = np.hanning(num_taps)
    ir = ir * win

    mag_1k = float(np.abs(np.sum(ir * np.exp(-1j * 2.0 * np.pi * 1000.0 * np.arange(num_taps) / fs))))
    if mag_1k > 1e-6:
        ir = ir / mag_1k
    else:
        peak = float(np.max(np.abs(ir)))
        if peak > 1e-12:
            ir = ir / peak
    return ir.astype(np.float64)


def generate_pink_noise(duration_s: float = 2.5, fs: int = 48000, seed: int = 0) -> np.ndarray:
    """Generate deterministic -3 dB/octave pink noise normalized to -6 dBFS peak."""
    n = max(int(duration_s * fs), 1024)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    scale = 1.0 / np.sqrt(np.maximum(f, 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n)
    peak = float(np.max(np.abs(pink)))
    if peak > 1e-12:
        pink = pink * (0.5 / peak)
    return pink.astype(np.float64)


def render_audition_wav(
    audio: np.ndarray,
    fir: np.ndarray | None,
    output_path: Union[str, Path],
    fs: int = 48000,
) -> Path:
    """Convolve `audio` with `fir` (if given), normalize to -3 dBFS, and write 16-bit PCM WAV."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sig = np.asarray(audio, dtype=float)
    if fir is not None and len(fir) > 0:
        from scipy.signal import fftconvolve

        sig = fftconvolve(sig, fir, mode="full")[: len(sig)]
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-12:
        sig = sig * (0.707 / peak)
    pcm = np.int16(np.clip(sig, -1.0, 1.0) * 32767.0)
    with wave.open(str(target), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(fs))
        wf.writeframes(pcm.tobytes())
    return target


def play_wav_async(path: Union[str, Path]) -> bool:
    """Play a WAV file asynchronously on Windows using stdlib `winsound`."""
    if winsound is None:
        return False
    try:
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        return True
    except Exception:
        return False


def stop_playback() -> None:
    """Stop any currently playing async sound."""
    if winsound is not None:
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
