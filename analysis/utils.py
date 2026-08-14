"""Funciones auxiliares reutilizadas por los distintos analizadores de dataset."""

import hashlib
import logging
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

logger = logging.getLogger("dataset_audit")

SEED = 42


def sha256_file(path, chunk_size=1024 * 1024):
    """Hash SHA-256 de un archivo, leído en bloques para no cargarlo entero en memoria."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def get_audio_info(path):
    """Metadata de un archivo de audio (samplerate, duración, canales) sin decodificarlo.

    Devuelve None si el archivo no se puede leer (header corrupto, formato no soportado, etc.)
    en vez de propagar la excepción, porque en un dataset de miles de archivos siempre aparece
    algún archivo problemático y no queremos que tire abajo la auditoría completa.
    """
    try:
        info = sf.info(str(path))
        return {
            "path": str(path),
            "samplerate": info.samplerate,
            "channels": info.channels,
            "duration_sec": info.frames / info.samplerate if info.samplerate else 0.0,
            "format": info.format,
            "subtype": info.subtype,
        }
    except Exception as e:
        logger.warning("No se pudo leer info de %s: %s", path, e)
        return None


def load_audio(path, mono=True, max_seconds=None):
    """Carga un archivo de audio como float32. Devuelve (signal, samplerate) o (None, None).

    Si max_seconds está definido, decodifica solo esa cantidad desde el inicio del
    archivo en vez del archivo completo. Algunos audios de MUSAN (música, voz) duran
    varios minutos; para métricas de calidad (RMS/clipping/silencio) sobre una muestra
    de cientos de archivos, decodificar un recorte inicial es suficientemente
    representativo y evita tiempos de cómputo desproporcionados.
    """
    try:
        frames = -1
        if max_seconds is not None:
            sr_nominal = sf.info(str(path)).samplerate
            frames = int(sr_nominal * max_seconds)
        data, sr = sf.read(str(path), frames=frames, dtype="float32", always_2d=False)
        if mono and data.ndim > 1:
            data = data.mean(axis=1)
        return data, sr
    except Exception as e:
        logger.warning("No se pudo cargar audio %s: %s", path, e)
        return None, None


def compute_rms(sig):
    """RMS de la señal. NaN si la señal está vacía."""
    if sig is None or len(sig) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(sig, dtype=np.float64))))


def compute_clipping_ratio(sig, threshold=0.99):
    """Fracción de muestras cuyo valor absoluto alcanza el techo de amplitud (indicio de clipping)."""
    if sig is None or len(sig) == 0:
        return float("nan")
    return float(np.mean(np.abs(sig) >= threshold))


def compute_silence_ratio(sig, sr, frame_ms=25, hop_ms=10, silence_threshold_db=-40.0):
    """Fracción de frames cuyo RMS está por debajo de un umbral, como proxy de silencio/pausas."""
    if sig is None or len(sig) == 0 or sr is None:
        return float("nan")

    frame_len = max(1, int(sr * frame_ms / 1000))
    hop_len = max(1, int(sr * hop_ms / 1000))

    if len(sig) < frame_len:
        rms = compute_rms(sig)
        db = 20 * np.log10(rms + 1e-12)
        return float(db < silence_threshold_db)

    n_frames = 1 + (len(sig) - frame_len) // hop_len
    silent_frames = 0
    for i in range(n_frames):
        start = i * hop_len
        frame = sig[start : start + frame_len]
        rms = np.sqrt(np.mean(np.square(frame, dtype=np.float64)))
        db = 20 * np.log10(rms + 1e-12)
        if db < silence_threshold_db:
            silent_frames += 1

    return silent_frames / n_frames if n_frames else float("nan")


def compute_psd(sig, sr, nperseg=1024):
    """Densidad espectral de potencia (Welch) usando scipy.signal, no librosa."""
    if sig is None or len(sig) < 2 or sr is None:
        return None, None
    nperseg = min(nperseg, len(sig))
    freqs, psd = signal.welch(sig, fs=sr, nperseg=nperseg)
    return freqs, psd


def sample_paths(paths, n, seed=SEED):
    """Muestra determinista (sin reemplazo) de una lista de paths, para acotar el costo de
    decodificar audio completo sobre datasets de miles de archivos."""
    paths = list(paths)
    if n >= len(paths):
        return paths
    rng = random.Random(seed)
    return rng.sample(paths, n)


def format_bytes(n_bytes):
    """Tamaño legible (KB/MB/GB) para reportes en consola."""
    size = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} PB"


def dir_size_bytes(path):
    """Tamaño total en disco de un directorio, recorriendo recursivamente."""
    total = 0
    for p in Path(path).rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total
