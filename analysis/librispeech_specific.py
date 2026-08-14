"""Análisis específico de LibriSpeech train-clean-100: metadata demográfica de
hablantes (SPEAKERS.TXT) y de capítulos/libros (CHAPTERS.TXT), más calidad de audio
sobre una muestra determinista de los archivos FLAC descargados."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import utils

logger = logging.getLogger("dataset_audit")

SUBSET = "train-clean-100"


def _parse_pipe_table(path, column_names):
    """Parsea las tablas pipe-separated de LibriSpeech (SPEAKERS.TXT, CHAPTERS.TXT).

    El último campo (nombre de hablante / título de capítulo) puede contener el
    caracter '|' como parte del texto (p.ej. seudónimos de LibriVox como '|CBW|Simon'),
    así que el split usa maxsplit para no partir ese campo de más.
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            fields = [x.strip() for x in line.split("|", maxsplit=len(column_names) - 1)]
            if len(fields) != len(column_names):
                logger.warning("Línea con formato inesperado en %s: %r", path, line)
                continue
            rows.append(fields)
    return pd.DataFrame(rows, columns=column_names)


class LibriSpeechAnalyzer:
    def __init__(self, root, sample_size=300, seed=42):
        self.root = Path(root)
        self.subset_dir = self.root / SUBSET
        self.sample_size = sample_size
        self.seed = seed

    def is_available(self):
        return self.subset_dir.is_dir()

    def list_audio_files(self):
        return sorted(self.subset_dir.rglob("*.flac"))

    def _downloaded_speaker_ids(self):
        return {p.name for p in self.subset_dir.iterdir() if p.is_dir()}

    def parse_speakers(self):
        df = _parse_pipe_table(self.root / "SPEAKERS.TXT", ["id", "sex", "subset", "minutes", "name"])
        df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
        df = df[df["subset"] == SUBSET].copy()
        # SPEAKERS.TXT documenta los ~2400 hablantes de TODO LibriSpeech; nos quedamos
        # solo con los que realmente están en el subset descargado.
        downloaded = self._downloaded_speaker_ids()
        df = df[df["id"].isin(downloaded)]
        return df

    def parse_chapters(self):
        df = _parse_pipe_table(
            self.root / "CHAPTERS.TXT",
            ["chapter_id", "reader_id", "minutes", "subset", "project_id", "book_id", "chapter_title", "project_title"],
        )
        df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
        df = df[df["subset"] == SUBSET].copy()
        return df

    def analyze(self):
        if not self.is_available():
            return {"available": False}

        audio_files = self.list_audio_files()
        speakers = self.parse_speakers()
        chapters = self.parse_chapters()

        result = {
            "available": True,
            "n_audio_files": len(audio_files),
            "n_speakers_metadata": int(len(speakers)),
            "n_speakers_on_disk": len(self._downloaded_speaker_ids()),
        }

        # --- Demografía de hablantes (SPEAKERS.TXT) ---
        if not speakers.empty:
            gender_counts = speakers["sex"].value_counts().to_dict()
            result["gender_counts"] = {k: int(v) for k, v in gender_counts.items()}
            result["gender_pct"] = {
                k: round(100 * v / len(speakers), 1) for k, v in gender_counts.items()
            }
            result["speaker_minutes"] = {
                "mean": round(float(speakers["minutes"].mean()), 2),
                "median": round(float(speakers["minutes"].median()), 2),
                "min": round(float(speakers["minutes"].min()), 2),
                "max": round(float(speakers["minutes"].max()), 2),
                "total_declared": round(float(speakers["minutes"].sum()), 1),
            }

        # --- Capítulos y libros (CHAPTERS.TXT) ---
        if not chapters.empty:
            result["n_chapters_metadata"] = int(len(chapters))
            result["n_books"] = int(chapters["book_id"].nunique())
            result["chapters_per_speaker"] = {
                "mean": round(float(chapters.groupby("reader_id").size().mean()), 2),
                "max": int(chapters.groupby("reader_id").size().max()),
            }

        # --- Metadata de audio real (exacta, sobre todos los archivos: solo lee headers) ---
        infos = [utils.get_audio_info(p) for p in audio_files]
        infos = [i for i in infos if i is not None]
        n_failed = len(audio_files) - len(infos)
        if n_failed:
            logger.warning("LibriSpeech: %d archivos no se pudieron leer", n_failed)

        durations = np.array([i["duration_sec"] for i in infos])
        samplerates = {i["samplerate"] for i in infos}
        channels = {i["channels"] for i in infos}

        result["audio_files_unreadable"] = n_failed
        result["total_duration_hours"] = round(float(durations.sum()) / 3600, 2)
        result["duration_sec_stats"] = {
            "mean": round(float(durations.mean()), 2),
            "median": round(float(np.median(durations)), 2),
            "min": round(float(durations.min()), 2),
            "max": round(float(durations.max()), 2),
        }
        result["samplerates_found"] = sorted(samplerates)
        result["channels_found"] = sorted(channels)

        # --- Calidad de audio sobre muestra determinista (decodificar todo sería costoso) ---
        sample = utils.sample_paths(audio_files, self.sample_size, seed=self.seed)
        rms_vals, clip_vals, silence_vals = [], [], []
        for p in sample:
            sig, sr = utils.load_audio(p)
            if sig is None:
                continue
            rms_vals.append(utils.compute_rms(sig))
            clip_vals.append(utils.compute_clipping_ratio(sig))
            silence_vals.append(utils.compute_silence_ratio(sig, sr))

        result["audio_quality_sample"] = {
            "n_sampled": len(sample),
            "rms_mean": round(float(np.nanmean(rms_vals)), 5) if rms_vals else None,
            "clipping_ratio_mean": round(float(np.nanmean(clip_vals)), 5) if clip_vals else None,
            "files_with_clipping_pct": round(100 * float(np.mean(np.array(clip_vals) > 0)), 2) if clip_vals else None,
            "silence_ratio_mean": round(float(np.nanmean(silence_vals)), 4) if silence_vals else None,
        }

        return result
