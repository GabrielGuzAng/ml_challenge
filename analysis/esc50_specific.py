"""Análisis específico de ESC-50: balance de las 50 categorías finas (meta/esc50.csv),
agrupamiento en las 5 macrocategorías documentadas oficialmente, folds de validación
cruzada, subconjunto ESC-10, y calidad de audio sobre una muestra determinista.

Las 5 macrocategorías y su rango de `target` están documentadas en el README del
dataset (github.com/karolpiczak/ESC-50): cada macrocategoría agrupa 10 categorías finas
consecutivas por diseño del propio dataset, no es una inferencia nuestra.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import utils

logger = logging.getLogger("dataset_audit")

MACRO_CATEGORIES = {
    "animals": range(0, 10),
    "natural_soundscapes_water": range(10, 20),
    "human_non_speech": range(20, 30),
    "interior_domestic": range(30, 40),
    "exterior_urban": range(40, 50),
}


def _macro_category(target):
    for name, targets in MACRO_CATEGORIES.items():
        if target in targets:
            return name
    return "unknown"


class ESC50Analyzer:
    def __init__(self, root, sample_size=300, seed=42):
        self.root = Path(root)
        self.audio_dir = self.root / "audio"
        self.meta_path = self.root / "meta" / "esc50.csv"
        self.sample_size = sample_size
        self.seed = seed

    def is_available(self):
        return self.audio_dir.is_dir() and self.meta_path.is_file()

    def load_metadata(self):
        df = pd.read_csv(self.meta_path)
        df["macro_category"] = df["target"].apply(_macro_category)
        return df

    def analyze(self):
        if not self.is_available():
            return {"available": False}

        meta = self.load_metadata()
        audio_files = sorted(self.audio_dir.glob("*.wav"))

        result = {
            "available": True,
            "n_audio_files": len(audio_files),
            "n_rows_metadata": len(meta),
            "n_fine_categories": int(meta["category"].nunique()),
            "n_folds": int(meta["fold"].nunique()),
        }

        # --- Balance de categorías finas: ESC-50 está diseñado para 40 clips exactos por clase ---
        category_counts = meta["category"].value_counts()
        result["fine_category_balance"] = {
            "expected_per_category": 40,
            "min": int(category_counts.min()),
            "max": int(category_counts.max()),
            "is_perfectly_balanced": bool(category_counts.min() == category_counts.max() == 40),
        }

        # --- Macrocategorías ---
        macro_counts = meta["macro_category"].value_counts().to_dict()
        result["macro_categories"] = {k: int(v) for k, v in macro_counts.items()}

        # --- Folds (para cross-validation, ya vienen preasignados por el dataset) ---
        fold_counts = meta["fold"].value_counts().sort_index().to_dict()
        result["fold_balance"] = {int(k): int(v) for k, v in fold_counts.items()}

        # --- Subconjunto ESC-10 (10 categorías curadas, subset "fácil" del dataset) ---
        esc10 = meta[meta["esc10"] == True]  # noqa: E712 (columna es bool real, no comparar con `is`)
        result["esc10_subset"] = {
            "n_clips": int(len(esc10)),
            "n_categories": int(esc10["category"].nunique()),
            "categories": sorted(esc10["category"].unique().tolist()),
        }

        # --- Metadata de audio real (exacta sobre todos los archivos) ---
        infos = [utils.get_audio_info(p) for p in audio_files]
        infos = [i for i in infos if i is not None]
        n_failed = len(audio_files) - len(infos)

        durations = np.array([i["duration_sec"] for i in infos]) if infos else np.array([])
        samplerates = sorted({i["samplerate"] for i in infos})

        result["audio_files_unreadable"] = n_failed
        result["total_duration_hours"] = round(float(durations.sum()) / 3600, 3) if durations.size else 0.0
        result["duration_sec_stats"] = {
            "mean": round(float(durations.mean()), 2),
            "min": round(float(durations.min()), 2),
            "max": round(float(durations.max()), 2),
        } if durations.size else None
        result["samplerates_found"] = samplerates
        result["all_clips_5_seconds"] = bool(durations.size and np.allclose(durations, 5.0, atol=0.05))

        # --- Calidad de audio sobre muestra determinista ---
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
            "silence_ratio_mean": round(float(np.nanmean(silence_vals)), 4) if silence_vals else None,
        }

        return result
