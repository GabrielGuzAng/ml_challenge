"""Análisis específico de MUSAN: conteo y duración por categoría (music/noise/speech)
y por subcategoría (fuente de origen: fma, free-sound, librivox, etc.), más calidad de
audio sobre una muestra determinista.

Nota: MUSAN incluye archivos ANNOTATIONS por subcategoría (p.ej. género musical,
presencia de voz en música) que no se parsean acá por no aportar al análisis de
volumen/calidad — queda como trabajo pendiente si se necesita filtrar música con voz.
"""

import logging
from pathlib import Path

import numpy as np

from analysis import utils

logger = logging.getLogger("dataset_audit")

CATEGORIES = ("music", "noise", "speech")
MAX_DECODE_SECONDS = 30  # ver docstring de utils.load_audio


class MusanAnalyzer:
    def __init__(self, root, sample_size=300, seed=42):
        self.root = Path(root)
        self.sample_size = sample_size
        self.seed = seed

    def is_available(self):
        return self.root.is_dir() and any((self.root / c).is_dir() for c in CATEGORIES)

    def list_audio_files(self, category=None):
        cats = [category] if category else CATEGORIES
        files = []
        for c in cats:
            cat_dir = self.root / c
            if cat_dir.is_dir():
                files.extend(sorted(cat_dir.rglob("*.wav")))
        return files

    def _subcategories(self, category):
        cat_dir = self.root / category
        if not cat_dir.is_dir():
            return []
        return sorted(p.name for p in cat_dir.iterdir() if p.is_dir())

    def analyze(self):
        if not self.is_available():
            return {"available": False}

        result = {"available": True, "categories": {}}
        all_sample_rms, all_sample_clip, all_sample_silence = [], [], []
        total_files = 0

        for category in CATEGORIES:
            cat_dir = self.root / category
            if not cat_dir.is_dir():
                continue

            files = self.list_audio_files(category)
            total_files += len(files)

            infos = [utils.get_audio_info(p) for p in files]
            infos = [i for i in infos if i is not None]
            n_failed = len(files) - len(infos)

            durations = np.array([i["duration_sec"] for i in infos]) if infos else np.array([])
            samplerates = sorted({i["samplerate"] for i in infos})

            # Desglose por subcategoría (fuente de origen: fma, free-sound, librivox, ...)
            subcats = {}
            for sub in self._subcategories(category):
                sub_files = sorted((cat_dir / sub).glob("*.wav"))
                sub_infos = [utils.get_audio_info(p) for p in sub_files if utils.get_audio_info(p)]
                sub_durations = np.array([i["duration_sec"] for i in sub_infos]) if sub_infos else np.array([])
                subcats[sub] = {
                    "n_files": len(sub_files),
                    "total_duration_hours": round(float(sub_durations.sum()) / 3600, 3) if sub_durations.size else 0.0,
                }

            sample = utils.sample_paths(files, self.sample_size, seed=self.seed)
            rms_vals, clip_vals, silence_vals = [], [], []
            for p in sample:
                sig, sr = utils.load_audio(p, max_seconds=MAX_DECODE_SECONDS)
                if sig is None:
                    continue
                rms_vals.append(utils.compute_rms(sig))
                clip_vals.append(utils.compute_clipping_ratio(sig))
                silence_vals.append(utils.compute_silence_ratio(sig, sr))

            all_sample_rms.extend(rms_vals)
            all_sample_clip.extend(clip_vals)
            all_sample_silence.extend(silence_vals)

            result["categories"][category] = {
                "n_files": len(files),
                "n_files_unreadable": n_failed,
                "total_duration_hours": round(float(durations.sum()) / 3600, 2) if durations.size else 0.0,
                "duration_sec_stats": {
                    "mean": round(float(durations.mean()), 2),
                    "median": round(float(np.median(durations)), 2),
                    "min": round(float(durations.min()), 2),
                    "max": round(float(durations.max()), 2),
                } if durations.size else None,
                "samplerates_found": samplerates,
                "n_subcategories": len(subcats),
                "subcategories": subcats,
                "audio_quality_sample": {
                    "n_sampled": len(sample),
                    "rms_mean": round(float(np.nanmean(rms_vals)), 5) if rms_vals else None,
                    "clipping_ratio_mean": round(float(np.nanmean(clip_vals)), 5) if clip_vals else None,
                    "silence_ratio_mean": round(float(np.nanmean(silence_vals)), 4) if silence_vals else None,
                },
            }

        result["n_audio_files_total"] = total_files
        result["total_duration_hours"] = round(
            sum(c["total_duration_hours"] for c in result["categories"].values()), 2
        )
        return result
