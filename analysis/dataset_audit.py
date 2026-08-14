#!/usr/bin/env python3
"""Punto de entrada de la auditoría exploratoria de datasets.

Detecta qué datasets están disponibles en data/raw/, corre el análisis específico de
cada uno, arma la comparación contra la literatura de referencia, y genera:
  - reports/dataset_audit_report.json  (todos los números)
  - reports/figures/*.png              (gráficos comparativos)
  - resumen formateado en consola

Uso:
    python -m analysis.dataset_audit [--sample-size N] [--data-root DIR] [--output-dir DIR]
"""

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin display en este entorno
import matplotlib.pyplot as plt
from tabulate import tabulate

from analysis.esc50_specific import ESC50Analyzer
from analysis.librispeech_specific import LibriSpeechAnalyzer
from analysis.literature_comparison import build_literature_comparison
from analysis.musan_specific import MusanAnalyzer
from analysis.utils import SEED

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("dataset_audit")

DEFAULT_DATA_ROOT = Path("data/raw")
DEFAULT_OUTPUT_DIR = Path("reports")
DEFAULT_SAMPLE_SIZE = 300


def detect_datasets(data_root):
    return {
        "librispeech": (data_root / "LibriSpeech" / "train-clean-100").is_dir(),
        "musan": (data_root / "musan").is_dir(),
        "esc50": (data_root / "ESC-50" / "audio").is_dir(),
    }


def run_audit(data_root, sample_size=DEFAULT_SAMPLE_SIZE, seed=SEED):
    availability = detect_datasets(data_root)
    logger.info("Datasets detectados: %s", availability)

    results = {}

    if availability["librispeech"]:
        logger.info("Analizando LibriSpeech...")
        results["librispeech"] = LibriSpeechAnalyzer(
            data_root / "LibriSpeech", sample_size=sample_size, seed=seed
        ).analyze()
    else:
        logger.warning("LibriSpeech no encontrado en %s, se omite", data_root)
        results["librispeech"] = {"available": False}

    if availability["musan"]:
        logger.info("Analizando MUSAN...")
        results["musan"] = MusanAnalyzer(
            data_root / "musan", sample_size=sample_size, seed=seed
        ).analyze()
    else:
        logger.warning("MUSAN no encontrado en %s, se omite", data_root)
        results["musan"] = {"available": False}

    if availability["esc50"]:
        logger.info("Analizando ESC-50...")
        results["esc50"] = ESC50Analyzer(
            data_root / "ESC-50", sample_size=sample_size, seed=seed
        ).analyze()
    else:
        logger.warning("ESC-50 no encontrado en %s, se omite", data_root)
        results["esc50"] = {"available": False}

    logger.info("Armando comparación con literatura (Tan & Wang 2018)...")
    results["literature_comparison"] = build_literature_comparison(
        results["librispeech"], results["musan"], results["esc50"]
    )

    results["meta"] = {
        "sample_size": sample_size,
        "seed": seed,
        "data_root": str(data_root),
        "datasets_available": availability,
    }

    return results


# ─────────────────────────── Gráficos ───────────────────────────

def _dataset_hours(results):
    hours = {}
    if results["librispeech"].get("available"):
        hours["LibriSpeech"] = results["librispeech"]["total_duration_hours"]
    if results["musan"].get("available"):
        for cat, stats in results["musan"]["categories"].items():
            hours[f"MUSAN/{cat}"] = stats["total_duration_hours"]
    if results["esc50"].get("available"):
        hours["ESC-50"] = results["esc50"]["total_duration_hours"]
    return hours


def plot_duration_comparison(results, out_dir):
    hours = _dataset_hours(results)
    if not hours:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(hours.keys(), hours.values(), color="#4C72B0")
    ax.set_ylabel("Horas de audio")
    ax.set_title("Volumen de audio disponible por dataset/categoría")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_dir / "01_duration_comparison.png", dpi=150)
    plt.close(fig)


def plot_librispeech_demographics(results, out_dir):
    libri = results["librispeech"]
    if not libri.get("available") or "gender_counts" not in libri:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    genders = libri["gender_counts"]
    axes[0].bar(genders.keys(), genders.values(), color=["#DD8452", "#4C72B0"])
    axes[0].set_title("LibriSpeech: hablantes por género")
    axes[0].set_ylabel("Cantidad de hablantes")

    stats = libri["speaker_minutes"]
    axes[1].bar(
        ["min", "media", "mediana", "max"],
        [stats["min"], stats["mean"], stats["median"], stats["max"]],
        color="#55A868",
    )
    axes[1].set_title("LibriSpeech: minutos grabados por hablante")
    axes[1].set_ylabel("Minutos")

    fig.tight_layout()
    fig.savefig(out_dir / "02_librispeech_demographics.png", dpi=150)
    plt.close(fig)


def plot_musan_subcategories(results, out_dir):
    musan = results["musan"]
    if not musan.get("available"):
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=False)
    for ax, (cat, stats) in zip(axes, musan["categories"].items()):
        subcats = stats["subcategories"]
        ax.bar(subcats.keys(), [v["total_duration_hours"] for v in subcats.values()], color="#8172B2")
        ax.set_title(f"MUSAN/{cat}")
        ax.set_ylabel("Horas")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("MUSAN: horas de audio por subcategoría (fuente de origen)")
    fig.tight_layout()
    fig.savefig(out_dir / "03_musan_subcategories.png", dpi=150)
    plt.close(fig)


def plot_esc50_macro_categories(results, out_dir):
    esc50 = results["esc50"]
    if not esc50.get("available"):
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    macro = esc50["macro_categories"]
    ax.bar(macro.keys(), macro.values(), color="#C44E52")
    ax.set_title("ESC-50: clips por macrocategoría (50 clases finas agrupadas en 5)")
    ax.set_ylabel("Cantidad de clips")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out_dir / "04_esc50_macro_categories.png", dpi=150)
    plt.close(fig)


def plot_quality_metrics(results, out_dir):
    rows = []
    if results["librispeech"].get("available"):
        q = results["librispeech"]["audio_quality_sample"]
        rows.append(("LibriSpeech", q))
    if results["musan"].get("available"):
        for cat, stats in results["musan"]["categories"].items():
            rows.append((f"MUSAN/{cat}", stats["audio_quality_sample"]))
    if results["esc50"].get("available"):
        rows.append(("ESC-50", results["esc50"]["audio_quality_sample"]))

    rows = [(name, q) for name, q in rows if q.get("rms_mean") is not None]
    if not rows:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    names = [r[0] for r in rows]

    axes[0].bar(names, [r[1]["rms_mean"] for r in rows], color="#4C72B0")
    axes[0].set_title("RMS medio (muestra determinista, seed=42)")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].bar(names, [100 * (r[1]["silence_ratio_mean"] or 0) for r in rows], color="#55A868")
    axes[1].set_title("% de silencio estimado (muestra)")
    axes[1].set_ylabel("%")
    axes[1].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(out_dir / "05_quality_metrics_comparison.png", dpi=150)
    plt.close(fig)


def generate_figures(results, output_dir):
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_duration_comparison(results, figures_dir)
    plot_librispeech_demographics(results, figures_dir)
    plot_musan_subcategories(results, figures_dir)
    plot_esc50_macro_categories(results, figures_dir)
    plot_quality_metrics(results, figures_dir)
    logger.info("Gráficos guardados en %s", figures_dir)


# ─────────────────────────── Consola ───────────────────────────

def print_console_summary(results):
    print("\n" + "=" * 70)
    print("  AUDITORÍA DE DATASETS — RESUMEN")
    print("=" * 70)

    rows = []
    for name, key in [("LibriSpeech", "librispeech"), ("MUSAN", "musan"), ("ESC-50", "esc50")]:
        r = results[key]
        if not r.get("available"):
            rows.append((name, "NO DISPONIBLE", "-", "-"))
            continue
        n_files = r.get("n_audio_files") or r.get("n_audio_files_total")
        hours = r.get("total_duration_hours")
        unreadable = r.get("audio_files_unreadable", r.get("n_files_unreadable", 0))
        rows.append((name, n_files, f"{hours} h", unreadable))

    print("\n" + tabulate(rows, headers=["Dataset", "Archivos", "Duración total", "Ilegibles"], tablefmt="simple"))

    lit = results["literature_comparison"]
    print("\n--- Comparación vs. Tan & Wang (2018) ---")
    if lit["speech_volume"].get("available") is not False:
        sv = lit["speech_volume"]
        print(f"Habla: {sv['our_utterances']} utterances propias vs {sv['reference_utterances']} del paper "
              f"({sv['utterances_ratio']}x). Hablantes: {sv['our_speakers']} vs {sv['reference_speakers']} "
              f"({sv['speakers_ratio']}x).")
    if lit["noise_volume"].get("available") is not False:
        nv = lit["noise_volume"]
        print(f"Ruido: {nv['our_noise_only_files']} clips propios vs {nv['reference_noise_clips']} del paper "
              f"({nv['noise_files_ratio_pct']}%). Horas: {nv['our_noise_only_hours']}h vs "
              f"{nv['reference_noise_hours']}h ({nv['noise_hours_ratio_pct']}%).")
        print(f"  -> {nv['gap']}")
    sr = lit["sample_rates"]
    if sr.get("mismatches"):
        print(f"Sample rates: MISMATCH detectado -> {sr['mismatches']}")
        print(f"  -> {sr['note']}")

    print("\n" + "=" * 70 + "\n")


# ─────────────────────────── Main ───────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    results = run_audit(args.data_root, sample_size=args.sample_size, seed=SEED)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "dataset_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    logger.info("Reporte JSON guardado en %s", report_path)

    generate_figures(results, args.output_dir)
    print_console_summary(results)

    logger.info("Auditoría completa en %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
