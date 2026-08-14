"""Compara el volumen y diversidad de los datasets disponibles contra la configuración
experimental reportada en Tan & Wang (2018), "A Convolutional Recurrent Neural Network
for Real-Time Speech Enhancement", Interspeech 2018 (paper incluido en docs/).

Los números de referencia (sección 3.1, "Experimental setup") se citan literalmente del
paper, no son estimaciones nuestras:

- Habla: WSJ0 SI-84, 7138 utterances, 83 hablantes (42 M / 41 F). 77 hablantes para
  entrenamiento, 6 (3 M / 3 F) reservados como hablantes no vistos.
- Ruido: 10 000 clips de una librería de efectos de sonido (sound-ideas.com), ~126 horas.
- Mixtures de entrenamiento: 320 000, ~500 horas totales. Se generan mezclando una
  utterance de habla al azar con un recorte de ruido al azar, a un SNR elegido al azar
  entre {-5,-4,-3,-2,-1,0} dB.
- Test: 2 tipos de ruido no vistos en entrenamiento (babble, cafetería, de una fuente
  distinta — Auditec CD), a SNR de -5 y -2 dB.
- Frecuencia de muestreo: 16 kHz.

Esta comparación NO entrena ni evalúa ningún modelo — solo dimensiona qué tan lejos o
cerca está el volumen/diversidad de nuestros datasets del setup que usó un paper de
referencia para lograr los resultados que reporta.
"""

TAN_WANG_2018 = {
    "citation": "Tan, K. & Wang, D.L. (2018). A Convolutional Recurrent Neural Network "
    "for Real-Time Speech Enhancement. Interspeech 2018, pp. 3229-3233.",
    "speech_corpus": "WSJ0 SI-84",
    "speech_utterances": 7138,
    "speech_speakers_total": 83,
    "speech_speakers_male": 42,
    "speech_speakers_female": 41,
    "speech_speakers_train": 77,
    "speech_speakers_held_out": 6,
    "speech_speakers_held_out_pct": round(100 * 6 / 83, 1),
    "noise_source": "sound-ideas.com (librería comercial de efectos de sonido)",
    "noise_clips": 10000,
    "noise_hours": 126,
    "training_mixtures": 320000,
    "training_mixtures_hours": 500,
    "training_snr_levels_db": [-5, -4, -3, -2, -1, 0],
    "test_noise_types": 2,
    "test_noise_names": ["babble", "cafeteria"],
    "test_noise_source": "Auditec CD (fuente distinta a la de entrenamiento, ruido no visto)",
    "test_snr_levels_db": [-5, -2],
    "sample_rate_hz": 16000,
}


def _ratio(ours, theirs):
    if not theirs:
        return None
    return round(ours / theirs, 3)


def compare_speech_volume(librispeech_result):
    if not librispeech_result.get("available"):
        return {"available": False}

    ref = TAN_WANG_2018
    n_utt = librispeech_result["n_audio_files"]
    n_spk = librispeech_result["n_speakers_on_disk"]

    return {
        "our_utterances": n_utt,
        "reference_utterances": ref["speech_utterances"],
        "utterances_ratio": _ratio(n_utt, ref["speech_utterances"]),
        "our_speakers": n_spk,
        "reference_speakers": ref["speech_speakers_total"],
        "speakers_ratio": _ratio(n_spk, ref["speech_speakers_total"]),
        "our_hours": librispeech_result.get("total_duration_hours"),
        "reference_hours": "no reportado explícitamente para el habla limpia sola "
        "(el paper solo reporta ~500h para las mixtures ya generadas)",
        "note": "LibriSpeech train-clean-100 tiene ~4x más utterances y ~3x más hablantes "
        "que el set usado en el paper de referencia: el volumen de habla no es un cuello "
        "de botella para esta etapa.",
    }


def compare_noise_volume(musan_result):
    if not musan_result.get("available"):
        return {"available": False}

    ref = TAN_WANG_2018
    noise_cat = musan_result["categories"].get("noise", {})
    n_noise_files = noise_cat.get("n_files", 0)
    n_noise_hours = noise_cat.get("total_duration_hours", 0.0)

    # Música y voz interferente de MUSAN también pueden actuar como distractores/ruido no
    # estacionario en un pipeline de speech enhancement, aunque el paper de referencia solo
    # usa ruidos "puros" de una librería de efectos. Se reportan ambas lecturas.
    all_categories_files = musan_result.get("n_audio_files_total", 0)
    all_categories_hours = musan_result.get("total_duration_hours", 0.0)

    return {
        "our_noise_only_files": n_noise_files,
        "our_noise_only_hours": n_noise_hours,
        "our_all_musan_categories_files": all_categories_files,
        "our_all_musan_categories_hours": all_categories_hours,
        "reference_noise_clips": ref["noise_clips"],
        "reference_noise_hours": ref["noise_hours"],
        "noise_files_ratio_pct": round(100 * _ratio(n_noise_files, ref["noise_clips"]), 1),
        "noise_hours_ratio_pct": round(100 * _ratio(n_noise_hours, ref["noise_hours"]), 1),
        "gap": "MUSAN noise/ tiene ~9% de los clips distintos y ~5% de las horas de ruido "
        "que usó el paper de referencia (930 vs 10 000 clips; 6.2h vs 126h). Aunque se puede "
        "generar cualquier cantidad de mixtures recortando y repitiendo esos 930 clips, la "
        "DIVERSIDAD de tipos de ruido —no la cantidad de mixtures— es la que queda "
        "subdimensionada frente al paper.",
    }


def estimate_mixture_capacity(librispeech_result, musan_result, snr_levels=6):
    """Capacidad combinatoria de generación de mixtures (habla x ruido x niveles de SNR),
    para contrastar con las 320 000 mixtures reportadas en el paper de referencia.

    Es una cota superior teórica (todas las combinaciones posibles), no una recomendación
    de cuántas mixtures generar: en la práctica conviene samplear, no enumerar exhaustivamente.
    """
    if not librispeech_result.get("available") or not musan_result.get("available"):
        return {"available": False}

    n_speech = librispeech_result["n_audio_files"]
    n_noise = musan_result["categories"].get("noise", {}).get("n_files", 0)
    combinatorial_capacity = n_speech * n_noise * snr_levels

    return {
        "n_speech_utterances": n_speech,
        "n_noise_clips": n_noise,
        "snr_levels_assumed": snr_levels,
        "combinatorial_capacity": combinatorial_capacity,
        "reference_training_mixtures": TAN_WANG_2018["training_mixtures"],
        "capacity_vs_reference_ratio": _ratio(combinatorial_capacity, TAN_WANG_2018["training_mixtures"]),
        "interpretation": "La capacidad combinatoria teórica supera ampliamente las 320 000 "
        "mixtures del paper — no hay problema de VOLUMEN de mixtures generables. El límite real "
        "es la diversidad de ruido de base (930 clips únicos vs 10 000), que determina cuánto "
        "puede generalizar un modelo entrenado con estas mixtures a ruido no visto en producción.",
    }


def compare_sample_rates(librispeech_result, musan_result, esc50_result):
    ref_sr = TAN_WANG_2018["sample_rate_hz"]
    found = {}
    if librispeech_result.get("available"):
        found["librispeech"] = librispeech_result.get("samplerates_found")
    if musan_result.get("available"):
        srs = set()
        for cat in musan_result["categories"].values():
            srs.update(cat.get("samplerates_found", []))
        found["musan"] = sorted(srs)
    if esc50_result.get("available"):
        found["esc50"] = esc50_result.get("samplerates_found")

    mismatches = {k: v for k, v in found.items() if v != [ref_sr]}
    return {
        "reference_sample_rate_hz": ref_sr,
        "sample_rates_found": found,
        "mismatches": mismatches,
        "note": "ESC-50 está a 44.1kHz mientras que LibriSpeech y MUSAN están a 16kHz "
        "(igual que el paper de referencia). ESC-50 requiere resampleo antes de poder "
        "combinarse con los otros dos en cualquier pipeline de mixtures."
        if mismatches
        else "Todos los datasets coinciden con el sample rate usado en el paper de referencia.",
    }


def build_literature_comparison(librispeech_result, musan_result, esc50_result):
    return {
        "reference": TAN_WANG_2018,
        "speech_volume": compare_speech_volume(librispeech_result),
        "noise_volume": compare_noise_volume(musan_result),
        "mixture_capacity": estimate_mixture_capacity(librispeech_result, musan_result),
        "sample_rates": compare_sample_rates(librispeech_result, musan_result, esc50_result),
    }
