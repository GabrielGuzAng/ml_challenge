# Análisis Exploratorio de Datasets

**Autor**: Gabriel Guzmán  


---

## Objetivo

Evaluar la viabilidad de tres datasets recibidos del proyecto anterior (LibriSpeech train-clean-100, MUSAN, ESC-50) para el desarrollo de un modelo de speech enhancement supervisado, **antes** de invertir tiempo en entrenamiento. El análisis identifica: volumen disponible vs requerido según literatura de referencia, riesgos técnicos y de compliance, y decisiones metodológicas necesarias antes del modelado.

---

## Instrucciones de ejecución

### Requisitos
- Python 3.10+
- 25 GB libres en disco (para descarga y descompresión de datasets)
- Sin GPU necesaria

### Setup

```bash
# Clonar y entrar
git clone <repo-url>
cd tp-dataset-analysis

# Entorno virtual
python -m venv .venv
source .venv/bin/activate

# Dependencias
pip install -r requirements.txt

# Descarga de datasets (~45 min según conexión)
bash scripts/download_datasets.sh


# Ejecutar auditoría completa (~5 min)
bash scripts/run_full_audit.sh
```

### Salidas generadas




---

## Datasets analizados

| Dataset | Tamaño | Contenido | Sample rate | Licencia |
|---------|--------|-----------|-------------|----------|
| LibriSpeech train-clean-100 | ~30 GB | 100.6 h voz limpia en inglés, 251 hablantes | 16 kHz | Dominio público |
| MUSAN | ~11 GB | 109 h audio ambiental (music/noise/speech) | 16 kHz | CC BY 4.0 |
| ESC-50 | ~600 MB | 2000 clips ambientales en 50 categorías | 44.1 kHz | CC BY-NC ⚠️ |

**Fuentes**: OpenSLR (LibriSpeech, MUSAN) y GitHub (ESC-50). Hashes SHA-256 documentados en `data/checksums/expected_hashes.txt`.

---

## Hallazgos principales

### Del análisis exploratorio

1. **Volumen de habla suficiente**: LibriSpeech aporta 100.6 h y 251 hablantes, ~4× las utterances y ~3× los hablantes usados en Tan & Wang (2018), paper de referencia para arquitecturas causales de speech enhancement.

2. **Diversidad de ruido subdimensionada**: MUSAN/noise tiene 930 clips (9.3%) y 6.2 h (4.9%) de lo que usó el paper base (10.000 clips, 126 h). No es problema de volumen (capacidad combinatoria de mixtures = 159M, muy superior a las 320k del paper), sino de **diversidad de tipos de ruido** para generalización.

3. **Balance demográfico bueno**: LibriSpeech tiene 50.2% M / 49.8% F, sin sesgo por género.

4. **Integridad total**: 0 archivos corruptos en los tres datasets (100% legibles).

5. **Mismatch de sample rate**: ESC-50 a 44.1 kHz vs 16 kHz del resto. Requiere resampling en preprocesamiento.

6. **Silencio elevado en LibriSpeech** (30% del tiempo): esperado por naturaleza de audiolibros. Considerar en generación de mixtures (VAD o filtrado).

### De la comparación con literatura

| Dimensión | Disponible | Referencia (Tan & Wang 2018) | Ratio |
|-----------|-----------|-------------------------------|-------|
| Utterances de habla | 28.539 | 7.138 | ✅ 4.0× |
| Hablantes | 251 | 83 | ✅ 3.0× |
| Clips únicos de ruido | 930 | 10.000 | ⚠️ 0.09× |
| Horas de ruido | 6.23 h | 126 h | ⚠️ 0.05× |
| Capacidad combinatoria de mixtures | 159M | 320k | ✅ 497× |
| Sample rate | 16/44.1 kHz | 16 kHz | ⚠️ Mismatch parcial |

---

## Decisiones tomadas

1. **Análisis de los tres datasets**, no uno solo. Speech enhancement requiere pares (noisy, clean); sin analizar noise no puede evaluarse viabilidad del pipeline completo. Cada dataset aporta riesgos independientes.

2. **Uso de datasets raw**, no procesados. Permite analizar decisiones de preparación (SNR, split, augmentation) que un processed ya tiene incorporadas. Además garantiza reproducibilidad por terceros (fuentes públicas).

3. **Sin frameworks de deep learning** (torch, tensorflow). El análisis exploratorio requiere solo lectura de audio, análisis numérico y visualización. Reducir dependencias es buena práctica y refleja el scope real.

4. **Muestra determinista de 300 archivos por dataset** para métricas de calidad (RMS, clipping, silencio). Metadata exacta sobre 100% (solo lectura de headers).

5. **Comparación explícita con Tan & Wang 2018** como paper de referencia del dominio. Fundamenta cuantitativamente los hallazgos de "suficiente" o "insuficiente" volumen/diversidad.

6. **ESC-50 se mantiene en el análisis** a pesar del mismatch de sample rate. El resampling es un paso estándar de preprocesamiento; ESC-50 aporta 2000 clips de diversidad categórica que MUSAN no cubre.

---

## Riesgos identificados (top 5)

Análisis completo cuantificado en `reports/dataset_audit_report.json`.

| ID | Riesgo | Severidad | Mitigación propuesta |
|----|--------|-----------|----------------------|
| R1 | Diversidad de ruido insuficiente (~9% de referencia) | 🔴 Alto | Combinar MUSAN + ESC-50 + data augmentation |
| R5 | ESC-50 licencia CC BY-NC prohíbe uso comercial | 🔴 Alto | Excluir de training si destino es comercial |
| R8 | Elección de rango SNR determina viabilidad | 🔴 Crítico | Adoptar rango de literatura [-5, 0] dB, reportar por bucket |
| R9 | Test set no representativo de despliegue | 🔴 Crítico | Sellar test set, reservar hablantes 100% no vistos |
| R10 | Métricas objetivas vs percepción real | 🔴 Alto | Múltiples métricas + auditoría auditiva sobre muestra |

---

## Límites conocidos

- **Alcance restringido a análisis pre-modelado**: no se evalúa qué arquitectura de modelo usar, ni se implementa el pipeline de mixture generation. Ambos son trabajo posterior al análisis.
- **Muestra de calidad limitada a 300 archivos por dataset**: métricas de RMS, clipping y silencio son estadísticamente representativas pero no exhaustivas.
- **Análisis de riesgo cualitativo**: matriz probabilidad × impacto sin estimación cuantitativa en horas de trabajo.
- **No incluye análisis de bias demográfico regional** (acentos, edades) más allá de género.
- **Comparación con literatura restringida a Tan & Wang 2018**: papers más recientes (DeepFilterNet 2022/2025, RNNoise 2018) usan datasets distintos y no se cubren en la comparación cuantitativa.

---

## Problemas pendientes

1. **Decisión sobre ESC-50**: usar (aceptando restricción NC) vs descartar (perder 2000 clips de diversidad). Requiere definir destino final del modelo (investigación vs comercial).

2. **Definición de SNR range**: el paper base usa [-5, 0] dB. Ampliar a [-5, 15] dB cubre más escenarios pero puede diluir métricas globales.

3. **Estrategia de balanceo de categorías de ruido**: MUSAN tiene 2 subcategorías dentro de `noise/`; ESC-50 tiene 50 categorías finas. Balancear en generación de mixtures es decisión abierta.

4. **Split reproducible**: definir splits train/val/test por hablante (no por utterance) para evitar data leakage.

5. **Sellado del test set**: hash SHA-256 y metadata trazable, decisión sobre cantidad de pares y balance por SNR.

6. **Evaluación de fuentes complementarias**: DNS Challenge (Microsoft) aportaría 200+ horas de ruido si se necesita elevar diversidad.

---


## Referencias

- Tan, K. & Wang, D.L. (2018). *A Convolutional Recurrent Neural Network for Real-Time Speech Enhancement*. Interspeech 2018.
- Panayotov et al. (2015). *Librispeech: An ASR corpus based on public domain audio books*. ICASSP.
- Snyder et al. (2015). *MUSAN: A Music, Speech, and Noise Corpus*. arXiv:1510.08484.
- Piczak (2015). *ESC: Dataset for Environmental Sound Classification*. ACM Multimedia.