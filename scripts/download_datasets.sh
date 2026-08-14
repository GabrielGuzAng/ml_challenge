#!/bin/bash
#
# scripts/download_datasets.sh
#
# Descarga los tres datasets del proyecto:
#   - LibriSpeech train-clean-100 (~6.3 GB)
#   - MUSAN (~11 GB)
#   - ESC-50 (~600 MB)
#
# Verifica hashes SHA-256 tras descarga.
# Descomprime en data/raw/ manteniendo estructura original.
# Es idempotente: no re-descarga si el archivo ya existe y su hash coincide.
#
# USO:
#     bash scripts/download_datasets.sh
#
# Requiere: wget, tar, unzip, sha256sum

set -e  # Exit on any error
set -u  # Error on undefined variable

# ─── Configuración ───
DATA_DIR="data/raw"
CHECKSUMS_DIR="data/checksums"
REQUIRED_SPACE_GB=25  # 18 GB descarga + margen para descomprimir

# URLs oficiales
LIBRISPEECH_URL="https://www.openslr.org/resources/12/train-clean-100.tar.gz"
MUSAN_URL="https://www.openslr.org/resources/17/musan.tar.gz"
ESC50_URL="https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"

# Hashes SHA-256 esperados (calculados desde fuentes oficiales, verificados 2026-08-14)
# IMPORTANTE: estos hashes se documentan aquí para reproducibilidad
LIBRISPEECH_SHA256="d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2"
MUSAN_SHA256="86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1"
# ESC-50 se descarga desde GitHub como ZIP del master branch,
# el hash puede cambiar si el branch avanza. Documentamos el hash del ZIP
# y el commit de master al momento de la descarga para trazabilidad.
ESC50_SHA256="805afc618aff80eff0641d51311647871fead5807da68bb18e43a27db47a79ce"
ESC50_COMMIT="33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"  # HEAD de master, 2026-08-14

# ─── Colores para output ───
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'  # No color

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[✓]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[⚠]${NC} $1"
}

log_error() {
    echo -e "${RED}[✗]${NC} $1"
}

# ─── Verificaciones previas ───
check_requirements() {
    log_info "Verificando herramientas requeridas..."
    for cmd in wget tar unzip sha256sum; do
        if ! command -v "$cmd" &> /dev/null; then
            log_error "Falta el comando: $cmd"
            log_error "Instalar con: sudo apt-get install $cmd"
            exit 1
        fi
    done
    log_success "Todas las herramientas están disponibles"
}

check_disk_space() {
    log_info "Verificando espacio en disco..."
    
    # Obtener espacio disponible en GB del directorio actual
    available_gb=$(df -BG . | awk 'NR==2 {print $4}' | sed 's/G//')
    
    if [ "$available_gb" -lt "$REQUIRED_SPACE_GB" ]; then
        log_error "Espacio insuficiente: ${available_gb} GB disponibles, se requieren ${REQUIRED_SPACE_GB} GB"
        exit 1
    fi
    
    log_success "Espacio disponible: ${available_gb} GB (requerido: ${REQUIRED_SPACE_GB} GB)"
}

# ─── Descarga con verificación ───
download_with_verify() {
    local url=$1
    local filename=$2
    local expected_sha256=$3
    local dest_dir=$4
    
    local filepath="${dest_dir}/${filename}"
    
    # Si ya existe con hash correcto, skip
    if [ -f "$filepath" ]; then
        log_info "Archivo ya existe: $filename. Verificando hash..."
        local current_hash=$(sha256sum "$filepath" | awk '{print $1}')
        
        if [ "$current_hash" == "$expected_sha256" ]; then
            log_success "Hash correcto, se salta descarga"
            return 0
        else
            log_warning "Hash no coincide, re-descargando..."
            rm "$filepath"
        fi
    fi
    
    # Descargar con retry automático
    log_info "Descargando $filename desde $url..."
    wget --continue --tries=3 --timeout=30 -O "$filepath" "$url"
    
    # Verificar hash
    log_info "Verificando integridad de $filename..."
    local current_hash=$(sha256sum "$filepath" | awk '{print $1}')
    
    if [ "$current_hash" != "$expected_sha256" ]; then
        log_error "Hash no coincide para $filename"
        log_error "Esperado: $expected_sha256"
        log_error "Obtenido: $current_hash"
        exit 1
    fi
    
    log_success "Hash verificado: $filename"
}

# ─── Descarga de LibriSpeech ───
download_librispeech() {
    log_info "═══ LIBRISPEECH train-clean-100 ═══"
    
    if [ -d "${DATA_DIR}/LibriSpeech/train-clean-100" ]; then
        log_success "LibriSpeech ya está descomprimido, se salta"
        return 0
    fi
    
    mkdir -p "$DATA_DIR"
    download_with_verify "$LIBRISPEECH_URL" "train-clean-100.tar.gz" "$LIBRISPEECH_SHA256" "$DATA_DIR"
    
    log_info "Descomprimiendo LibriSpeech..."
    tar -xzf "${DATA_DIR}/train-clean-100.tar.gz" -C "$DATA_DIR"
    
    log_info "Eliminando archivo comprimido para ahorrar espacio..."
    rm "${DATA_DIR}/train-clean-100.tar.gz"
    
    log_success "LibriSpeech listo en ${DATA_DIR}/LibriSpeech/"
}

# ─── Descarga de MUSAN ───
download_musan() {
    log_info "═══ MUSAN ═══"
    
    if [ -d "${DATA_DIR}/musan" ]; then
        log_success "MUSAN ya está descomprimido, se salta"
        return 0
    fi
    
    mkdir -p "$DATA_DIR"
    download_with_verify "$MUSAN_URL" "musan.tar.gz" "$MUSAN_SHA256" "$DATA_DIR"
    
    log_info "Descomprimiendo MUSAN (puede tardar varios minutos)..."
    tar -xzf "${DATA_DIR}/musan.tar.gz" -C "$DATA_DIR"
    
    log_info "Eliminando archivo comprimido para ahorrar espacio..."
    rm "${DATA_DIR}/musan.tar.gz"
    
    log_success "MUSAN listo en ${DATA_DIR}/musan/"
}

# ─── Descarga de ESC-50 ───
download_esc50() {
    log_info "═══ ESC-50 ═══"
    
    if [ -d "${DATA_DIR}/ESC-50-master" ]; then
        log_success "ESC-50 ya está descomprimido, se salta"
        return 0
    fi
    
    mkdir -p "$DATA_DIR"
    download_with_verify "$ESC50_URL" "ESC-50-master.zip" "$ESC50_SHA256" "$DATA_DIR"

    log_info "Descomprimiendo ESC-50..."
    unzip -q "${DATA_DIR}/ESC-50-master.zip" -d "$DATA_DIR"
    
    log_info "Eliminando archivo comprimido..."
    rm "${DATA_DIR}/ESC-50-master.zip"
    
    # Renombrar para consistencia
    if [ -d "${DATA_DIR}/ESC-50-master" ] && [ ! -d "${DATA_DIR}/ESC-50" ]; then
        mv "${DATA_DIR}/ESC-50-master" "${DATA_DIR}/ESC-50"
    fi
    
    log_success "ESC-50 listo en ${DATA_DIR}/ESC-50/"
}

# ─── Reporte final ───
final_report() {
    log_info "═══ RESUMEN DE DESCARGA ═══"
    
    if [ -d "${DATA_DIR}/LibriSpeech" ]; then
        local n_libri=$(find "${DATA_DIR}/LibriSpeech/train-clean-100" -name "*.flac" | wc -l)
        local size_libri=$(du -sh "${DATA_DIR}/LibriSpeech" | cut -f1)
        log_success "LibriSpeech: $n_libri archivos FLAC, $size_libri en disco"
    fi
    
    if [ -d "${DATA_DIR}/musan" ]; then
        local n_musan=$(find "${DATA_DIR}/musan" -name "*.wav" | wc -l)
        local size_musan=$(du -sh "${DATA_DIR}/musan" | cut -f1)
        log_success "MUSAN: $n_musan archivos WAV, $size_musan en disco"
    fi
    
    if [ -d "${DATA_DIR}/ESC-50" ]; then
        local n_esc=$(find "${DATA_DIR}/ESC-50/audio" -name "*.wav" 2>/dev/null | wc -l)
        local size_esc=$(du -sh "${DATA_DIR}/ESC-50" | cut -f1)
        log_success "ESC-50: $n_esc archivos WAV, $size_esc en disco"
    fi
    
    local total_size=$(du -sh "${DATA_DIR}" | cut -f1)
    log_info "Total en disco: $total_size"
    log_success "Datasets listos para análisis. Ejecutar: python -m analysis.dataset_audit"
}

# ─── Main ───
main() {
    log_info "═══════════════════════════════════════════════════"
    log_info "  Descarga de datasets — TP Dataset Analysis"
    log_info "═══════════════════════════════════════════════════"
    
    check_requirements
    check_disk_space
    
    download_librispeech
    download_musan
    download_esc50
    
    final_report
}

main "$@"
