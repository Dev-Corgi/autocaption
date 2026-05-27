#!/bin/bash
# WhisperX 전사+정렬 → JSON → 구두점 복원 → SRT 재조립
# rebuild-srt 모드: 기존 JSON만 SRT로 재조립
set -euo pipefail

PIPELINE_DIR="/opt/pipeline"
OUTPUT_DIR="${WHISPERX_OUTPUT_DIR:-/data}"

if [ "${1:-}" = "rebuild-srt" ]; then
  JSON="${2:?JSON path required}"
  SRT="${3:-${JSON%.json}.srt}"
  echo "▶  JSON → SRT 재조립: $(basename "$JSON")"
  exec python "$PIPELINE_DIR/srt_rebuild.py" "$JSON" "$SRT"
fi

MEDIA="${1:?media file required}"
shift

echo "▶  WhisperX 전사+정렬 (JSON only)…"
whisperx "$MEDIA" "$@" --output_format json --output_dir "$OUTPUT_DIR"

STEM="$(basename "$MEDIA")"
STEM="${STEM%.*}"
JSON="$OUTPUT_DIR/$STEM.json"
SRT="$OUTPUT_DIR/$STEM.srt"

if [ ! -f "$JSON" ]; then
  echo "✗  JSON 없음: $JSON" >&2
  exit 1
fi

echo "▶  구두점 복원 + 자막 큐 재조립…"
python "$PIPELINE_DIR/srt_rebuild.py" "$JSON" "$SRT"
echo "✓  SRT 생성: $SRT"
