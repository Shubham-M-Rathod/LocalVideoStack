#!/usr/bin/env bash
# VeloSlab: Extract keyframes from video at 0.5 fps using FFmpeg
# Usage: ./scripts/extract_keyframes.sh <video_file> <output_dir>
set -euo pipefail

VIDEO_FILE="${1:?Usage: $0 <video_file> <output_dir>}"
OUTPUT_DIR="${2:?Usage: $0 <video_file> <output_dir>}"

mkdir -p "$OUTPUT_DIR"
VIDEO_ID=$(basename "$VIDEO_FILE" | sed 's/\.[^.]*$//')

echo "Extracting keyframes from: $VIDEO_FILE"
echo "Output directory: $OUTPUT_DIR/$VIDEO_ID/"

ffmpeg -i "$VIDEO_FILE" \
  -vf "fps=0.5" \
  -q:v 2 \
  "$OUTPUT_DIR/${VIDEO_ID}/frame_%06d.jpg"

echo "Done. Frames saved to $OUTPUT_DIR/$VIDEO_ID/"
echo "Frame count: $(ls "$OUTPUT_DIR/$VIDEO_ID/" | wc -l)"
