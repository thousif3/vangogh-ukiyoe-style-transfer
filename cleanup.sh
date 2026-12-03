#!/usr/bin/env bash
# cleanup.sh: removes ONLY what the final project created on the GPU server. It was NOT run by the build.
# Everything the project creates lives inside this folder (venv, caches, datasets, checkpoints, results),
# so the script never touches anything outside it (Project 3 files, other folders, your home directory).
#
#   bash cleanup.sh            heavy files only: .venv, cache, data, checkpoints, checkpoints_quick  (keeps code, results, report)
#   bash cleanup.sh --all      the whole project folder (download final_project_submission.zip first!)
#
# It prints what it will delete with sizes and asks for the word "yes".
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Safety checks: must be the project folder, identified by its marker files.
if [ "$(basename "$HERE")" != "final_project" ] || [ ! -f "$HERE/MANIFEST.md" ] || [ ! -f "$HERE/final_project.ipynb" ]; then
  echo "Refusing to run: $HERE does not look like the final_project folder."; exit 1
fi
MODE="heavy"; [ "${1:-}" = "--all" ] && MODE="all"
if [ "$MODE" = "heavy" ]; then
  TARGETS=(".venv" "cache" "data" "checkpoints" "checkpoints_quick")
else
  TARGETS=("$HERE")
fi
echo "Mode: $MODE. This will delete:"
for t in "${TARGETS[@]}"; do
  p="$t"; [ "$MODE" = "heavy" ] && p="$HERE/$t"
  [ -e "$p" ] && du -sh "$p" || echo "  (not present) $p"
done
read -r -p 'Type "yes" to delete: ' ans
[ "$ans" = "yes" ] || { echo "Aborted, nothing deleted."; exit 0; }
for t in "${TARGETS[@]}"; do
  p="$t"; [ "$MODE" = "heavy" ] && p="$HERE/$t"
  [ -e "$p" ] && rm -rf -- "$p" && echo "deleted $p"
done
echo "Done. Note: pip and Hugging Face caches were set to live inside the project, so nothing else remains."
