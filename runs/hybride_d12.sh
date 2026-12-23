#!/bin/bash
#SBATCH --partition=prod40
#SBATCH --gres=gpu:nvidia_a100_3g.40gb:1
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Attention hybride sur le d12 : trois runs comparables a d12-run1 (meme nombre de pas : 1680).
#   ref2    : d12 d'origine relance (mesure le bruit entre deux runs identiques)
#   gate    : d12 + Gated Attention (porte de sortie sur l'attention)
#   hybride : d12 hybride a la Qwen3.5 (couches D D D L : 3 Gated DeltaNet puis 1 attention complete) + porte
# Usage (depuis le dossier du depot) :
#   mkdir -p logs
#   sbatch --job-name=hyb runs/hybride_d12.sh ref2 gate hybride
# Un run termine laisse un fichier DONE : relancer la meme commande saute les runs deja finis.

cd "$SLURM_SUBMIT_DIR"
. /raid/home/projects/llm-exploration-2026/nanochat/.venv/bin/activate # venv du groupe, non modifie
export PYTHONPATH="$HOME/fla_pkgs:$PYTHONPATH"                         # fla-core, installe a part
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"                       # donnees et tokenizer du groupe

COMMON="--depth=12 --num-iterations=1680 --device-batch-size=32 --save-every=-1 --eval-every=250"

for name in "$@"; do
  case "$name" in
    ref2)           FLAGS="" ;;
    gate)           FLAGS="--attn-gate" ;;
    hybride)        FLAGS="--window-pattern=DDDL --attn-gate" ;;
    hybride-nogate) FLAGS="--window-pattern=DDDL" ;;
    *) echo "configuration inconnue : $name"; continue ;;
  esac
  TAG="d12-$name"
  CKPT="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
  if [ -f "$CKPT/DONE" ]; then echo "$TAG deja termine"; continue; fi
  echo "===== DEBUT $TAG ($FLAGS) $(date) ====="
  python -m scripts.base_train $COMMON --model-tag="$TAG" $FLAGS && touch "$CKPT/DONE"
  echo "===== FIN $TAG $(date) ====="
done
