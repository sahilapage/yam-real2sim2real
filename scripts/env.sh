# source this first: puts the three code folders on the Python path
if [ -n "$BASH_SOURCE" ]; then HERE="$BASH_SOURCE"; else HERE="$0"; fi
ROOT="$(cd "$(dirname "$HERE")/.." && pwd)"
export PYTHONPATH="$ROOT/sim:$ROOT/learning:$ROOT/deploy" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$(uname)" = Linux ]; then export MUJOCO_GL=egl; fi
