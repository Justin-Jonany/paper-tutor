#!/usr/bin/env bash
# Start the tutor app and open the browser. The app launches and owns the llama-server (engine.py): it starts the model
# named here and the page's model menu can switch to another one.
#   ./start.sh            9B (default)
#   ./start.sh 27b        27B, with its draft model (multi-token-prediction speculative decoding); --no-mtp turns that off
#   options: --no-mtp  --mtp (accepted for the 27B, where it is the default; an error for the 9B)  --no-open
#            --context-dir DIR  --fixed-limit N (token limit of the fixed prompt; the app's own default if omitted)
# Env: LLAMA_PORT (8091)  TUTOR_PORT (8765)  CTX (40960)  FIXED_LIMIT (same as --fixed-limit)
#      MODELS_DIR (./models)  DATA_DIR (./data; the paper library is DATA_DIR/library)
# Ctrl-C stops the app, and the app stops the llama-server it started; nothing else is touched.
set -u
cd "$(dirname "$0")"
ROOT=$PWD

MODEL=9b; MTP=""; OPEN=1; CONTEXT_DIR="$ROOT/context"; FIXED_LIMIT=${FIXED_LIMIT:-}
while [ $# -gt 0 ]; do
  case "$1" in
    9b|27b) MODEL=$1 ;;
    --mtp) MTP=1 ;;
    --no-mtp) MTP=0 ;;
    --fixed-limit) shift; FIXED_LIMIT=${1:?--fixed-limit needs a number} ;;
    --no-open) OPEN=0 ;;
    --context-dir) shift; CONTEXT_DIR=${1:?--context-dir needs a path} ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (try ./start.sh --help)" >&2; exit 2 ;;
  esac
  shift
done
LLAMA_PORT=${LLAMA_PORT:-8091}; TUTOR_PORT=${TUTOR_PORT:-8765}; CTX=${CTX:-40960}
MODELS_DIR=${MODELS_DIR:-$ROOT/models}; DATA_DIR=${DATA_DIR:-$ROOT/data}

case $FIXED_LIMIT in *[!0-9]*) echo "--fixed-limit needs a whole number of tokens, not '$FIXED_LIMIT'" >&2; exit 2 ;; esac
if [ "$MODEL" = 9b ]; then
  [ "$MTP" = 1 ] && { echo "--mtp needs the 27B (there is no MTP file for the 9B)" >&2; exit 2; }
  MTP=0
else
  MTP=${MTP:-1}   # the 27B runs with its draft model unless --no-mtp says otherwise
fi
TUTOR_ARGS=(--model "$MODEL" --llama-port "$LLAMA_PORT" --models-dir "$MODELS_DIR" --log-dir "$ROOT/logs")
[ "$MTP" = 0 ] && [ "$MODEL" != 9b ] && TUTOR_ARGS+=(--no-draft)
[ -n "$FIXED_LIMIT" ] && TUTOR_ARGS+=(--fixed-limit "$FIXED_LIMIT")

# The app launches it, so it must be findable from here.
command -v llama-server >/dev/null || { echo "llama-server not found on PATH (brew install llama.cpp)" >&2; exit 1; }
# tutor.py needs PyMuPDF (to read PDFs), which only the project environment has.
command -v uv >/dev/null || { echo "uv not found on PATH (brew install uv); the app runs through it so PyMuPDF is available" >&2; exit 1; }

port_busy() { python3 -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1',$1))==0 else 1)"; }
for p in "$LLAMA_PORT" "$TUTOR_PORT"; do
  if port_busy "$p"; then
    echo "port $p is already in use, so I will not start there. Whatever holds it:" >&2
    lsof -nP -iTCP:"$p" -sTCP:LISTEN >&2 || true
    echo "I never stop processes I did not start. Stop it yourself, or set LLAMA_PORT / TUTOR_PORT." >&2
    exit 1
  fi
done
others=$(pgrep -fl llama-server || true)
[ -n "$others" ] && echo "note: other llama-server processes are running (left alone, but they use memory):" && echo "$others"

mkdir -p "$ROOT/logs"
PID=""
cleanup() {
  trap '' INT TERM EXIT
  [ -n "$PID" ] && kill "$PID" 2>/dev/null
  [ -n "$PID" ] && wait "$PID" 2>/dev/null   # the app stops the llama-server it launched before it exits
  echo "stopped what this script started."
}
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

echo "starting the app with the $MODEL model (draft model: $([ "$MTP" = 1 ] && echo on || echo off)); it loads in the background, log logs/llama.log"
uv run --locked --no-dev python "$ROOT/tutor.py" --port "$TUTOR_PORT" --ctx "$CTX" \
  --context-dir "$CONTEXT_DIR" --data-dir "$DATA_DIR" "${TUTOR_ARGS[@]}" --quiet >"$ROOT/logs/tutor.log" 2>&1 &
PID=$!
for i in $(seq 1 60); do   # uv may still be installing packages on a first run
  kill -0 "$PID" 2>/dev/null || { echo "tutor.py exited:" >&2; cat "$ROOT/logs/tutor.log" >&2; exit 1; }
  curl -s -o /dev/null "http://127.0.0.1:$TUTOR_PORT/" && break
  sleep 1
  [ "$i" = 60 ] && { echo "tutor.py is not listening on port $TUTOR_PORT after 60 s; see logs/tutor.log" >&2; exit 1; }
done

URL="http://127.0.0.1:$TUTOR_PORT/"
echo "ready: $URL   (Ctrl-C to stop; the model menu in the chat shows the model loading)"
if [ -z "$(find "$DATA_DIR/library" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1)" ]; then
  [ "$DATA_DIR" = "$ROOT/data" ] && WHERE="" || WHERE=" --data-dir '$DATA_DIR'"
  echo "the library is empty. Add papers with: uv run python library.py add papers/*.pdf$WHERE"
fi
[ $OPEN = 1 ] && open "$URL"
wait "$PID"
