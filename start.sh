#!/usr/bin/env bash
# Start the tutor app and open the browser. The app launches and owns the llama-server (engine.py): it starts the model
# named here and the page's model menu can switch to another one.
#   ./start.sh            9B (default)
#   ./start.sh 27b        27B, with its draft model (multi-token-prediction speculative decoding); --no-mtp turns that off
#   options: --no-mtp  --mtp (accepted for the 27B, where it is the default; an error for the 9B)  --no-open
#            --no-meaning-search (search by words only; no second llama-server for the embedding model)
#            --context-dir DIR  --fixed-limit N (token limit of the fixed prompt; the app's own default if omitted)
#            --context whole|lean|auto (what is always in the prompt: the whole paper, a short overview
#              with tools for the rest, or auto (default): whole, and lean only for a paper that does not fit)
#            --engine-cache-mib N (MiB of llama-server's own prompt cache; default: 0 = off; the word `default` = llama-server's own default)
# Env: LLAMA_PORT (8091)  TUTOR_PORT (8765)  CTX (40960)  FIXED_LIMIT (same as --fixed-limit)  ENGINE_CACHE_MIB (same as --engine-cache-mib)
#      READY_TIMEOUT (300; seconds to wait for the model to load before giving up)
#      MODELS_DIR (./models)  DATA_DIR (./data; the paper library is DATA_DIR/library)
# "ready" is printed only once the model is loaded; if it fails to load the reason and the end of its log are shown,
# what this script started is stopped and the exit code is 1.
# Ctrl-C stops the app, and the app stops the llama-server it started; nothing else is touched.
set -u
cd "$(dirname "$0")"
ROOT=$PWD

MODEL=9b; MTP=""; OPEN=1; MEANING=on; CONTEXT_DIR="$ROOT/context"; FIXED_LIMIT=${FIXED_LIMIT:-}
CACHE_MIB=${ENGINE_CACHE_MIB:-}
CONTEXT=""
while [ $# -gt 0 ]; do
  case "$1" in
    9b|27b) MODEL=$1 ;;
    --mtp) MTP=1 ;;
    --no-mtp) MTP=0 ;;
    --fixed-limit) shift; FIXED_LIMIT=${1:?--fixed-limit needs a number} ;;
    --engine-cache-mib) shift; CACHE_MIB=${1:?--engine-cache-mib needs a number} ;;
    --context) shift; CONTEXT=${1:?--context needs whole, lean or auto} ;;
    --no-open) OPEN=0 ;;
    --context-dir) shift; CONTEXT_DIR=${1:?--context-dir needs a path} ;;
    --no-meaning-search) MEANING=off ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (try ./start.sh --help)" >&2; exit 2 ;;
  esac
  shift
done
LLAMA_PORT=${LLAMA_PORT:-8091}; TUTOR_PORT=${TUTOR_PORT:-8765}; CTX=${CTX:-40960}
MODELS_DIR=${MODELS_DIR:-$ROOT/models}; DATA_DIR=${DATA_DIR:-$ROOT/data}; READY_TIMEOUT=${READY_TIMEOUT:-300}

[ -d "$CONTEXT_DIR" ] || { echo "--context-dir: no such folder: $CONTEXT_DIR" >&2; exit 1; }

case $FIXED_LIMIT in *[!0-9]*) echo "--fixed-limit needs a whole number of tokens, not '$FIXED_LIMIT'" >&2; exit 2 ;; esac
case $CONTEXT in ""|whole|lean|auto) ;; *) echo "--context needs whole, lean or auto, not '$CONTEXT'" >&2; exit 2 ;; esac
case $CACHE_MIB in default) ;; *[!0-9]*) echo "--engine-cache-mib needs a whole number of MiB or 'default', not '$CACHE_MIB'" >&2; exit 2 ;; esac
if [ "$MODEL" = 9b ]; then
  [ "$MTP" = 1 ] && { echo "--mtp needs the 27B (there is no MTP file for the 9B)" >&2; exit 2; }
  MTP=0
else
  MTP=${MTP:-1}   # the 27B runs with its draft model unless --no-mtp says otherwise
fi
TUTOR_ARGS=(--model "$MODEL" --llama-port "$LLAMA_PORT" --models-dir "$MODELS_DIR" --log-dir "$ROOT/logs")
[ "$MTP" = 0 ] && [ "$MODEL" != 9b ] && TUTOR_ARGS+=(--no-draft)
[ -n "$FIXED_LIMIT" ] && TUTOR_ARGS+=(--fixed-limit "$FIXED_LIMIT")
[ -n "$CONTEXT" ] && TUTOR_ARGS+=(--context "$CONTEXT")
[ -n "$CACHE_MIB" ] && TUTOR_ARGS+=(--engine-cache-mib "$CACHE_MIB")
[ "$MEANING" = off ] && TUTOR_ARGS+=(--meaning-search off)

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

echo "starting the app with the $MODEL model (draft model asked for: $([ "$MTP" = 1 ] && echo yes || echo no)); it loads in the background (log logs/llama-$MODEL.log), and I wait for it"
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
# The app answers before the model is loaded, so "ready" waits for GET /api/models to say nothing is loading.
loading_state() { python3 -c 'import json,sys
try: d = json.load(sys.stdin)
except ValueError: sys.exit(3)
print("loading" if d.get("loading") else "done")'; }
# Prints what was really loaded (or why nothing was) from the /api/models body in $BODY; exit 0 if a model is loaded.
what_loaded() { BODY="$body" python3 -c 'import json,os,sys
d = json.loads(os.environ["BODY"]); want, asked_draft = sys.argv[1], sys.argv[2] == "1"
by_id = {m["id"]: m for m in d["models"]}
if not d.get("loaded"):
    m = by_id.get(want, {})
    why = m.get("reason") or d.get("message") or "no reason was given"
    print("the " + want + " model is not loaded: " + why)
    for line in m.get("log") or []:
        print("    " + line)
    sys.exit(1)
m = by_id[d["loaded"]]; f = m["features"]
draft = "on" if f["draft"]["on"] else "off"
pictures = "on" if f["vision"]["on"] else "off"
print("loaded: " + m["label"] + "; draft model: " + draft + "; pictures: " + pictures)
s = d.get("search") or {}
print("search by meaning: " + s.get("meaning", "off") + (" (" + s["why"] + ")" if s.get("why") else ""))
if asked_draft and not f["draft"]["on"]:
    print("WARNING: the draft model was asked for but is NOT used, so answers will be slower. " + (f["draft"]["note"] or "The app gave no reason."))' "$MODEL" "$MTP"; }

T0=$SECONDS; body=""
while :; do
  kill -0 "$PID" 2>/dev/null || { echo "tutor.py exited while the model was loading:" >&2; cat "$ROOT/logs/tutor.log" >&2; exit 1; }
  body=$(curl -s -m 5 "${URL}api/models" || true)
  [ "$(printf %s "$body" | loading_state 2>/dev/null)" = done ] && break
  waited=$((SECONDS - T0))
  if [ "$waited" -ge "$READY_TIMEOUT" ]; then
    echo "the $MODEL model is still loading after $waited s, so I give up (READY_TIMEOUT=$READY_TIMEOUT). End of its log:" >&2
    tail -n 15 "$ROOT/logs/llama-$MODEL.log" 2>/dev/null >&2
    exit 1   # the exit trap stops the app, which stops the llama-server it started
  fi
  [ $((waited % 10)) = 0 ] && [ "$waited" -gt 0 ] && echo "loading the $MODEL model... $waited s"
  sleep 1
done
if ! report=$(what_loaded); then
  echo "$report" >&2
  echo "nothing is ready; stopping what this script started." >&2
  exit 1
fi
echo "$report"
echo "ready after $((SECONDS - T0)) s: $URL   (Ctrl-C to stop; the model menu in the chat can switch models)"
if [ -z "$(find "$DATA_DIR/library" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1)" ]; then
  [ "$DATA_DIR" = "$ROOT/data" ] && WHERE="" || WHERE=" --data-dir '$DATA_DIR'"
  echo "the library is empty. Add papers with: uv run python library.py add papers/*.pdf$WHERE"
fi
[ $OPEN = 1 ] && open "$URL"
wait "$PID"
