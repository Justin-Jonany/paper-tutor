#!/usr/bin/env bash
# Start llama-server on a Qwen model plus the tutor app, open the browser.
#   ./start.sh            9B (default)
#   ./start.sh 27b        27B, with its draft model (multi-token-prediction speculative decoding); --no-mtp turns that off
#   options: --no-mtp  --mtp (accepted for the 27B, where it is the default; an error for the 9B)  --no-open
#            --context-dir DIR  --fixed-limit N (token limit of the fixed prompt; the app's own default if omitted)
# Env: LLAMA_PORT (8091)  TUTOR_PORT (8765)  CTX (40960)  FIXED_LIMIT (same as --fixed-limit)
#      MODELS_DIR (./models)  DATA_DIR (./data; the paper library is DATA_DIR/library)
# Ctrl-C stops only the processes this script started.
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
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (try ./start.sh --help)" >&2; exit 2 ;;
  esac
  shift
done
LLAMA_PORT=${LLAMA_PORT:-8091}; TUTOR_PORT=${TUTOR_PORT:-8765}; CTX=${CTX:-40960}
MODELS_DIR=${MODELS_DIR:-$ROOT/models}; DATA_DIR=${DATA_DIR:-$ROOT/data}

if [ "$MODEL" = 9b ]; then
  GGUF="$HOME/.cache/klavis-models/Qwen3.5-9B-Q4_K_M.gguf"; DRAFT=""
else
  GGUF="$MODELS_DIR/Qwen3.8-27B-UD-IQ3_S.gguf"; DRAFT="$MODELS_DIR/mtp-Qwen3.8-27B-Q4_0.gguf"
fi
case $FIXED_LIMIT in *[!0-9]*) echo "--fixed-limit needs a whole number of tokens, not '$FIXED_LIMIT'" >&2; exit 2 ;; esac
if [ "$MODEL" = 9b ]; then
  [ "$MTP" = 1 ] && { echo "--mtp needs the 27B (there is no MTP file for the 9B)" >&2; exit 2; }
  MTP=0
else
  MTP=${MTP:-1}   # the 27B runs with its draft model unless --no-mtp says otherwise
fi
TUTOR_ARGS=()
[ -n "$FIXED_LIMIT" ] && TUTOR_ARGS+=(--fixed-limit "$FIXED_LIMIT")

command -v llama-server >/dev/null || { echo "llama-server not found on PATH (brew install llama.cpp)" >&2; exit 1; }
# tutor.py needs PyMuPDF (to read PDFs), which only the project environment has.
command -v uv >/dev/null || { echo "uv not found on PATH (brew install uv); the app runs through it so PyMuPDF is available" >&2; exit 1; }

# Is $1 a complete GGUF? Parses the header and checks the file reaches the end of the last tensor.
check_gguf() {
  python3 - "$1" <<'PY'
import struct, sys, os
path = sys.argv[1]
if not os.path.isfile(path):
    sys.exit(f"missing: {path}")
size = os.path.getsize(path)
# (elements per block, bytes per block) by ggml type id
T = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),9:(32,36),10:(256,84),11:(256,110),
     12:(256,144),13:(256,176),14:(256,210),15:(256,292),16:(256,66),17:(256,74),18:(256,98),19:(256,50),
     20:(32,18),21:(256,110),22:(256,82),23:(256,136),24:(1,1),25:(1,2),26:(1,4),27:(1,8),28:(1,8),
     29:(256,56),30:(1,2)}
SCALAR = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
try:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit(f"not a GGUF file: {path}")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        def rd(fmt):
            n = struct.calcsize(fmt); b = f.read(n)
            if len(b) < n: raise EOFError
            return struct.unpack(fmt, b)
        def rstr():
            (n,) = rd("<Q"); b = f.read(n)
            if len(b) < n: raise EOFError
            return b
        def skip(t):
            if t == 8: rstr()
            elif t == 9:
                (et,) = rd("<I"); (n,) = rd("<Q")
                for _ in range(n): skip(et)
            else:
                if f.read(SCALAR[t]) is None or f.tell() > size: raise EOFError
        align = 32
        for _ in range(nkv):
            k = rstr(); (t,) = rd("<I")
            if k == b"general.alignment" and t == 4: (align,) = rd("<I")
            else: skip(t)
        end = 0
        for _ in range(nt):
            rstr(); (nd,) = rd("<I"); dims = rd(f"<{nd}Q"); (ty,) = rd("<I"); (off,) = rd("<Q")
            if ty not in T: sys.exit(f"unknown tensor type {ty}; cannot verify size of {path}")
            n = 1
            for d in dims: n *= d
            blk, by = T[ty]
            end = max(end, off + n // blk * by)
        start = (f.tell() + align - 1) // align * align
except (EOFError, struct.error):
    sys.exit(f"incomplete GGUF (header cut off, {size/1e9:.2f} GB on disk): {path}")
need = start + end
if size < need:
    sys.exit(f"incomplete GGUF: {size/1e9:.2f} of {need/1e9:.2f} GB downloaded: {path}")
PY
}

check_gguf "$GGUF" || { echo "cannot start the $MODEL model (see above)" >&2; exit 1; }
if [ $MTP = 1 ]; then
  check_gguf "$DRAFT" || { echo "cannot use the draft model (see above); start with --no-mtp" >&2; exit 1; }
fi
[ -d "$CONTEXT_DIR" ] || { echo "context dir not found: $CONTEXT_DIR" >&2; exit 1; }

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
PIDS=()
cleanup() {
  trap '' INT TERM EXIT
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill "$pid" 2>/dev/null; done
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && wait "$pid" 2>/dev/null; done
  echo "stopped what this script started."
}
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

ARGS=(-m "$GGUF" --host 127.0.0.1 --port "$LLAMA_PORT" -c "$CTX" -np 1 --reasoning off --jinja)
[ $MTP = 1 ] && ARGS+=(--spec-type draft-mtp -md "$DRAFT")
echo "starting llama-server ($MODEL, mtp=$MTP) on 127.0.0.1:$LLAMA_PORT, log logs/llama.log"
llama-server "${ARGS[@]}" >"$ROOT/logs/llama.log" 2>&1 &
PIDS+=($!)

for i in $(seq 1 240); do
  kill -0 "${PIDS[0]}" 2>/dev/null || { echo "llama-server exited; last log lines:" >&2; tail -15 "$ROOT/logs/llama.log" >&2; exit 1; }
  curl -sf "http://127.0.0.1:$LLAMA_PORT/health" >/dev/null 2>&1 && break
  sleep 1
  [ "$i" = 240 ] && { echo "llama-server not ready after 240 s; see logs/llama.log" >&2; exit 1; }
done

uv run --locked --no-dev python "$ROOT/tutor.py" --engine "http://127.0.0.1:$LLAMA_PORT" --port "$TUTOR_PORT" --ctx "$CTX" \
  --context-dir "$CONTEXT_DIR" --data-dir "$DATA_DIR" ${TUTOR_ARGS[@]+"${TUTOR_ARGS[@]}"} --quiet >"$ROOT/logs/tutor.log" 2>&1 &
PIDS+=($!)
for i in $(seq 1 60); do   # uv may still be installing packages on a first run
  kill -0 "${PIDS[1]}" 2>/dev/null || { echo "tutor.py exited:" >&2; cat "$ROOT/logs/tutor.log" >&2; exit 1; }
  curl -s -o /dev/null "http://127.0.0.1:$TUTOR_PORT/" && break
  sleep 1
  [ "$i" = 60 ] && { echo "tutor.py is not listening on port $TUTOR_PORT after 60 s; see logs/tutor.log" >&2; exit 1; }
done

URL="http://127.0.0.1:$TUTOR_PORT/"
echo "ready: $URL   (Ctrl-C to stop)"
if [ -z "$(find "$DATA_DIR/library" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1)" ]; then
  [ "$DATA_DIR" = "$ROOT/data" ] && WHERE="" || WHERE=" --data-dir '$DATA_DIR'"
  echo "the library is empty. Add papers with: uv run python library.py add papers/*.pdf$WHERE"
fi
[ $OPEN = 1 ] && open "$URL"
wait "${PIDS[1]}"
