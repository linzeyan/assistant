#!/bin/bash
# Drive one brief through Claude: boot an isolated backend on the Anthropic API inside a macOS
# sandbox, send the brief with drive.py, stop the backend, print what every run so far has cost.
#
#   ASSISTANT_ANTHROPIC_API_KEY=... ./run-claude.sh WORKSPACE BRIEF LABEL [SESSION]
#
#   WORKSPACE  directory the agent works in; use a git worktree you can throw away
#   BRIEF      file holding the message to send
#   LABEL      names the logs
#   SESSION    session name (default: LABEL); the same name continues that conversation
#
# Environment:
#   MODEL (claude-opus-5-6)   EFFORT (medium)   MAX_ITERS (100, the backend's ceiling)
#   BUDGET (50)      refuse to start once all runs in STATE have cost this many US dollars. It is
#                    checked before a turn, not during one, so the last turn can go past it
#   STATE            config, sessions, logs, spend (default ~/.cache/assistant-drive)
#   PORT (9984)      the sandboxed backend's port; your own backend keeps 9981
#   PREFACE          file sent ahead of the brief on the first turn of a session
#   SKILLS_DIR       extra skills directory for the agent
#   WRITE_PATHS      colon-separated paths the agent may also write to
#   DENY             newline-separated bash globs to refuse, on top of the built-in ones
#
# Containment is the sandbox profile, not the approval rules: a rule globs a whole command line, so
# allowing `cargo *` would also allow `cargo b; rm -rf ~`. Writes work only in the workspace, its
# git dir, STATE, tool caches, temp dirs and WRITE_PATHS; credential files cannot be read. The
# backend starts with a short list of environment variables, and the bash tool drops ASSISTANT_*,
# so commands the agent runs do not see the API key or the rest of your shell's secrets.
#
# Needs the [anthropic] extra in ../.venv (or PY).

set -u
WORKSPACE=$(cd "${1:-/nonexistent}" 2>/dev/null && pwd); BRIEF=${2:-}; LABEL=${3:-}; SESSION=${4:-$LABEL}
[ -n "$WORKSPACE" ] && [ -f "$BRIEF" ] && [ -n "$LABEL" ] || { sed -n '2,31p' "$0"; exit 2; }
[ -n "${ASSISTANT_ANTHROPIC_API_KEY:-}" ] || { echo "ASSISTANT_ANTHROPIC_API_KEY is not set" >&2; exit 2; }

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
PY=${PY:-$REPO/.venv/bin/python}
MODEL=${MODEL:-claude-opus-5-6}
EFFORT=${EFFORT:-medium}
MAX_ITERS=${MAX_ITERS:-100}
BUDGET=${BUDGET:-50}
STATE=${STATE:-$HOME/.cache/assistant-drive}
PORT=${PORT:-9984}
BASE=http://127.0.0.1:$PORT
mkdir -p "$STATE"/{cfg/assistant,data,logs,sessions,drive}

"$PY" "$HERE/api-spend.py" --budget "$BUDGET" "$STATE"/logs/*-server.log >"$STATE/logs/spend.txt" 2>/dev/null
if [ $? -eq 3 ]; then cat "$STATE/logs/spend.txt"; echo "refusing to start: budget reached" >&2; exit 3; fi
if lsof -ti "tcp:$PORT" -sTCP:LISTEN >/dev/null; then echo "port $PORT is in use" >&2; exit 2; fi

subpaths() { local p; for p in "$@"; do [ -n "$p" ] && printf '  (subpath "%s")\n' "$p"; done; }
GITDIR=$(cd "$WORKSPACE" && d=$(/usr/bin/git rev-parse --git-common-dir 2>/dev/null) && cd "$d" && pwd)
IFS=: read -ra extra <<<"${WRITE_PATHS:-}"
{
  printf '(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write*\n'
  subpaths "$WORKSPACE" "$GITDIR" "$STATE" ${extra[@]+"${extra[@]}"} \
    "$HOME/.cache" "$HOME/.cargo" "$HOME/.rustup" "$HOME/go" "$HOME/.npm" "$HOME/.docker" "$HOME/.orbstack" \
    "$HOME/.local/share/mise" "$HOME/.local/state/mise" "$HOME/.local/share/pnpm" "$HOME/Library/pnpm" \
    "$HOME/Library/Caches" "$HOME/Library/Developer" "$HOME/Library/org.swift.swiftpm" \
    /private/tmp /private/var/folders /dev
  printf ')\n(deny file-read* file-write*\n'
  subpaths "$HOME/.ssh" "$HOME/.aws" "$HOME/.gnupg" "$HOME/.kube" "$HOME/.config/gh" "$HOME/.config/assistant" \
    "$HOME/.config/anthropic" "$HOME/.local/share/assistant" "$HOME/Library/Keychains" \
    "$HOME/.netrc" "$HOME/.npmrc" "$HOME/.zshrc" "$HOME/.zsh_history" "$HOME/.bashrc" "$HOME/.bash_profile" \
    "$HOME/.claude.json" "$HOME/.claude/.credentials.json"
  printf ')\n'
} >"$STATE/sandbox.sb"

# Xcode wraps Swift macro plugins and script phases in sandboxes of their own, and macOS cannot nest
# them, so inside this one every build with a macro fails. This profile holds them instead.
cat >"$STATE/xcode.xcconfig" <<'XCCONFIG'
OTHER_SWIFT_FLAGS = $(inherited) -disable-sandbox
ENABLE_USER_SCRIPT_SANDBOXING = NO
XCCONFIG

rule() { printf "\n[[approval_rules]]\naction = '%s'\nresource = '%s'\ndecision = '%s'\n" "$1" "$2" "$3"; }
{
  cat <<TOML
backend_port = $PORT
model_backend = "anthropic"
anthropic_effort = "$EFFORT"
max_tool_iters = $MAX_ITERS
embed_memory = false
workspace_dir = "$WORKSPACE"
TOML
  [ -n "${SKILLS_DIR:-}" ] && printf 'project_skills_dir = "%s"\n' "$SKILLS_DIR"
  while IFS= read -r glob; do [ -n "$glob" ] && rule bash "$glob" deny; done <<<"${DENY:-}"
  for glob in '*git commit*' '*git push*' '*git tag*' '*git stash*' '*git reset*' '*git -C * commit*' \
    '*git -C * push*' '*git -C * tag *' '*sudo *'; do
    rule bash "$glob" deny
  done
  for tool in bash read_file write_file edit_file glob grep; do rule "$tool" '*' allow; done
} >"$STATE/cfg/assistant/config.toml"

stamp=$(date +%Y%m%d-%H%M%S)
run=$STATE/logs/$stamp-$LABEL
{ [ -n "${PREFACE:-}" ] && [ ! -f "$STATE/sessions/$SESSION" ] && cat "$PREFACE"; cat "$BRIEF"; } >"$run-brief.md"

(
  cd "$STATE" || exit 1
  export -n STATE REPO PY
  for v in $(compgen -e); do
    case $v in
      HOME | PATH | USER | LOGNAME | LANG | LC_ALL | LC_CTYPE | TMPDIR | SHELL | TERM | ASSISTANT_ANTHROPIC_API_KEY) ;;
      *) unset "$v" ;;
    esac
  done
  export XDG_CONFIG_HOME="$STATE/cfg" XDG_DATA_HOME="$STATE/data" PYTHONPATH="$REPO" PYTHONDONTWRITEBYTECODE=1
  export XCODE_XCCONFIG_FILE="$STATE/xcode.xcconfig"
  exec sandbox-exec -f "$STATE/sandbox.sb" "$PY" -c 'from assistant.main import run; run()'
) >"$run-server.log" 2>&1 &
server=$!
unset ASSISTANT_ANTHROPIC_API_KEY
trap 'kill "$server" 2>/dev/null; wait "$server" 2>/dev/null' EXIT

up=1
for _ in $(seq 60); do
  kill -0 "$server" 2>/dev/null || break
  curl -s -m 1 "$BASE/sessions" >/dev/null && { up=0; break; }
  sleep 1
done
if [ $up -ne 0 ]; then echo "the backend did not come up" >&2; tail -20 "$run-server.log" >&2; exit 1; fi

echo "transcript: $run-drive.log"
XDG_DATA_HOME="$STATE/data" "$PY" "$HERE/drive.py" --brief "$run-brief.md" --base "$BASE" \
  --workspace "$WORKSPACE" --label "$stamp-$LABEL" --model "$MODEL" --effort "$EFFORT" --max-iters "$MAX_ITERS" \
  --session-file "$STATE/sessions/$SESSION" --probe-limit 0 --out "$STATE/drive" 2>&1 | tee "$run-drive.log"
code=${PIPESTATUS[0]}
"$PY" "$HERE/api-spend.py" "$STATE"/logs/*-server.log
exit $code
