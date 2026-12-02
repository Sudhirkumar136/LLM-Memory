#!/bin/sh
# Install the local memory engine for Claude Code and Codex. Needs only Docker.
#
#   curl -fsSL https://raw.githubusercontent.com/Sudhirkumar136/LLM-Memory/main/install.sh | sh
#
# Optional environment variables:
#   LLM_MEMORY_HOME   install folder (default ~/.llm-memory)
#   WORKSPACE_DIR     folder that contains your projects (asked if not set)
#   LLM_MEMORY_MCP=0  skip registering the MCP server in Claude Code and Codex
set -eu

RAW="https://raw.githubusercontent.com/Sudhirkumar136/LLM-Memory/main"
DIR="${LLM_MEMORY_HOME:-$HOME/.llm-memory}"

say() { printf '==> %s\n' "$*"; }
die() { printf 'llm-memory install: %s\n' "$*" >&2; exit 1; }
ask() {
  # Read from the terminal even when this script is piped into sh.
  answer=""
  if [ -r /dev/tty ]; then
    printf '%s' "$1" > /dev/tty
    read -r answer < /dev/tty || answer=""
  fi
}

command -v docker >/dev/null 2>&1 || die "Docker is required: install Docker Desktop from https://docs.docker.com/get-docker/"
docker compose version >/dev/null 2>&1 || die "Docker Compose v2 is required (included in Docker Desktop)"
docker info >/dev/null 2>&1 || die "Docker is not running; start Docker Desktop and run this again"
command -v curl >/dev/null 2>&1 || die "curl is required"

say "Installing into $DIR"
mkdir -p "$DIR"
cd "$DIR"
for file in compose.yaml .env.example llm-memory; do
  curl -fsSL "$RAW/$file" -o "$file.download" || die "could not download $file"
  mv "$file.download" "$file"
done
chmod 755 llm-memory

if [ -f .env ]; then
  say "Keeping your existing settings in $DIR/.env"
else
  workspace="${WORKSPACE_DIR:-}"
  if [ -z "$workspace" ]; then
    default="$HOME/Projects"
    [ -d "$default" ] || default=""
    ask "Folder that contains your projects${default:+ [$default]}: "
    workspace="${answer:-$default}"
  fi
  [ -n "$workspace" ] || die "set WORKSPACE_DIR to the folder that contains your projects"
  case "$workspace" in "~"*) workspace="$HOME${workspace#\~}" ;; esac
  [ -d "$workspace" ] || die "$workspace is not a folder"
  workspace="$(cd "$workspace" && pwd -P)"
  sed "s#^WORKSPACE_DIR=.*#WORKSPACE_DIR=$workspace#" .env.example > .env
  chmod 600 .env
  say "Projects folder: $workspace (mounted read-only)"
fi

say "Pulling images"
docker compose pull --quiet
say "Starting; the first start downloads about 1.6 GB of models"
docker compose up -d

if [ "${LLM_MEMORY_MCP:-1}" != "0" ]; then
  if command -v claude >/dev/null 2>&1; then
    if claude mcp get local-memory >/dev/null 2>&1; then
      say "Claude Code already has a local-memory MCP server"
    else
      claude mcp add --scope user --transport stdio local-memory -- "$DIR/llm-memory" mcp >/dev/null
      say "Registered the MCP server in Claude Code (all projects)"
    fi
  fi
  if command -v codex >/dev/null 2>&1; then
    if codex mcp get local-memory >/dev/null 2>&1; then
      say "Codex already has a local-memory MCP server"
    else
      codex mcp add local-memory -- "$DIR/llm-memory" mcp >/dev/null
      say "Registered the MCP server in Codex (all projects)"
    fi
  fi
fi

cat <<EOF

Done. The memory engine is running and watches every project in your projects folder.

  Follow startup:   docker logs -f llm-memory
  Search memory:    $DIR/llm-memory search --project /path/to/project "query"
  Settings:         $DIR/.env  (apply with: cd $DIR && docker compose up -d)
  Update:           cd $DIR && docker compose pull && docker compose up -d
  Stop:             cd $DIR && docker compose down

Ask your agent to call memory_recover at the start of each session, for example
by adding a line to CLAUDE.md or AGENTS.md. Restart Claude Code and Codex to load
the new MCP server.
EOF
