#!/usr/bin/env bash
# Predictor setup: creates the data home and its secrets folder (mode 700) and PRINTS the commands for everything that is a
# secret or a decision of yours. Mechanism here, politics yours: it never writes a secret (no DSN, no token, no password),
# never sets a setting, a profile or a schedule, and never starts anything. Re-runnable.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: ./setup.sh [--home DIR] [--instance NAME] [--port N] [--dry-run] [-h]

  --home DIR        data home (default: PREDICTOR_HOME, else $FINNDAEMON_HOME/predictor, else ~/.predictor)
  --instance NAME   instance name (default: the program's own)
  --port N          API port (default 8708; 8808 for an instance named live)
  --dry-run         say what would be created, create nothing
  -h, --help        this text

Creates: <home>/ (mode 750) and <home>/secrets/ (mode 700). Prints: the commands for the PostgreSQL connection string, the tokens,
the settings, the profile and the timers. Writes no file with a secret in it.
USAGE
}

die() { echo "error: $*" >&2; exit 2; }
HOME_ARG=""; INSTANCE_ARG=""; PORT_ARG=""; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --home) [ $# -ge 2 ] || die "--home needs a directory"; HOME_ARG="$2"; shift ;;
    --instance) [ $# -ge 2 ] || die "--instance needs a name"; INSTANCE_ARG="$2"; shift ;;
    --port) [ $# -ge 2 ] || die "--port needs a number"; PORT_ARG="$2"; shift ;;
    --dry-run) DRY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PD_BIN="$ROOT/.venv/bin/predictor"
if [ "$DRY" -eq 0 ] && [ ! -x "$PD_BIN" ]; then
  echo "error: $PD_BIN not found; run ./install.sh first" >&2
  exit 1
fi

INSTANCE_RE='^[a-z][a-z0-9_-]{0,19}$'
if [ -n "$INSTANCE_ARG" ] && ! [[ "$INSTANCE_ARG" =~ $INSTANCE_RE ]]; then die "--instance '$INSTANCE_ARG' is not valid (a lowercase letter, then letters, digits, - or _; at most 20)"; fi
if [ -n "$PORT_ARG" ] && { ! [[ "$PORT_ARG" =~ ^[0-9]+$ ]] || [ "${#PORT_ARG}" -gt 5 ] || [ "$PORT_ARG" -gt 65535 ]; }; then die "--port must be a number from 0 to 65535"; fi

# the home, resolved the way the program does
if [ -n "$HOME_ARG" ]; then H="$HOME_ARG"
elif [ -n "${PREDICTOR_HOME:-}" ]; then H="$PREDICTOR_HOME"
elif [ -n "${FINNDAEMON_HOME:-}" ]; then H="$FINNDAEMON_HOME/predictor"
else H="$HOME/.predictor"; fi
case "$H" in "~"*) H="$HOME${H#\~}" ;; esac
case "$H" in /*) ;; *) H="$PWD/$H" ;; esac
SEC="$H/secrets"

G=()   # global CLI options, placed before the command
[ -n "$HOME_ARG" ] && G+=(--home "$HOME_ARG")
[ -n "$INSTANCE_ARG" ] && G+=(--instance "$INSTANCE_ARG")
[ -n "$PORT_ARG" ] && G+=(--port "$PORT_ARG")
CMD="$PD_BIN"; [ ${#G[@]} -gt 0 ] && CMD="$PD_BIN ${G[*]}"

if [ "$DRY" -eq 1 ]; then
  echo "dry run: would create $H (mode 750) and $SEC (mode 700); nothing else is written"
else
  ( umask 027; mkdir -p "$H" ); chmod 750 "$H"
  ( umask 077; mkdir -p "$SEC" ); chmod 700 "$SEC"
  echo "home:    $H (mode 750)"
  echo "secrets: $SEC (mode 700), empty: this script writes no secret"
fi

cat <<EOT

Next commands (you run them; each is yours to decide and none was run here):
  1. PostgreSQL role and database 'predictor' (created by the InfraSetup server profile, or by a DBA with scripts/create_pg_role.sql):
       sudo -u postgres psql -X -d postgres -v role=predictor -v dbname=predictor -v set_password=1 -f scripts/create_pg_role.sql
     Then put the connection string, one line, in $SEC/pg.dsn with mode 600. The program refuses a DSN file that is not mode 600
     and never prints it.
  2. Token files in $SEC (each mode 600; the CLIs write them with --file and never show them):
       hub.token          made at Registrar-Hub:  registrar --plane hub token create predictor --file $SEC/hub.token
       screener.token     made at the Screener:   screener tokens create predictor --scopes read --file $SEC/screener.token
     Tokens for readers of the Predictor (one per user, <user>.predictor) are made here, --ttl is required:
       $CMD tokens create NAME --ttl 30d --file PATH
  3. Settings: the owner's numbers and addresses have NO defaults and NO command to set them is specified yet (see the build report,
     question 1). Until they exist, 'predictor train' and 'predictor score' refuse (exit 4) and name the setting that is missing.
  4. The daemon:  $CMD serve  (foreground; the systemd unit runs it)
  5. Jobs: deploy/systemd has templates for train and score with NO schedule; the install adds a timer only for a calendar you give.
  Check:  $CMD status   and   $CMD doctor   (both read-only)
EOT
