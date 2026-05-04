#!/usr/bin/env bash
# Resume a Codex session when watched run artifacts change.
#
# Intended for cron, systemd timers, or lightweight SLURM follow-up jobs. The
# first invocation records a baseline and does not resume Codex.

set -euo pipefail

ORIGINAL_ARGS=("$@")
SESSION_ID=""
STATE_DIR="results/test_runs/codex_resume_watch"
MIN_INTERVAL_SECONDS=3600
CODEX_BIN="${CODEX_BIN:-codex}"
REPO_DIR="$(pwd)"
MESSAGE=""
DRY_RUN=0
METADATA_ONLY=0
POLL_SECONDS=0
DETACH=0
WATCH_FILES=()
JOB_IDS=()
RESUME_ON_COMPLETION=0

usage() {
  cat <<'USAGE'
Usage:
  scripts/resume_codex_on_state_change.sh --session-id ID [options] FILE...

Options:
  --session-id ID              Codex session UUID or thread name to resume.
  --watch-file FILE            File to watch; may be repeated. Positional FILEs also work.
  --job-id ID                  SLURM job id to watch through sacct/squeue; may be repeated.
  --resume-on-completion       Resume only when a watched SLURM job reaches a terminal state.
  --message TEXT               Extra short message for the /goal resume prompt.
  --state-dir DIR              State/lock/log directory. Default: results/test_runs/codex_resume_watch
  --min-interval-seconds N     Minimum seconds between resume calls. Default: 3600
  --repo-dir DIR               Directory from which to run codex exec resume. Default: current dir.
  --codex-bin PATH             Codex executable. Default: codex
  --metadata-only              Detect changes from exists/size/mtime/type only, without hashing.
  --poll-seconds N             Keep polling every N seconds; exits after one successful resume.
  --detach                     Start the polling watcher with nohup and return immediately.
  --dry-run                    Print what would happen without writing state or resuming.
  -h, --help                   Show this help.

Example:
  scripts/resume_codex_on_state_change.sh \
    --session-id 019df159-1168-7ed0-81bf-630ade79311a \
    --job-id 7658406 \
    --resume-on-completion \
    --message "Check csf_ant_replay_recent_7658406_0.err for updates." \
    results/slurm_logs/csf_ant_replay_recent_7658406_0.err
USAGE
}

while (($#)); do
  case "$1" in
    --session-id)
      SESSION_ID="${2:?Missing value for --session-id}"
      shift 2
      ;;
    --watch-file)
      WATCH_FILES+=("${2:?Missing value for --watch-file}")
      shift 2
      ;;
    --job-id)
      JOB_IDS+=("${2:?Missing value for --job-id}")
      shift 2
      ;;
    --resume-on-completion)
      RESUME_ON_COMPLETION=1
      shift
      ;;
    --message)
      MESSAGE="${2:?Missing value for --message}"
      shift 2
      ;;
    --state-dir)
      STATE_DIR="${2:?Missing value for --state-dir}"
      shift 2
      ;;
    --min-interval-seconds)
      MIN_INTERVAL_SECONDS="${2:?Missing value for --min-interval-seconds}"
      shift 2
      ;;
    --repo-dir)
      REPO_DIR="${2:?Missing value for --repo-dir}"
      shift 2
      ;;
    --codex-bin)
      CODEX_BIN="${2:?Missing value for --codex-bin}"
      shift 2
      ;;
    --metadata-only)
      METADATA_ONLY=1
      shift
      ;;
    --poll-seconds)
      POLL_SECONDS="${2:?Missing value for --poll-seconds}"
      shift 2
      ;;
    --detach)
      DETACH=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while (($#)); do
        WATCH_FILES+=("$1")
        shift
      done
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      WATCH_FILES+=("$1")
      shift
      ;;
  esac
done

if [[ -z "${SESSION_ID}" ]]; then
  echo "Missing required --session-id." >&2
  usage >&2
  exit 2
fi

if ((${#WATCH_FILES[@]} == 0 && ${#JOB_IDS[@]} == 0)); then
  echo "At least one watched file or --job-id is required." >&2
  usage >&2
  exit 2
fi

if ((RESUME_ON_COMPLETION)) && ((${#JOB_IDS[@]} == 0)); then
  echo "--resume-on-completion requires at least one --job-id." >&2
  usage >&2
  exit 2
fi

if ! [[ "${MIN_INTERVAL_SECONDS}" =~ ^[0-9]+$ ]]; then
  echo "--min-interval-seconds must be a non-negative integer." >&2
  exit 2
fi

if ! [[ "${POLL_SECONDS}" =~ ^[0-9]+$ ]]; then
  echo "--poll-seconds must be a non-negative integer." >&2
  exit 2
fi

make_key() {
  {
    printf '%s\n' "${SESSION_ID}"
    printf '%s\n' "${WATCH_FILES[@]}"
    printf '%s\n' "${JOB_IDS[@]}"
    printf 'resume_on_completion=%s\n' "${RESUME_ON_COMPLETION}"
  } | sha256sum | awk '{print $1}'
}

snapshot_files() {
  local path size mtime type hash
  for path in "${WATCH_FILES[@]}"; do
    if [[ -e "${path}" ]]; then
      size="$(stat -c '%s' -- "${path}")"
      mtime="$(stat -c '%Y' -- "${path}")"
      type="$(stat -c '%F' -- "${path}")"
      if ((METADATA_ONLY)) || [[ ! -f "${path}" ]]; then
        hash="-"
      else
        hash="$(sha256sum -- "${path}" | awk '{print $1}')"
      fi
      printf '%s\t1\t%s\t%s\t%s\t%s\n' "${path}" "${size}" "${mtime}" "${type}" "${hash}"
    else
      printf '%s\t0\t-\t-\t-\t-\n' "${path}"
    fi
  done
}

snapshot_jobs() {
  local job_id raw line state exit_code reason
  for job_id in "${JOB_IDS[@]}"; do
    state="UNKNOWN"
    exit_code="-"
    reason="-"
    if command -v sacct >/dev/null 2>&1; then
      raw="$(sacct -j "${job_id}" --format=JobID,State,ExitCode -n -P 2>/dev/null || true)"
      if [[ -n "${raw}" ]]; then
        line="$(
          printf '%s\n' "${raw}" |
            awk -F'|' -v id="${job_id}" '
              $1 == id { print; found = 1; exit }
              index($1, id "_") == 1 && $1 !~ /\./ && candidate == "" { candidate = $0 }
              $1 !~ /\./ && candidate == "" { candidate = $0 }
              END { if (!found && candidate != "") print candidate }
            '
        )"
        if [[ -n "${line}" ]]; then
          state="$(printf '%s\n' "${line}" | awk -F'|' '{print $2}')"
          exit_code="$(printf '%s\n' "${line}" | awk -F'|' '{print $3}')"
          reason="sacct"
        else
          reason="sacct_no_matching_row"
        fi
      else
        reason="sacct_no_rows"
      fi
    fi
    if [[ "${state}" == "UNKNOWN" ]] && command -v squeue >/dev/null 2>&1; then
      raw="$(squeue -h -j "${job_id}" -o '%T|%R' 2>/dev/null | head -n 1 || true)"
      if [[ -n "${raw}" ]]; then
        state="$(printf '%s\n' "${raw}" | awk -F'|' '{print $1}')"
        reason="$(printf '%s\n' "${raw}" | awk -F'|' '{print $2}')"
        exit_code="-"
      elif [[ "${reason}" == "-" ]]; then
        reason="squeue_no_rows"
      fi
    fi
    printf 'job\t%s\t%s\t%s\t%s\n' "${job_id}" "${state}" "${exit_code}" "${reason}"
  done
}

snapshot_state() {
  snapshot_files
  snapshot_jobs
}

is_terminal_job_state() {
  case "$1" in
    COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE|REVOKED|SPECIAL_EXIT)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

completion_message_from_state() {
  local state_file="$1"
  local kind job_id state exit_code reason base_state
  local completed=()
  local ended=()

  while IFS=$'\t' read -r kind job_id state exit_code reason; do
    [[ "${kind}" == "job" ]] || continue
    base_state="${state%% *}"
    if [[ "${base_state}" == "COMPLETED" && "${exit_code}" == "0:0" ]]; then
      completed+=("${job_id}")
    elif is_terminal_job_state "${base_state}"; then
      ended+=("${job_id} ${base_state} exit ${exit_code}")
    fi
  done < "${state_file}"

  if ((${#completed[@]} > 0 && ${#ended[@]} == 0)); then
    printf 'SLURM job(s) completed successfully: %s. Inspect outputs and run wall-clock/metric checks.' "$(IFS=', '; echo "${completed[*]}")"
  elif ((${#completed[@]} > 0 || ${#ended[@]} > 0)); then
    local parts=()
    if ((${#completed[@]} > 0)); then
      parts+=("completed: $(IFS=', '; echo "${completed[*]}")")
    fi
    if ((${#ended[@]} > 0)); then
      parts+=("ended: $(IFS=', '; echo "${ended[*]}")")
    fi
    printf 'SLURM job status changed to terminal state (%s). Inspect logs and continue.' "$(IFS='; '; echo "${parts[*]}")"
  fi
}

session_is_running() {
  ps -eo pid=,comm=,args= |
    awk -v sid="${SESSION_ID}" '
      $2 == "codex" && index($0, sid) { found = 1 }
      END { exit found ? 0 : 1 }
    '
}

now_epoch() {
  date +%s
}

if ((DRY_RUN)); then
  KEY="$(make_key)"
  echo "dry_run=true"
  echo "session_id=${SESSION_ID}"
  echo "state_key=${KEY}"
  echo "state_dir=${STATE_DIR}"
  echo "repo_dir=${REPO_DIR}"
  echo "watched_files=${WATCH_FILES[*]}"
  echo "job_ids=${JOB_IDS[*]}"
  echo "resume_on_completion=${RESUME_ON_COMPLETION}"
  snapshot_state
  exit 0
fi

if ((DETACH)) && [[ -z "${CODEX_WATCHER_DETACHED:-}" ]]; then
  mkdir -p "${STATE_DIR}"
  DETACH_LOG="${STATE_DIR}/detached.$(date +%Y%m%dT%H%M%S).log"
  CODEX_WATCHER_DETACHED=1 nohup "$0" "${ORIGINAL_ARGS[@]}" >"${DETACH_LOG}" 2>&1 < /dev/null &
  echo "status=detached pid=$! log=${DETACH_LOG}"
  exit 0
fi

if ((POLL_SECONDS > 0)) && [[ -z "${CODEX_WATCHER_SINGLE_PASS:-}" ]]; then
  while true; do
    set +e
    CODEX_WATCHER_SINGLE_PASS=1 "$0" "${ORIGINAL_ARGS[@]}"
    STATUS=$?
    set -e
    if ((STATUS == 75)); then
      echo "status=exiting_after_successful_resume"
      exit 0
    fi
    if ((STATUS != 0)); then
      echo "status=single_pass_failed exit_code=${STATUS}" >&2
    fi
    sleep "${POLL_SECONDS}"
  done
fi

mkdir -p "${STATE_DIR}"
KEY="$(make_key)"
OBSERVED_STATE="${STATE_DIR}/${KEY}.observed.tsv"
PENDING_STATE="${STATE_DIR}/${KEY}.pending.tsv"
LOCK_FILE="${STATE_DIR}/${KEY}.lock"
LAST_RESUME_FILE="${STATE_DIR}/${SESSION_ID}.last_resume_epoch"
CURRENT_STATE="${STATE_DIR}/${KEY}.current.$$.$RANDOM.tsv"
CODEX_LOG="${STATE_DIR}/${KEY}.codex.$(date +%Y%m%dT%H%M%S).log"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "status=locked another watcher invocation is active"
  exit 0
fi

cleanup() {
  rm -f "${CURRENT_STATE}"
}
trap cleanup EXIT

snapshot_state > "${CURRENT_STATE}"
COMPLETION_MESSAGE="$(completion_message_from_state "${CURRENT_STATE}")"

if [[ ! -f "${OBSERVED_STATE}" ]]; then
  cp "${CURRENT_STATE}" "${OBSERVED_STATE}"
  if ((RESUME_ON_COMPLETION)) && [[ -n "${COMPLETION_MESSAGE}" ]]; then
    cp "${CURRENT_STATE}" "${PENDING_STATE}"
    echo "status=job_completion_detected_on_first_observation"
  else
    echo "status=initialized baseline recorded; no resume on first observation"
    exit 0
  fi
elif ! cmp -s "${CURRENT_STATE}" "${OBSERVED_STATE}"; then
  cp "${CURRENT_STATE}" "${OBSERVED_STATE}"
  if ((RESUME_ON_COMPLETION)) && [[ -z "${COMPLETION_MESSAGE}" ]]; then
    echo "status=change_detected_no_job_completion"
    exit 0
  fi
  cp "${CURRENT_STATE}" "${PENDING_STATE}"
  if [[ -n "${COMPLETION_MESSAGE}" ]]; then
    echo "status=job_completion_detected"
  else
    echo "status=change_detected"
  fi
elif [[ -f "${PENDING_STATE}" ]]; then
  echo "status=pending_change_waiting_for_resume"
else
  echo "status=no_change"
  exit 0
fi

if session_is_running; then
  echo "resume=skipped reason=session_already_running session_id=${SESSION_ID}"
  exit 0
fi

NOW="$(now_epoch)"
LAST=0
if [[ -f "${LAST_RESUME_FILE}" ]]; then
  LAST="$(<"${LAST_RESUME_FILE}")"
fi
if ! [[ "${LAST}" =~ ^[0-9]+$ ]]; then
  LAST=0
fi

AGE=$((NOW - LAST))
if [[ -z "${COMPLETION_MESSAGE}" ]] && ((AGE < MIN_INTERVAL_SECONDS)); then
  echo "resume=skipped reason=rate_limited seconds_until_allowed=$((MIN_INTERVAL_SECONDS - AGE))"
  exit 0
fi

FILES_CSV="$(printf '%s, ' "${WATCH_FILES[@]}")"
FILES_CSV="${FILES_CSV%, }"
if [[ -z "${MESSAGE}" ]]; then
  if [[ -n "${COMPLETION_MESSAGE}" ]]; then
    MESSAGE="${COMPLETION_MESSAGE}"
  elif [[ -n "${FILES_CSV}" ]]; then
    MESSAGE="Check watched run files for updates: ${FILES_CSV}."
  else
    MESSAGE="Check watched job state for updates."
  fi
elif [[ -n "${COMPLETION_MESSAGE}" ]]; then
  MESSAGE="${COMPLETION_MESSAGE} ${MESSAGE}"
fi
PROMPT="/goal resume ${MESSAGE} Read goal.md, experiments.md, latest notes, and watcher/monitor state first; avoid repeating completed work."

printf '%s\n' "${NOW}" > "${LAST_RESUME_FILE}"
echo "resume=calling session_id=${SESSION_ID} log=${CODEX_LOG}"
(
  cd "${REPO_DIR}"
  "${CODEX_BIN}" exec resume "${SESSION_ID}" "${PROMPT}"
) >"${CODEX_LOG}" 2>&1
rm -f "${PENDING_STATE}"
echo "resume=completed log=${CODEX_LOG}"
if [[ -n "${CODEX_WATCHER_SINGLE_PASS:-}" ]]; then
  exit 75
fi
