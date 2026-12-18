#!/usr/bin/env bash
# Run the experiment on the Linux L4 VM and retain its progress after SSH closes.
set -euo pipefail
umask 077

quantization_dir="$(cd "$(dirname "$0")" && pwd)"
checkout="$(cd "$quantization_dir/../../../../.." && pwd)"
campaign="$checkout/openevolve_adapted/outputs/quantization-campaign"
example="$(dirname "$quantization_dir")"
runner="$quantization_dir/runner.py"
gpu_python="${HPML_EXISTING_GPU_PYTHON:-$checkout/.venv-vllm/bin/python}"
outputs="$checkout/openevolve_adapted/outputs/quantization"
replay="$outputs/fp8-derived-replay.json"
replay_label=fresh-replay

write_status() {
    printf '%s\n%s\n' "$1" "$2" > "$campaign/status.tmp"
    mv "$campaign/status.tmp" "$campaign/status.txt"
}

stage() {
    write_status RUNNING "$*"
    printf '\n[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

launch() {
    if [[ "$(uname -s)" != Linux ]]; then
        echo 'Start the quantization campaign on the Linux L4 VM.' >&2
        return 2
    fi
    if ! command -v flock >/dev/null || ! command -v nohup >/dev/null; then
        echo 'The VM needs the standard Linux flock and nohup programs.' >&2
        return 2
    fi
    if [[ ! -x "$gpu_python" ]]; then
        echo 'Set up .venv-vllm or set HPML_EXISTING_GPU_PYTHON to the installed GPU interpreter.' >&2
        return 2
    fi
    mkdir -p "$campaign"
    exec 9>>"$campaign/run.lock"
    if ! flock -n 9; then
        echo "The quantization campaign is already running. See $campaign/status.txt."
        return 0
    fi
    if [[ -s "$campaign/archive.txt" && -f "$campaign/status.txt" ]] &&
       [[ "$(head -n 1 "$campaign/status.txt")" == COMPLETE ]] &&
       [[ -s "$HOME/thetaevolve-archives/$(cat "$campaign/archive.txt")" ]]; then
        echo "The complete campaign archive is ready. See $campaign/archive.txt."
        return 0
    fi

    log="$campaign/run-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
    printf '%s\n' "$log" > "$campaign/log.txt"
    : > "$campaign/archive.txt"
    write_status STARTING 'Verifying the GPU environment and dataset.'
    nohup bash "$quantization_dir/run-all-quantization.sh" worker 9>&9 < /dev/null > "$log" 2>&1 &
    printf 'Campaign launched in the background (PID %s).\n' "$!"
    printf 'Status: %s/status.txt\nLog: %s\n' "$campaign" "$log"
}

check_environment() {
    local port
    port="$(select_loopback_port)"
    "$gpu_python" - "$quantization_dir" "$port" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
import runner

args = runner.parse_args(["check", "--port", sys.argv[2]])
runner.verify_data(args)
gpu = runner.gpu_status(args)
runner.assert_gpu_available(args, gpu)
print("GPU ready:", gpu["name"], gpu["free_mib"], "MiB free")
PY
}

select_loopback_port() {
    "$gpu_python" - <<'PORT'
import socket
with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    print(probe.getsockname()[1])
PORT
}

run_hpml() {
    local port
    port="$(select_loopback_port)" || return 1
    "$gpu_python" "$runner" "$@" --port "$port"
}

record() {
    printf '%s\t%s\n' "$1" "$2" >> "$outputs/campaign-status.tsv"
    if [[ "$2" == failed ]]; then
        failed+=("$1")
    fi
}

capture_profile() {
    local mode="$1" directory="$2"
    shift 2
    local status="$directory/diagnostic_profile/evolution/traces/gpu_profile_status.json"
    if [[ -s "$directory/diagnostic_profile/complete.json" ]]; then
        echo "Reusing completed profile: $directory"
        return 0
    fi
    if [[ -f "$status" ]] && grep -q '"status": "batch_not_full_at_stop"' "$status"; then
        echo 'Retrying the previous incomplete trace with a two-second capture.'
        run_hpml "$mode" "$@" --profile-seconds 2 --execute
        return $?
    fi
    if run_hpml "$mode" "$@" --execute; then
        return 0
    fi
    if [[ -f "$status" ]] && grep -q '"status": "batch_not_full_at_stop"' "$status"; then
        echo 'Decode occupancy fell during the five-second trace. Retrying with a two-second capture.'
        run_hpml "$mode" "$@" --profile-seconds 2 --execute
    else
        return 1
    fi
}

fixed_suite() {
    local model="$1" workers="$2" cap="$3"
    local name="$model-w$workers-cap$cap"
    local flags=(--model "$model" --workers "$workers" --max-num-seqs "$cap")
    stage "$name · three timed seeds and held-out scoring"
    if ! run_hpml fixed "${flags[@]}" --execute; then
        record "$name benchmark" failed
        return 0
    fi
    record "$name benchmark" complete
    stage "$name · GPU profiling"
    if capture_profile profile "$outputs/$name" "${flags[@]}"; then
        record "$name profile" complete
    else
        record "$name profile" failed
    fi
}

make_replay() {
    local staging source="$outputs/fp8-w34-cap64"
    if ! grep -Fxq $'fp8-w34-cap64 benchmark\tcomplete' "$outputs/campaign-status.tsv"; then
        echo 'The completed FP8 batch-34 suite supplies the replay workload.' >&2
        return 1
    fi
    if [[ -s "$replay" ]]; then
        return 0
    fi
    staging="$(mktemp -d "$campaign/replay.XXXXXX")" || return 1
    if ! "$gpu_python" "$example/batch_sweep.py" "$source/seed_42" "$source/seed_43" "$source/seed_44" \
        --export-replay "$staging/replay.json" || ! mv "$staging/replay.json" "$replay"; then
        rm -f "$staging/replay.json"
        rmdir "$staging"
        return 1
    fi
    rmdir "$staging"
}

tuned_suite() {
    local model="$1" workers
    local flags=(--model "$model" --label "$replay_label" --replay "$replay" --alternate-replay)
    stage "$model · concurrency sweep on the shared FP8-derived workload"
    if ! run_hpml sweep "${flags[@]}" --execute; then
        record "$model sweep" failed
        return 0
    fi
    record "$model sweep" complete
    if ! workers="$("$gpu_python" -c \
        'import json, sys; print(json.load(open(sys.argv[1]))["batch_size"])' \
        "$outputs/$replay_label-$model-sweep-cap64/complete.json")"; then
        record "$model sweep selection" failed
        return 0
    fi
    if [[ "$workers" == 34 ]]; then
        echo "$model selected 34 workers. The fixed suite uses the same setting."
        if [[ -s "$outputs/$model-w34-cap64/baseline_summary.json" &&
              -s "$outputs/$model-w34-cap64/diagnostic_profile/complete.json" ]]; then
            record "$model tuned benchmark and profile" reused
        else
            echo 'The fixed suite is incomplete. Resume the campaign to finish it.'
            record "$model tuned benchmark and profile" failed
        fi
        return 0
    fi
    stage "$model · confirmation at $workers workers"
    if ! run_hpml optimized "${flags[@]}" --execute; then
        record "$model tuned benchmark" failed
        return 0
    fi
    record "$model tuned benchmark" complete
    stage "$model · GPU profiling at $workers workers"
    if capture_profile profile-opt "$outputs/$replay_label-$model-w$workers-cap64" "${flags[@]}"; then
        record "$model tuned profile" complete
    else
        record "$model tuned profile" failed
    fi
}

run_campaign() {
    # FD 9 is inherited from the launcher, so the lease stays held after it exits.
    if ! flock -n 9; then
        echo 'Start the worker with the start command.' >&2
        return 2
    fi
    trap 'rc=$?; if (( rc != 0 )); then write_status FAILED "See the latest campaign log."; fi' EXIT
    local model packed archive
    failed=()
    stage 'Preparing the GPU environment and verifying dataset hashes'
    check_environment
    mkdir -p "$outputs"
    printf 'stage\tstatus\n' > "$outputs/campaign-status.tsv"
    for model in fp8 gptq-int4 gptq-int8 awq; do
        fixed_suite "$model" 34 64
    done
    fixed_suite fp8 1 1
    stage 'Preparing replay from the FP8 batch-34 checkpoints'
    if make_replay; then
        record 'FP8-derived replay export' complete
        tuned_suite fp8
        tuned_suite gptq-int4
    else
        record 'FP8-derived replay export' failed
        echo 'Fix the replay export to complete both tuning suites.'
    fi
    stage 'Packaging and checksumming collected artifacts'
    packed="$(run_hpml pack)"
    printf '%s\n' "$packed"
    archive="$(printf '%s\n' "$packed" | sed -n 's/^Archive: //p')"
    if [[ ! -s "$archive" || ! -s "$archive.sha256" ]]; then
        echo 'The pack command did not produce a ZIP and checksum.' >&2
        return 2
    fi
    printf '%s\n' "$(basename "$archive")" > "$campaign/archive.tmp"
    mv "$campaign/archive.tmp" "$campaign/archive.txt"
    if (( ${#failed[@]} )); then
        printf 'Incomplete stages:\n'
        printf '  %s\n' "${failed[@]}"
        write_status INCOMPLETE "Collected artifacts are ready. ${#failed[@]} stage(s) need attention."
    else
        write_status COMPLETE 'All fixed, one-worker, and tuning suites are ready.'
    fi
}

case "${1:-}" in
    start) launch ;;
    worker) run_campaign ;;
    *) echo "Usage: $0 start" >&2; exit 2 ;;
esac
