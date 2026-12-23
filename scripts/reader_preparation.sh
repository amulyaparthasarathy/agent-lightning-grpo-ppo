# Source from the repository root in interactive Bash. Loading defines functions only.
# Keep billable commands visible in the lessons.
_inputs_check() {
    if ! declare -F reader >/dev/null ||
       [[ -z ${reader_dir:-} || ${reader_profile:-} != "$reader_dir/profile.json" ||
         ${prep_plan:-} != "$reader_dir/preparation-plan.json" ]]; then
        echo 'Restore the original session in Unit 8.' >&2
        return 1
    fi
    .venv/bin/python scripts/reader_preparation.py "$@" --session="$reader_dir"
}

check_preparation_plan() {
    local env_name
    unset reader_env || return 1
    env_name=$(_inputs_check environment) &&
        reader validate --plan "$prep_plan" || return 1
    reader_env=$env_name
    printf 'Environment: %s\n' "$reader_env"
}

check_first_setup() { _inputs_check first; }
check_first_preparation() { _inputs_check first; }

# Status before launch normally returns 2. Check the saved JSON independently.
_cpu_status() {
    local mode=$1 plan=$2 prefix=$3 rc=0
    shift 3
    unset status_file || return 1
    if [[ $mode == after ]]; then
        # Capture which queries need a recheck before creating the new report.
        preflight_history=$(_inputs_check "$mode" "$@") || return 1
    else
        _inputs_check "$mode" "$@" || return 1
    fi
    status_file=$(mktemp -- "$reader_dir/$prefix-status-XXXXXX") || return 1
    reader status --plan "$plan" >> "$status_file" || rc=$?
    printf 'Report: %s\nCLI exit: %s\n' "$status_file" "$rc"
    if [[ ! -s $status_file ]]; then
        echo 'Status returned no report. Keep the empty file. See Unit 8 before continuing.' >&2
        return 1
    fi
    if [[ $rc != 2 ]]; then
        echo 'Unexpected status. Keep the report and investigate in Unit 8.' >&2
        return 1
    fi
    _inputs_check "$mode" "$@" --report="$status_file"
}

preparation_status() {
    unset preparation_report || return 1
    _cpu_status prepare "${prep_plan:-}" prepare || return 1
    preparation_report=$status_file
}

collect_inputs() {
    local dest log name rc=0
    unset prepared_dir bound_sha || return 1
    [[ -n ${preparation_report:-} ]] || { echo 'Check preparation_status first.' >&2; return 1; }
    printf 'Example: %s/prepared\n' "$reader_dir"
    if ! IFS= read -r -p 'New collection directory: ' dest || [[ -z $dest || $dest == */ || $dest == */. ]]; then
        echo 'No transfer. Enter a new folder path ending with its name. Omit the trailing slash or dot.' >&2
        return 1
    fi
    _inputs_check destination --folder="$dest" --report="$preparation_report" || return 1
    name=${dest##*/}
    log="$reader_dir/.collect-$name"
    mkdir -m 700 -- "$log" && printf '%s\n' "$name" > "$log/destination" &&
        : > "$log/stdout.json" || return 1
    printf 'Directory: %s\nRecords: %s\n' "$dest" "$log"
    reader collect --plan "$prep_plan" --out "$dest" >> "$log/stdout.json" || rc=$?
    printf 'Collector exit: %s\n' "$rc"
    printf '%s\n' "$rc" > "$log/exit" || return 1
    _inputs_check fresh --folder="$dest"
}

check_inputs() {
    local folder
    unset prepared_dir bound_sha || return 1
    if ! IFS= read -r -p 'Exact collection directory: ' folder || [[ -z $folder ]]; then
        echo 'Enter the full path to the folder you downloaded in Unit 4 Step 3.' >&2
        return 1
    fi
    _inputs_check inputs --folder="$folder" || return 1
    prepared_dir=$folder
}

_selected_inputs() {
    if [[ -z ${prepared_dir:-} ]]; then
        echo 'Run check_inputs in Unit 4 Step 4 to select your download.' >&2
        return 1
    fi
}

count_cases() {
    _selected_inputs && _inputs_check count --folder="$prepared_dir"
}

bind_inputs() {
    local mode sha
    unset bound_sha || return 1
    _selected_inputs || return 1
    train_plan="$reader_dir/training-plan.json"
    IFS= read -r -p 'Type create or resume: ' mode || mode=''
    case $mode in
        create) _inputs_check create --folder="$prepared_dir" || return 1 ;;
        resume) _inputs_check bind --folder="$prepared_dir" >/dev/null || return 1 ;;
        *) echo 'Choose create or resume.' >&2; return 1 ;;
    esac
    reader validate --plan "$prep_plan" || return 1
    if [[ $mode == create ]]; then
        reader plan --assets "$prepared_dir/prepare/assets.json" --out "$train_plan" || return 1
    fi
    reader validate --plan "$train_plan" || return 1
    sha=$(_inputs_check bind --folder="$prepared_dir") || return 1
    unset preflight_report preflight_sha preflight_history || return 1
    bound_sha=$sha
    printf 'Verified training plan: %s\n' "$bound_sha"
}

preflight_status() {
    unset preflight_report preflight_sha preflight_history || return 1
    if [[ $# != 1 || ( $1 != before && $1 != after ) || -z ${bound_sha:-} ||
          -z ${prepared_dir:-} || ${train_plan:-} != "$reader_dir/training-plan.json" ]]; then
        echo 'Run bind_inputs first. Use before or after in Unit 5.' >&2
        return 1
    fi
    _cpu_status "$1" "$train_plan" preflight --folder="$prepared_dir" --bound="$bound_sha" || return 1
    if [[ $1 == after ]]; then
        preflight_report=$status_file
        preflight_sha=$bound_sha
    fi
}

# Read-only. Only the launch client records intent at the reservation boundary.
check_launch_ready() {
    if [[ -z ${reader_dir:-} || ${train_plan:-} != "$reader_dir/training-plan.json" ||
          -z ${prepared_dir:-} || -z ${bound_sha:-} || ${preflight_sha:-} != "$bound_sha" ||
          -z ${preflight_report:-} ]]; then
        echo 'No launch. Check your return point in Unit 8. Never retry an uncertain launch.' >&2
        return 1
    fi
    _inputs_check launch --folder="$prepared_dir" --bound="$bound_sha" --report="$preflight_report" \
        --history="${preflight_history:-}"
}

# Reopening a saved report must never bind a plan or authorize another operation.
show_probe() {
    local report sha=${bound_sha:-${preflight_sha:-}}
    _selected_inputs || return 1
    if [[ $# == 1 && $1 == saved ]]; then
        if ! IFS= read -r -p 'Saved preflight-status file path: ' report || [[ -z $report ]]; then
            echo 'Use the Report path from the successful check in Unit 5.' >&2
            return 1
        fi
        if ! IFS= read -r -p 'Verified training plan fingerprint: ' sha || [[ -z $sha ]]; then
            echo 'Enter the 64 characters printed by bind_inputs in Unit 5.' >&2
            return 1
        fi
    elif [[ $# == 0 && -n ${preflight_report:-} && -n $sha ]]; then
        report=$preflight_report
    else
        echo 'After a passing check use show_probe. To reopen a saved report use show_probe saved in Unit 5.' >&2
        return 1
    fi
    _inputs_check probe --folder="$prepared_dir" --bound="$sha" --report="$report"
}
