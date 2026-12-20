# Source from the repository root in interactive Bash. Loading defines functions only.
# Keep setup, preparation and preflight submissions visible in the lessons.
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
    _inputs_check "$mode" "$@" || return 1
    status_file=$(mktemp -- "$reader_dir/$prefix-status-XXXXXX") || return 1
    reader status --plan "$plan" >> "$status_file" || rc=$?
    printf 'Report: %s\nCLI exit: %s\n' "$status_file" "$rc"
    if [[ $rc != 2 || ! -s $status_file ]]; then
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
    IFS= read -r -p 'New collection directory: ' dest && [[ -n $dest && $dest != */ && $dest != */. ]] || return 1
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
    IFS= read -r -p 'Exact collection directory: ' folder && [[ -n $folder ]] &&
        _inputs_check inputs --folder="$folder" || return 1
    prepared_dir=$folder
}

count_cases() {
    [[ -n ${prepared_dir:-} ]] && _inputs_check count --folder="$prepared_dir"
}

bind_inputs() {
    local mode sha
    unset bound_sha || return 1
    [[ -n ${prepared_dir:-} ]] || { echo 'Select the collection in Unit 4 Step 4.' >&2; return 1; }
    train_plan="$reader_dir/training-plan.json"
    IFS= read -r -p 'Type create or resume: ' mode || return 1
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
    bound_sha=$sha
    printf 'Verified training plan: %s\n' "$bound_sha"
}

preflight_status() {
    unset preflight_report || return 1
    if [[ $# != 1 || ( $1 != before && $1 != after ) || -z ${bound_sha:-} ||
          -z ${prepared_dir:-} || ${train_plan:-} != "$reader_dir/training-plan.json" ]]; then
        echo 'Run bind_inputs first. Use before or after in Unit 5.' >&2
        return 1
    fi
    _cpu_status "$1" "$train_plan" preflight --folder="$prepared_dir" --bound="$bound_sha" || return 1
    if [[ $1 == after ]]; then preflight_report=$status_file; fi
}

show_probe() {
    [[ -n ${preflight_report:-} && -n ${bound_sha:-} && -n ${prepared_dir:-} ]] &&
        _inputs_check probe --folder="$prepared_dir" --bound="$bound_sha" --report="$preflight_report"
}
