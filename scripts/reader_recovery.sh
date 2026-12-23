# Source from the repository root in interactive Bash. Loading defines functions only.
# Validation runs in Python. Only this shell can restore the reader shortcut and variables.

_recovery_shell() {
    (( BASH_SUBSHELL == 0 )) || {
        echo 'Run the command directly in the original Bash terminal.' >&2
        return 1
    }
}

_clear_operation() {
    unset operation_action operation_plan operation_sha snapshot diagnostic_errors stop_ticket
}

restore_reader() {
    _recovery_shell && _clear_operation || return 1
    unset restored_dir reader_dir reader_profile reader_template prep_plan train_plan || return 1
    unset prepared_dir evidence_dir bound_sha reader_env || return 1
    unset preflight_report preflight_sha preflight_history || return 1
    unset -f reader || return 1
    local folder choice absolute
    IFS= read -r -p 'Existing Unit 1 session directory: ' folder || return 1
    choice=$(.venv/bin/python scripts/reader_recovery.py --session="$folder") || return 1
    absolute=$(CDPATH= cd -P -- "$folder" && pwd -P) || return 1
    if [[ -n $choice ]]; then
        export MODAL_PROFILE="$choice" || return 1
    fi
    restored_dir=$absolute
    reader_dir=$absolute
    reader_template=examples/reader-profile.synthetic.json
    reader_profile="$reader_dir/practice-profile.json"
    if [[ -f $reader_dir/profile.json ]]; then
        reader_profile="$reader_dir/profile.json"
    fi
    prep_plan="$reader_dir/preparation-plan.json"
    train_plan="$reader_dir/training-plan.json"
    reader() { .venv/bin/python scripts/reader_training.py "$@" --profile "$reader_profile"; }
    if [[ -n $choice ]]; then
        printf 'Modal profile: %s\n' "$choice"
    fi
    printf 'Selected file: %s\n' "$reader_profile"
}

_reader_session_matches() {
    declare -F reader >/dev/null &&
        [[ -n ${restored_dir:-} && ${reader_dir:-} == "$restored_dir" &&
           ${reader_profile:-} == "$reader_dir/profile.json" &&
           ${prep_plan:-} == "$reader_dir/preparation-plan.json" &&
           ${train_plan:-} == "$reader_dir/training-plan.json" ]]
}

select_operation() {
    _recovery_shell && _clear_operation || return 1
    local action sha
    _reader_session_matches || { echo 'Restore the original funded session first.' >&2; return 1; }
    IFS= read -r -p 'Original action (prepare, preflight or launch): ' action || return 1
    sha=$(.venv/bin/python scripts/reader_recovery.py --session="$restored_dir" --action="$action") || return 1
    operation_action=$action
    operation_sha=$sha
    operation_plan=$train_plan
    if [[ $action == prepare ]]; then operation_plan=$prep_plan; fi
    printf 'Selected %s. Plan SHA-256: %s\n' "$action" "$sha"
}

_check_operation() {
    _reader_session_matches && [[ -n ${operation_sha:-} ]] || return 1
    case ${operation_action:-} in
        prepare) [[ ${operation_plan:-} == "$prep_plan" ]] || return 1 ;;
        preflight|launch) [[ ${operation_plan:-} == "$train_plan" ]] || return 1 ;;
        *) return 1 ;;
    esac
    .venv/bin/python scripts/reader_recovery.py --session="$restored_dir" \
        --action="$operation_action" --expected="$operation_sha" "$@"
}

_stop_binding() {
    [[ -n ${snapshot:-} && -n ${diagnostic_errors:-} ]] || return 1
    _check_operation --snapshot="$snapshot" --errors="$diagnostic_errors"
}

diagnose() {
    _recovery_shell || return 1
    unset stop_ticket snapshot diagnostic_errors || return 1
    local rc=0
    _check_operation >/dev/null || { echo 'No query. Restore and select the original operation.' >&2; return 1; }
    snapshot=$(mktemp -- "$reader_dir/diagnosis-XXXXXX") || return 1
    diagnostic_errors=$(mktemp -- "$reader_dir/diagnostic-errors-XXXXXX") || return 1
    reader status --plan "$operation_plan" >>"$snapshot" 2>>"$diagnostic_errors" || rc=$?
    printf 'Status exit %s, file %s\n' "$rc" "$snapshot"
    if [[ -s $diagnostic_errors ]]; then
        printf 'Inspect privately: %s\n' "$diagnostic_errors"
    elif [[ $rc == 2 ]]; then
        if stop_ticket=$(_stop_binding); then
            printf 'Matching submission %s. Check activity independently.\n' "${stop_ticket%% *}"
            return 0
        fi
        unset stop_ticket
        return 1
    fi
    echo 'No stop selection. Inspect the report or CLI error.'
    return 1
}

stop_confirmed() {
    _recovery_shell || return 1
    local prior=${stop_ticket:-} answer current
    unset stop_ticket || return 1
    [[ -n $prior ]] || { echo 'Stop unavailable. Diagnose first.' >&2; return 1; }
    IFS= read -r -p 'I own active work, verified Modal and intend a plan-wide stop: ' answer &&
        [[ $answer == "STOP ${prior%% *}" ]] &&
        current=$(_stop_binding) && [[ $current == "$prior" ]] || {
            echo 'No request. Reconcile with the owner.' >&2
            return 1
        }
    reader stop-owned --plan "$operation_plan"
}
