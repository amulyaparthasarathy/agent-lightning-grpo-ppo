# Unit 3. Source in the Unit 1 Bash session. Both commands stay offline.
_profile_check() {
    if ! declare -F reader >/dev/null || [[ -z ${reader_dir:-} ]]; then
        echo 'Restore the original reader session in Unit 8.' >&2
        return 1
    fi
    .venv/bin/python scripts/reader_profile.py "$1" --session="$reader_dir"
}

initialize_profile() {
    _profile_check initialize || return 1
    reader_profile="$reader_dir/profile.json" || return 1
    prep_plan="$reader_dir/preparation-plan.json"
}

plan_preparation() {
    local mode candidate
    if [[ -z ${reader_dir:-} || ${reader_profile:-} != "$reader_dir/profile.json" ||
          ${prep_plan:-} != "$reader_dir/preparation-plan.json" ]]; then
        echo 'Select your profile with initialize_profile in Unit 3.' >&2
        return 1
    fi
    # Reject readonly, reference and transforming variables before writing anything.
    case $(declare -p MODAL_PROFILE 2>/dev/null) in
        ''|'declare -- '*|'declare -x '*) ;;
        *) echo 'Restore the session in a fresh Bash terminal in Unit 8.' >&2; return 1 ;;
    esac
    mode=$(_profile_check check) || return 1
    if [[ $mode == create ]]; then
        reader plan --out "$prep_plan" || return 1
    fi
    reader validate --plan "$prep_plan" || return 1
    candidate=$(_profile_check review) || return 1
    [[ -n $candidate ]] && export MODAL_PROFILE="$candidate"
}
