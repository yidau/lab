#!/usr/bin/env bash
# WSL Ubuntu/Debian bootstrap. Re-running preserves local credentials and data.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

base_python="${1:-python3}"
experiment_config="${2:-experiment.json}"
environment_file="${3:-.env}"

fail() {
    printf 'Initialization failed: %s\n' "$*" >&2
    exit 1
}

[[ -f "$experiment_config" ]] || fail "Configuration not found: $experiment_config"
[[ -f requirements.txt ]] || fail 'requirements.txt is missing; use a complete repository checkout.'

# Install only missing OS dependencies. make and git must already exist so this
# entry point can be invoked from a fresh checkout.
command -v dpkg-query >/dev/null 2>&1 || fail 'Automatic setup supports Ubuntu/Debian WSL. Install the required OS packages manually on other distributions.'
required_packages=(python3 python3-venv python3-pip ca-certificates libsndfile1)
missing_packages=()
for package in "${required_packages[@]}"; do
    package_state="$(dpkg-query -W -f='${Status}' "$package" 2>/dev/null || true)"
    if [[ "$package_state" != 'install ok installed' ]]; then
        missing_packages+=("$package")
    fi
done
if ((${#missing_packages[@]})); then
    command -v apt-get >/dev/null 2>&1 || fail 'apt-get is unavailable. Install python3, python3-venv, python3-pip, ca-certificates and libsndfile1, then rerun make init.'
    privilege=()
    if ((EUID != 0)); then
        command -v sudo >/dev/null 2>&1 || fail 'Missing OS packages require sudo. Ask the WSL administrator to install them, then rerun make init.'
        privilege=(sudo)
    fi
    printf 'Installing missing Ubuntu/Debian packages: %s\n' "${missing_packages[*]}"
    "${privilege[@]}" apt-get update
    "${privilege[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends "${missing_packages[@]}"
fi

command -v "$base_python" >/dev/null 2>&1 || fail "Python executable not found: $base_python. Set BASE_PYTHON to an installed Python 3.10 or newer."
"$base_python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
    || fail 'Python 3.10 or newer is required. Use Ubuntu 22.04/24.04 or set BASE_PYTHON to a newer interpreter.'

if [[ ! -x .venv/bin/python ]]; then
    "$base_python" -m venv .venv \
        || fail 'Could not create .venv. For a custom BASE_PYTHON, install its matching venv/ensurepip package and rerun make init.'
fi
.venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
    || fail 'The existing .venv uses Python older than 3.10. Rename that environment and rerun make init with a supported BASE_PYTHON.'
.venv/bin/python -m pip install --disable-pip-version-check --prefer-binary -r requirements.txt

if [[ ! -e "$environment_file" ]]; then
    mkdir -p -- "$(dirname -- "$environment_file")"
    (umask 077; set -o noclobber; cat .env.example > "$environment_file")
fi
chmod 600 -- "$environment_file"

printf '%s\n' 'Python environment ready. Preparing the pinned AudioTrust dataset; no model API is called.'
.venv/bin/python -m audiotrust_lab init --config "$experiment_config" --env-file "$environment_file"
printf '\n%s\n' "Initialization complete. Set DASHSCOPE_API_KEY in $environment_file, then run make verify." \
    'Commands: make init | make run | make report | make verify | make (run + report)'
