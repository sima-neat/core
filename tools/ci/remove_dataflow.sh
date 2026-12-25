#!/usr/bin/env bash
# remove_dataflow.sh [extra-package...]: remove Neat Dataflow from this machine and prove none is left.
#
# Ours: every neat-dataflow* package; sima-neat* packages whose version contains feature-neat-dataflow; the pyneat
# wheel in ~/pyneat or /media/nvme/pyneat when its version says feature.neat.dataflow; extra-package names given as
# arguments (this run's own packages). Anything else apt would take with them is named and refused before anything
# is removed. Root as the installer gets it: root, else sudo -n, else DEVKIT_PASSWORD (or SUDO_PASSWORD) on stdin
# to sudo -S. The password is never printed and never on a command line; do not run this under set -x.
# The last line is `remove_dataflow: OK, no neat-dataflow package installed` or `remove_dataflow: FAILED ...`.
set -euo pipefail
set +x

MARK=feature-neat-dataflow
fail() { trap - EXIT; echo "remove_dataflow: FAILED, $*"; exit 1; }
trap 'rc=$?; [[ $rc -eq 0 ]] || echo "remove_dataflow: FAILED, step exited $rc"' EXIT

as_root() {
  if [[ ${EUID} -eq 0 ]]; then "$@"; return; fi
  if sudo -n true 2>/dev/null; then sudo -n "$@"; return; fi
  local pw=${DEVKIT_PASSWORD:-${SUDO_PASSWORD:-}}
  [[ -n "${pw}" ]] || fail "no root: not root, no passwordless sudo, no DEVKIT_PASSWORD"
  printf '%s\n' "${pw}" | sudo -S -p '' "$@"
}

# name<TAB>status<TAB>version of every package dpkg knows in a state other than not-installed.
present() {
  dpkg-query -W -f '${Package}\t${db:Status-Abbrev}\t${Version}\n' 'neat-dataflow*' 'sima-neat*' 2>/dev/null |
    awk -F'\t' 'substr($2, 2, 1) != "n"' || true
}
ours() {  # the names to remove, from present()'s lines
  awk -F'\t' -v mark="${MARK}" '$1 ~ /^neat-dataflow/ || index($3, mark) {print $1}'
  local p; for p in "$@"; do echo "${p}"; done
}
wheels() {  # venv<TAB>pyneat version, for each venv that has pyneat
  local seen="" v real version
  for v in "${HOME}/pyneat" /media/nvme/pyneat; do
    [[ -x "${v}/bin/python" ]] || continue
    real=$(realpath "${v}"); [[ " ${seen} " != *" ${real} "* ]] || continue; seen+=" ${real}"
    version=$("${v}/bin/python" -m pip show pyneat 2>/dev/null | sed -n 's/^Version: //p' || true)
    [[ -z "${version}" ]] || printf '%s\t%s\n' "${real}" "${version}"
  done
}
our_wheel() { [[ $(tr '_-' '..' <<<"$1") == *feature.neat.dataflow* ]]; }

echo "remove_dataflow: machine ${RUNNER_NAME:-$(hostname)}, user $(id -un)"
# A DevKit that dropped out of an earlier job says here whether it restarted, and what its kernel said last.
echo "remove_dataflow: up since $(uptime -s 2>/dev/null || echo unknown); kernel log before this boot:"
{ (as_root journalctl -k -b -1 -n 25 --no-pager -o short-iso) 2>/dev/null || true; } |
  awk '/^remove_dataflow: FAILED/ {next} {print "  " $0; n++} END {if (!n) print "  (none kept)"}'
before=$(present)
echo "remove_dataflow: installed before (package, dpkg status, version):"
if [[ -n "${before}" ]]; then sed 's/^/  /' <<<"${before}"; else echo "  (no neat-dataflow* or sima-neat* package)"; fi
w=$(wheels)
echo "remove_dataflow: pyneat wheels before:"
if [[ -n "${w}" ]]; then sed 's/^/  /' <<<"${w}"; else echo "  (none)"; fi

mapfile -t take < <(ours "$@" <<<"${before}" | sort -u)
if (( ${#take[@]} )); then
  # Only packages dpkg knows can be removed; extra names that are not installed are dropped.
  mapfile -t take < <(for p in "${take[@]}"; do awk -F'\t' -v p="${p}" '$1 == p {print $1}' <<<"${before}"; done)
fi
if (( ${#take[@]} )); then
  echo "remove_dataflow: ours: ${take[*]}"
  if plan=$(apt-get remove --purge -s -o Debug::NoLocking=1 "${take[@]}" 2>&1); then
    mapfile -t would < <(awk '$1 == "Purg" || $1 == "Remv" {print $2}' <<<"${plan}" | sed 's/:.*//' | sort -u)
    foreign=()
    for p in "${would[@]}"; do printf '%s\n' "${take[@]}" | grep -qx -- "${p}" || foreign+=("${p}"); done
    if (( ${#foreign[@]} )); then
      fail "apt would also remove ${foreign[*]} (not ours); nothing removed"
    fi
    echo "remove_dataflow: removing ${take[*]}"
    as_root env DEBIAN_FRONTEND=noninteractive apt-get remove --purge -y -o DPkg::Lock::Timeout=300 "${take[@]}" ||
      { echo "remove_dataflow: apt-get failed; dpkg --purge (refuses if anything else depends on them)";
        as_root dpkg --purge --force-remove-reinstreq "${take[@]}" || true; }
  else
    # apt cannot plan (for example a half-installed package): dpkg removes only the named packages and refuses
    # any whose removal would break another installed package.
    echo "remove_dataflow: apt cannot simulate the removal:"; sed 's/^/  /' <<<"${plan}" | tail -20
    echo "remove_dataflow: removing ${take[*]} with dpkg --purge"
    as_root dpkg --purge --force-remove-reinstreq "${take[@]}" || true
  fi
else
  echo "remove_dataflow: nothing of ours installed"
fi

while IFS=$'\t' read -r venv version; do
  [[ -n "${venv}" ]] || continue
  if our_wheel "${version}"; then
    echo "remove_dataflow: uninstalling pyneat ${version} from ${venv}"
    "${venv}/bin/python" -m pip uninstall -y -q pyneat || true
  else
    echo "remove_dataflow: keeping pyneat ${version} in ${venv} (not ours)"
  fi
done <<<"${w}"

after=$(present)
echo "remove_dataflow: installed after:"
if [[ -n "${after}" ]]; then sed 's/^/  /' <<<"${after}"; else echo "  (no neat-dataflow* or sima-neat* package)"; fi
left=$(ours "$@" <<<"${after}" | sort -u | while read -r p; do awk -F'\t' -v p="${p}" '$1 == p {print $1}' <<<"${after}"; done)
left_wheels=$(wheels | while IFS=$'\t' read -r venv version; do our_wheel "${version}" && echo "${venv}:${version}"; done || true)
[[ -z "${left}${left_wheels}" ]] || fail "still installed: $(echo ${left} ${left_wheels})"
trap - EXIT
echo "remove_dataflow: OK, no neat-dataflow package installed"
