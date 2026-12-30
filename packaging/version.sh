# For `source`: which Icepick this is, in one place for all systems. Afterwards `version` is the one of Cargo.toml, and ICEPICK_BUILD goes
# into the programs: `v0.3.0-0-g2b06b1e3a 1766571600`, the tag, the changes after it, the commit, and the time in UTC.
# Icepick Dev has no tags: `version` is 0.3.0-dev.12 then, with the number from ICEPICK_NUMBER (packaging/dev).
# When building outside a git checkout, record the commit with: packaging/version.sh git.
version=$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' Cargo.toml)
sources() {
  # Also files that nobody has added yet: they go to the build machine too.
  local dirty; dirty=$(git status --porcelain) || return 1
  [[ -z $dirty ]] && dirty="" || dirty=-dirty
  echo "$(git describe --tags --long --abbrev=9 --match 'v[0-9]*' 2>/dev/null || git rev-parse --short=9 HEAD)$dirty"
}
if [[ ${1:-} == git ]]; then sources; exit; fi
# packaging/all.sh asks once, so all packages have the same time.
if [[ -z ${ICEPICK_BUILD:-} ]]; then
  from=${ICEPICK_GIT:-$(sources)} || { echo "FAILED: nobody knows from which commit this is. Set ICEPICK_GIT or build from a git checkout" >&2; exit 1; }
  [[ $from != *-dirty ]] || { echo "FAILED: there are changes that are not committed. A package comes from a commit" >&2; exit 1; }
  if [[ $from == *-0-g* && ${from%-0-g*} != "v$version" ]]; then
    echo "FAILED: the tag is ${from%-0-g*}, and Cargo.toml says $version" >&2; exit 1
  fi
  export ICEPICK_BUILD="$from $(date +%s)"
fi
if [[ ${ICEPICK_EDITION:-} == dev ]]; then
  [[ ${ICEPICK_NUMBER:-} =~ ^[1-9][0-9]*$ ]] || { echo "FAILED: this try has no number. Use ICEPICK_EDITION=dev builds" >&2; exit 1; }
  version+=-dev.$ICEPICK_NUMBER; export ICEPICK_VERSION=$version
elif [[ -n ${ICEPICK_VERSION:-} ]]; then
  echo "FAILED: only Icepick Dev has another version than Cargo.toml" >&2; exit 1
fi
# The Git tag, if this is exactly the release with it. Otherwise empty.
tag=${ICEPICK_BUILD%% *}; [[ $tag == *-0-g* ]] && tag=${tag%-0-g*} || tag=""
commit=${ICEPICK_BUILD%% *}; commit=${commit##*-g}
# Checks what a finished program says about itself. It says the time of its computer, so that is not compared.
says() {  # <program>
  local said; said=$("$1" --version)
  if [[ ${ICEPICK_EDITION:-} == dev ]]; then
    # The window says "Icepick Dev", and only its first letter is made small here.
    [[ ${said,} == "icepick-dev $version ("*"commit $commit, built "*")" || ${said,} == "icepick Dev $version ("*"commit $commit, built "*")" ]] ||
      { echo "FAILED: $1 calls itself $said" >&2; exit 1; }
  else
    [[ ${said,} == "icepick $version ("*"commit $commit, built "*")" ]] || { echo "FAILED: $1 calls itself $said" >&2; exit 1; }
  fi
  [[ -z $tag || $said == *"($tag, "* ]] || { echo "FAILED: $1 does not know its tag: $said" >&2; exit 1; }
}
