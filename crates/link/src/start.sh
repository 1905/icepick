# shellcheck shell=bash
# Loads our image into a machine that runs the public base image, then starts it.
#
# ICEPICK_IMAGE_LINKS is base64 of these lines from image.rs:
#   layer <sha256> <bytes> <link>    in the order to unpack
#   env <NAME>=<value>
#   dir <working directory>
#   run <one word of the start command>
# The links go to curl through a pipe, so no list of arguments gets too long.
set -euo pipefail
work=/icepick-image
step=setup
port=2222
part=$((8 << 20))
streams=16

# curl with a key that is not in its argument list.
as() {
  printf 'header = "Authorization: Bearer %s"\n' "$1" | curl --disable -s -m 15 -K - "${@:2}"
}
# Deletes this machine at its provider, with the key that the provider itself put here. Lium gives none:
# there only Icepick or the time limit ends the machine.
terminate() {
  local answer
  case $ICEPICK_PROVIDER in
    runpod)
      [ -n "${RUNPOD_POD_ID:-}" ] || return 1
      answer=$(as "${RUNPOD_API_KEY:-}" https://api.runpod.io/graphql -H 'Content-Type: application/json' \
        -d '{"query":"mutation { podTerminate(input:{podId:\"'"$RUNPOD_POD_ID"'\"}) }"}') || return 1
      [[ $answer == *'"data"'* && $answer != *'"errors"'* ]] ;;
    vast)
      [ -n "${CONTAINER_ID:-}" ] || return 1
      answer=$(as "${CONTAINER_API_KEY:-}" -o /dev/null -w '%{http_code}' -X DELETE \
        "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/") || return 1
      [ "$answer" = 200 ] || [ "$answer" = 404 ] ;;
    *) return 1 ;;
  esac
}
die() {
  trap - EXIT TERM INT
  set +eu
  echo "icepick: $1" >&2
  # shellcheck disable=SC2046 # one word for each job
  kill $(jobs -p) 2>/dev/null
  rm -rf "$work"/[0-9]*
  # An unpack that stopped halfway can have removed the certificates that terminate() needs.
  [ -s /etc/ssl/certs/ca-certificates.crt ] || export CURL_CA_BUNDLE=$work/ca.crt
  if [ "${2:-}" != now ]; then
    # No SSH server runs yet, so the reason goes out on its port, where line.rs reads it.
    perl -MIO::Socket::INET -e '$SIG{PIPE} = "IGNORE";
      $s = IO::Socket::INET->new(LocalPort => $ARGV[0], Listen => 5, ReuseAddr => 1) or exit;
      while ($c = $s->accept) { print $c "$ARGV[1]\r\n"; close $c }' \
      "$port" "icepick-image-failed $ICEPICK_BOOT_ID $1" &
    sleep 60
  fi
  for i in $(seq 1 30); do
    if terminate; then echo "icepick: the provider deletes this machine" >&2; break; fi
    [ "$ICEPICK_PROVIDER" != lium ] || break
    echo "icepick: this machine is not deleted yet (try $i)" >&2
    sleep 20
  done
  sleep 600
  exit 1
}
# Unlike ERR, this also covers a failure inside a function and never runs in a subshell.
trap 'die "the image start failed (step: $step)"' EXIT
trap 'die "the host stopped the image start" now' TERM INT

free_mb() { df --output=avail -BM "$work" | tail -n 1 | tr -dc 0-9; }
# A full disk is behind most errors of tar and gzip.
fail() {
  local free
  free=$(free_mb)
  [ "${free:-0}" -ge 64 ] || die "disk full"
  die "$1"
}

began=$(date +%s)
sha=() size=() url=() vars=() run=() dir=/ total=0
while read -r kind value; do
  case $kind in
    layer)
      read -r hash bytes link < <(printf '%s\n' "$value")
      sha+=("$hash") size+=("$bytes") url+=("$link")
      total=$((total + bytes)) ;;
    env) vars+=("$value") ;;
    dir) dir=$value ;;
    run) run+=("$value") ;;
  esac
done < <(printenv ICEPICK_IMAGE_LINKS | base64 -d)
unset ICEPICK_IMAGE_LINKS ICEPICK_IMAGE_BOOT value link
mkdir -p "$work"
cp /etc/ssl/certs/ca-certificates.crt "$work/ca.crt"
[ "${#run[@]}" -gt 0 ] || die "the image description is incomplete"
# The download, the same without compression and the result: about 4.5 times the download.
[ "$(free_mb)" -ge $((total * 5 >> 20)) ] || die "not enough disk space: $(free_mb) MB free"

# Prints a curl block for every part that is not complete.
missing() {
  local n from length file
  for n in "${!sha[@]}"; do
    for ((from = 0; from < size[n]; from += part)); do
      length=$((size[n] - from < part ? size[n] - from : part))
      printf -v file '%s/%03d.%05d' "$work" "$n" $((from / part))
      [ "$(stat -c %s "$file" 2>/dev/null)" != "$length" ] || continue
      # The text of a redirect counts too, about 1 kB.
      printf '%s\n' "url = \"${url[n]}\"" "range = $from-$((from + length - 1))" "output = $file" \
        "max-filesize = $((length > 4096 ? length : 4096))" "$1" next
    done
  done
}
# One connection is slower than the line. HTTP/1.1 gives every part its own.
options='fail
silent
globoff
http1.1
location
max-redirs = 5
connect-timeout = 10
speed-limit = 250000
speed-time = 8
max-time = 300
write-out = "%{http_code} %{exitcode}\n"'
step=download
answers=
for round in 1 2 3 4; do
  [ -n "$(missing '')" ] || break
  [ "$round" = 1 ] || sleep 1
  answers=$(missing "$options" | sed '$d' |
    curl --disable --parallel --parallel-immediate --parallel-max "$streams" -K - 2>/dev/null) || true
  refused=$(grep -m 1 -oE '^4(0[0-79]|1[0-9]|2[0-8])' <<< "$answers") || true
  [ -z "$refused" ] || die "Hugging Face refused a part of the engine: HTTP $refused"
  ! grep -q ' 23$' <<< "$answers" || fail "cannot write the download to the disk"
done
[ -z "$(missing '')" ] ||
  die "the download was cut off: $(grep -v ' 0$' <<< "$answers" | sort | uniq -c | sort -rn | awk 'NR == 1 { print "HTTP " $2 ", curl error " $3 }')"
url=()
loaded=$(date +%s)

step=check
# Nothing is unpacked before every layer has the right hash.
check() {
  [ "$(cat "$work/$1".[0-9]* | sha256sum)" = "$2  -" ] || exit 3
  cat "$work/$1".[0-9]* | gzip -dc > "$work/$1.plain" || exit 4
  rm -f "$work/$1".[0-9]*
}
jobs=()
for n in "${!sha[@]}"; do
  check "$(printf %03d "$n")" "${sha[n]}" 2>/dev/null &
  jobs+=($!)
done
for n in "${!sha[@]}"; do
  code=0
  wait "${jobs[n]}" || code=$?
  [ "$code" != 3 ] || die "layer $((n + 1)) has a wrong SHA-256"
  [ "$code" = 0 ] || fail "layer $((n + 1)) cannot be read"
done
step=unpack
for n in "${!sha[@]}"; do
  layer=$work/$(printf %03d "$n").plain
  tar -tf "$layer" --quoting-style=literal > "$work/names" || fail "layer $((n + 1)) cannot be read"
  # Whiteouts hide files of the layers below, never of their own layer. So they come first.
  while IFS= read -r name; do
    name=/${name#./}
    # shellcheck disable=SC2115 # the name after .wh. is never empty
    case ${name##*/} in
      .wh..wh..opq) [ ! -d "${name%/*}" ] || find "${name%/*}" -xdev -mindepth 1 -delete ;;
      .wh..wh.*) ;;
      .wh.?*) rm -rf -- "${name%/*}/${name##*/.wh.}" ;;
    esac || fail "layer $((n + 1)) cannot be unpacked"
  done < "$work/names"
  # The host mounts the anchored names, also after a normal pull.
  tar -xpf "$layer" -C / --numeric-owner --exclude='.wh.*' --anchored \
    --exclude=dev --exclude=proc --exclude=sys \
    --exclude=etc/hosts --exclude=etc/hostname --exclude=etc/resolv.conf ||
    fail "layer $((n + 1)) cannot be unpacked"
  rm -f "$layer"
done
# The library cache of the image does not know the GPU libraries of the host.
ldconfig
rm -rf "${work:?}"/* /icepick-start.sh
echo "icepick: ${#sha[@]} layers, $((total >> 20)) MiB, download $((loaded - began)) s, unpack $(($(date +%s) - loaded)) s" >&2

step=start
# Values of the pod win over those of the image, as in `docker run`.
for name in "${vars[@]}"; do
  if [ "${name%%=*}" = PATH ] || [ ! -v "${name%%=*}" ]; then export "${name?}"; fi
done
cd "$dir"
shopt -s execfail
set +e
exec "${run[@]}"
die "the image has no working start command"
