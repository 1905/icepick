#!/bin/bash
# Software comes from the image. The agent downloads and verifies model chunks.
set -Eeuo pipefail
terminate() {
  local out payload code
  case "${ICEPICK_PROVIDER:-runpod}" in
    runpod)
      [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ] || return 1
      local q="$RUNPOD_POD_ID" j
      q="${q//\\/\\\\}"; q="${q//\"/\\\"}"
      j="mutation { podTerminate(input:{podId:\"$q\"}) }"
      j="${j//\\/\\\\}"; j="${j//\"/\\\"}"
      payload="{\"query\":\"$j\"}"
      out=$(curl -fsS -m 15 https://api.runpod.io/graphql -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" -d "$payload") || return 1
      [[ "$out" == *'"data"'* && "$out" == *'"podTerminate"'* && ( "$out" != *'"errors"'* || "$out" == *'"errors":null'* || "$out" == *'"errors":[]'* || "$out" == *'"errors": null'* || "$out" == *'"errors": []'* ) ]] ;;
    vast)
      [ -n "${CONTAINER_API_KEY:-}" ] && [[ "${CONTAINER_ID:-}" =~ ^[0-9]+$ ]] || return 1
      code=$(curl -s -o /dev/null -w '%{http_code}' -m 15 -X DELETE -H "Authorization: Bearer $CONTAINER_API_KEY" "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/") || return 1
      [ "$code" = 200 ] || [ "$code" = 404 ] ;;
    lium)
      # Lium has no in-pod delete credential; client must delete pod to stop billing before termination_hours.
      echo "lium: no in-pod delete credential; stopping container only (client cleanup or server termination_hours required)" >&2
      return 2 ;;
    *) return 1 ;;
  esac
}
die() {
  trap - ERR TERM INT
  set +e
  echo "icepick image startup failed, terminating instance" >&2
  for ((i=1; i<=30; i++)); do
    terminate
    rc=$?
    if [ "$rc" -eq 0 ]; then
      echo "icepick instance termination accepted" >&2
      exit 1
    elif [ "$rc" -eq 2 ]; then
      echo "icepick instance cannot self-terminate on ${ICEPICK_PROVIDER:-unknown}; client cleanup required" >&2
      exit 1
    fi
    if [ "$i" -lt 30 ]; then sleep 20; fi
  done
  echo "icepick instance termination failed; manual cleanup required" >&2
  exit 1
}
trap die ERR TERM INT
export ICEPICK_T_BOOT0=$(date +%s.%N)
export ICEPICK_T_APT=$ICEPICK_T_BOOT0 ICEPICK_T_ZIP=$ICEPICK_T_BOOT0
test -x /icepick/icepick-agent
test -x /app/llama-server
if [ "${ICEPICK_CONNECTION:-ssh}" = ssh ]; then
  test -x /usr/sbin/sshd
  test -n "${ICEPICK_CONNECTION_HOST_KEY:-}"
  test -n "${ICEPICK_CONNECTION_PUBLIC_KEY:-}"
  umask 077
  mkdir -p /icepick/cloud-ssh /run/sshd
  rm -f /icepick/cloud-ssh/sshd.pid # from an earlier start of this container, it would hide that sshd did not come up
  printf '%s' "$ICEPICK_CONNECTION_HOST_KEY" | base64 -d > /icepick/cloud-ssh/host
  # Only with ICEPICK_VPN=1: the proxy of the agent for the user's own traffic.
  vpn='' vpn_key=''
  if [ "${ICEPICK_VPN:-}" = 1 ]; then vpn=' 127.0.0.1:8082' vpn_key=',permitopen="127.0.0.1:8082"'; fi
  printf 'restrict,port-forwarding,permitopen="127.0.0.1:8080",permitopen="127.0.0.1:8081"%s %s\n' "$vpn_key" "$ICEPICK_CONNECTION_PUBLIC_KEY" > /icepick/cloud-ssh/authorized_keys
  cat > /icepick/cloud-ssh/config <<ICEPICK_SSH_CONFIG
Port 2222
ListenAddress 0.0.0.0
HostKey /icepick/cloud-ssh/host
PidFile /icepick/cloud-ssh/sshd.pid
AuthorizedKeysFile /icepick/cloud-ssh/authorized_keys
PermitRootLogin prohibit-password
PubkeyAuthentication yes
PasswordAuthentication no
KbdInteractiveAuthentication no
UsePAM yes
AllowUsers root
AllowTcpForwarding local
PermitOpen 127.0.0.1:8080 127.0.0.1:8081$vpn
AllowAgentForwarding no
X11Forwarding no
PermitTTY no
ForceCommand /bin/false
ICEPICK_SSH_CONFIG
  /usr/sbin/sshd -t -f /icepick/cloud-ssh/config
  # sshd sends small packets at once only when it runs a shell. Without that, the end of an answer waits for a whole round trip.
  # A connection inherits TCP_NODELAY from the socket that listens, so we open that one and hand it over as systemd does (fd 3).
  env -u ICEPICK_MODEL_R2 perl -e '
    use Socket qw(:DEFAULT IPPROTO_TCP TCP_NODELAY); $^F = 3; my $s; open STDIN, "<", "/dev/null";
    socket($s, PF_INET, SOCK_STREAM, 0) && setsockopt($s, SOL_SOCKET, SO_REUSEADDR, 1) && setsockopt($s, IPPROTO_TCP, TCP_NODELAY, 1)
      && bind($s, sockaddr_in(2222, INADDR_ANY)) && listen($s, 128) && fileno($s) == 3 or die "ssh socket: $!";
    @ENV{"LISTEN_FDS", "LISTEN_PID"} = (1, $$); exec @ARGV' /usr/sbin/sshd -D -f /icepick/cloud-ssh/config &
  door=$!
  for ((i=0; i<50; i++)); do [ -s /icepick/cloud-ssh/sshd.pid ] && break; kill -0 "$door" 2> /dev/null || break; sleep 0.1; done
  # It is the only way to a machine that costs money: if that did not work, the plain way.
  if [ ! -s /icepick/cloud-ssh/sshd.pid ]; then
    kill "$door" 2> /dev/null || true; wait "$door" 2> /dev/null || true
    env -u ICEPICK_MODEL_R2 /usr/sbin/sshd -f /icepick/cloud-ssh/config
  fi
  unset ICEPICK_CONNECTION_HOST_KEY ICEPICK_CONNECTION_PUBLIC_KEY
else
  test -x /icepick/bin/cloudflared
fi
shopt -s execfail
set +e
exec /icepick/icepick-agent
die
