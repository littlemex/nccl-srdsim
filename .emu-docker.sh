# scratch helper, not committed: run a script in a container with the repo at /src and /tmp/out at /out.
# The runner allows HTTPS egress only, so apt is pointed at https mirrors and trusts the host's CA bundle.
emu_run() {
  local img="$1" script="$2"; shift 2
  case "$img" in ubuntu:*) img="public.ecr.aws/docker/library/$img";; esac
  cp /etc/ssl/certs/ca-certificates.crt /tmp/host-ca.crt
  cat > /tmp/emu-prelude.sh <<'P'
set -e
sed -i 's#http://#https://#g' /etc/apt/sources.list.d/*.sources /etc/apt/sources.list 2>/dev/null || true
echo 'Acquire::https::CAInfo "/host-ca.crt";' > /etc/apt/apt.conf.d/99host-ca
exec bash "$1"
P
  docker run --rm -v "$PWD:/src" -v /tmp/out:/out -v /tmp/host-ca.crt:/host-ca.crt:ro -v /tmp/emu-prelude.sh:/emu-prelude.sh:ro "$@" "$img" bash /emu-prelude.sh "$script"
}
