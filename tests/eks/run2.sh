#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs one two-node hardware validation test of tests/eks/jobs on an EKS cluster: a Service plus exactly two Jobs,
# one labeled role=primary and pinned to NODE1, one labeled role=secondary and pinned to NODE2, that talk to each
# other over EFA. tests/eks/run.sh's single-Job model does not fit this shape (one Job's Pods cannot be pinned one
# each to two specific hosts, and a lone Pod cannot serve as the NCCL bootstrap rendezvous for a Pod on another
# host); this script is that shape's counterpart, built the same way: the manifest is the whole definition of the
# test (what each side requests, where it may run, its commands, its verdict), this script only applies it, waits,
# saves what it printed, and cleans up.
#
#   tests/eks/run2.sh JOB            JOB is a file in tests/eks/jobs without .yaml, such as 6-nccl-2node
#   tests/eks/run2.sh render JOB     prints the manifest it would apply, and applies nothing
#
# The manifest's Service is named "srdsim-<job>-primary" and its two Jobs "srdsim-<job>-primary" and
# "srdsim-<job>-secondary" (the Service selects the primary Job's Pods, by the label role: primary on its pod
# template, so the secondary side can reach it by that one stable name for the NCCL unique id handoff over HTTP).
# A manifest may also carry one ConfigMap named "srdsim-<job>" (a script both sides mount); it is deleted with the
# Jobs and the Service.
# Each side's command prints "VERDICT <job>-primary PASS|FAIL" or "VERDICT <job>-secondary PASS|FAIL" as its last
# line and exits 0 only on PASS; both must say PASS, and both Jobs must have completed, for this script to exit 0.
#
# Settings, from the environment:
#   IMAGE          the validation image (tests/eks/Dockerfile)
#   NAMESPACE      default srdsim; must exist
#   INSTANCE_TYPE  default p6-b200.48xlarge; the node label the Jobs select
#   GPU_TAINT      default nvidia.com/gpu; the key of one of the NoSchedule taints the pool puts on its nodes
#   NODE1, NODE2   required kubernetes.io/hostname values; NODE1 runs the primary side, NODE2 the secondary
#   TIMEOUT        seconds to wait for both Jobs, default the primary Job's own activeDeadlineSeconds + 600
#   RESULTS        default ./eks-results
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NAMESPACE=${NAMESPACE:-srdsim}
INSTANCE_TYPE=${INSTANCE_TYPE:-p6-b200.48xlarge}
GPU_TAINT=${GPU_TAINT:-nvidia.com/gpu}
RESULTS=${RESULTS:-./eks-results}

usage() { sed -n '3,7p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
[ $# -ge 1 ] || usage
dry=0
if [ "$1" = render ]; then dry=1; shift; [ $# -eq 1 ] || usage; fi
name=$1
manifest=$HERE/jobs/$name.yaml
[ -f "$manifest" ] || { echo "no such job: $manifest" >&2; exit 2; }
# The installer pin comes from the checkout's versions.env, never from the environment or the image, so a manifest
# that names it (test 12) judges the repository's pin.
EFA_INSTALLER_VERSION=$(. "$HERE/../../versions.env" && echo "$EFA_INSTALLER_VERSION")
EFA_INSTALLER_SHA256=$(. "$HERE/../../versions.env" && echo "$EFA_INSTALLER_SHA256")
vars="NAMESPACE IMAGE INSTANCE_TYPE GPU_TAINT NODE1 NODE2 EFA_INSTALLER_VERSION EFA_INSTALLER_SHA256"

# Same substitution rule as run.sh: only the named settings, each written ${NAME}, each required and single-line.
render() {
    local text v
    text=$(cat "$manifest")
    for v in $vars; do
        [ -n "${!v:-}" ] || { echo "set $v" >&2; exit 2; }
        case "${!v}" in *[$'\n'\"\\]*) echo "$v holds a newline, a quote or a backslash" >&2; exit 2 ;; esac
        text=${text//"\${$v}"/"${!v}"}
    done
    printf '%s\n' "$text"
}

if [ "$dry" -eq 1 ]; then render; exit 0; fi
command -v kubectl >/dev/null || { echo "kubectl is not on PATH" >&2; exit 2; }
primary="srdsim-$name-primary"
secondary="srdsim-$name-secondary"
# The verdict line each side prints names itself "<name>-primary"/"<name>-secondary" (tests/eks/run.sh's
# convention: the Job resource is "srdsim-<name>", the name in the VERDICT line is not), not the Job's own name.
vprimary="$name-primary"
vsecondary="$name-secondary"
deadline=$(render | sed -n 's/^  activeDeadlineSeconds: //p' | head -1)
TIMEOUT=${TIMEOUT:-$(( ${deadline:-3600} + 600 ))}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out=$RESULTS/$stamp-$name
mkdir -p "$out"

kubectl -n "$NAMESPACE" delete job "$primary" "$secondary" --ignore-not-found --wait=true >/dev/null
kubectl -n "$NAMESPACE" delete service "$primary" --ignore-not-found --wait=true >/dev/null
kubectl -n "$NAMESPACE" delete configmap "srdsim-$name" --ignore-not-found --wait=true >/dev/null
render > "$out/manifest.yaml"
kubectl apply -f "$out/manifest.yaml"
uid_p=$(kubectl -n "$NAMESPACE" get job "$primary" -o jsonpath='{.metadata.uid}')
uid_s=$(kubectl -n "$NAMESPACE" get job "$secondary" -o jsonpath='{.metadata.uid}')
echo "waiting up to ${TIMEOUT}s for job/$primary and job/$secondary in $NAMESPACE (logs under $out/)"

# cond prints the Job's true conditions, or "GONE" when kubectl reports the Job itself as NotFound -- distinct
# from an empty/pending condition list, so a Job deleted by something other than this script (the shared
# cluster's own housekeeping has done this to a Job between its own completion and this loop's next poll) is
# not mistaken for "still running" and waited out to TIMEOUT.
cond() {
    local raw
    if ! raw=$(kubectl -n "$NAMESPACE" get job "$1" \
        -o jsonpath='{range .status.conditions[?(@.status=="True")]}{.type}{" "}{end}' 2>&1); then
        case "$raw" in *NotFound*) echo GONE; return ;; esac
        echo ""; return
    fi
    echo "$raw"
}
done_state() { case " $1 " in *" Complete "*|*" Failed "*|*GONE*) return 0 ;; *) return 1 ;; esac; }
is_gone() { case " $1 " in *GONE*) return 0 ;; *) return 1 ;; esac; }

end=$((SECONDS + TIMEOUT))
state_p="" state_s=""
while [ "$SECONDS" -lt "$end" ]; do
    state_p=$(cond "$primary"); state_s=$(cond "$secondary")
    done_state "$state_p" && done_state "$state_s" && break
    sleep 10
done

save() {  # save ROLE JOB UID
    local role=$1 job=$2 uid=$3 pod
    pod=$(kubectl -n "$NAMESPACE" get pods -l controller-uid="$uid" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
    [ -n "$pod" ] || return 0
    kubectl -n "$NAMESPACE" logs "$pod" --all-containers > "$out/$role-log.txt" 2>&1 || true
    kubectl -n "$NAMESPACE" describe pod "$pod" > "$out/$role-pod.txt" 2>&1 || true
    kubectl -n "$NAMESPACE" get pod "$pod" -o jsonpath='{.status.containerStatuses[0].imageID}{"\n"}' \
        > "$out/$role-image.txt" 2>/dev/null || true
    kubectl -n "$NAMESPACE" get events --field-selector involvedObject.name="$pod" > "$out/$role-events.txt" 2>&1 || true
}
save primary "$primary" "$uid_p"
save secondary "$secondary" "$uid_s"

verdict() {  # verdict ROLE VNAME -> the last line "VERDICT VNAME PASS|FAIL ..." whose name is this side's
    grep -E "^VERDICT $2 (PASS|FAIL)( |\$)" "$out/$1-log.txt" 2>/dev/null | tail -1 || true
}
v_p=$(verdict primary "$vprimary"); v_s=$(verdict secondary "$vsecondary")
w_p=$(printf '%s\n' "$v_p" | awk '{print $3}'); w_s=$(printf '%s\n' "$v_s" | awk '{print $3}')

kubectl -n "$NAMESPACE" delete job "$primary" "$secondary" --ignore-not-found --wait=false >/dev/null
kubectl -n "$NAMESPACE" delete service "$primary" --ignore-not-found --wait=false >/dev/null
kubectl -n "$NAMESPACE" delete configmap "srdsim-$name" --ignore-not-found --wait=false >/dev/null

if is_gone "$state_p" || is_gone "$state_s"; then
    echo "the Job object for job/$primary and/or job/$secondary disappeared before this script saw it reach" \
         "Complete or Failed (deleted by something other than this run); this is not the same as still running." \
         "See $out/ for whatever pod log/events survived." >&2
    exit 1
fi
if ! done_state "$state_p" || ! done_state "$state_s"; then
    echo "job/$primary ($state_p) and/or job/$secondary ($state_s) did not finish within ${TIMEOUT}s; see $out/"
    exit 1
fi
img_p=$(cat "$out/primary-image.txt" 2>/dev/null); img_s=$(cat "$out/secondary-image.txt" 2>/dev/null)
echo "image (primary):   ${img_p:-unknown}"
echo "image (secondary): ${img_s:-unknown}"
echo "${v_p:-VERDICT $vprimary FAIL (no verdict line; see $out/primary-log.txt)}"
echo "${v_s:-VERDICT $vsecondary FAIL (no verdict line; see $out/secondary-log.txt)}"
# A verdict that cannot say which image produced it is not a pass; two digests under one tag are worth knowing.
# The verdict lines come first so that the terminal still shows what the test itself said.
[ -n "$img_p" ] && [ -n "$img_s" ] || { echo "no image digest recorded for one side; not a pass (see $out/)" >&2; exit 1; }
[ "$img_p" = "$img_s" ] || echo "WARNING: the two sides ran different images" >&2
ok_p=0; ok_s=0
case " $state_p " in *" Complete "*) [ "$w_p" = PASS ] && ok_p=1 ;; esac
case " $state_s " in *" Complete "*) [ "$w_s" = PASS ] && ok_s=1 ;; esac
[ "$ok_p" -eq 1 ] && [ "$ok_s" -eq 1 ] && exit 0
exit 1
