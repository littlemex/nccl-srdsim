#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs one hardware validation Job of tests/eks/jobs on an EKS cluster and keeps what it printed.
#
#   tests/eks/run.sh JOB            JOB is a file in tests/eks/jobs without .yaml, such as 1-gin-backend
#   tests/eks/run.sh build          builds the image in the cluster (tests/eks/build-image.yaml)
#   tests/eks/run.sh render JOB     prints the manifest it would apply, and applies nothing
#
# Each manifest is the whole definition of its test: what it requests, where it may run, the commands, and the rule
# that decides PASS or FAIL. The command in it prints "VERDICT <job> PASS" or "VERDICT <job> FAIL" as its last line
# and exits 0 only on PASS. This script substitutes the settings below, applies the Job, waits for it, saves its log
# and its pod's description under RESULTS, deletes the Job, and exits with the Job's verdict.
#
# Settings, from the environment:
#   IMAGE          the validation image (tests/eks/Dockerfile), e.g. <account>.dkr.ecr.<region>.amazonaws.com/srdsim:<tag>
#   NAMESPACE      default srdsim; must exist
#   INSTANCE_TYPE  default p6-b200.48xlarge; the node label the Jobs select
#   GPU_TAINT      default nvidia.com/gpu; the key of the NoSchedule taint the GPU pool puts on its nodes
#   NODE_NAMES     required; a comma-separated list of kubernetes.io/hostname values (no spaces, no other
#                  punctuation) the Jobs are pinned to with a required nodeAffinity. On a shared cluster with many
#                  nodes of INSTANCE_TYPE, this keeps a Job off every node but the ones named here, even though the
#                  caller only has rights to a subset. Single-node Jobs still need two names for the second ("peer")
#                  rank to schedule only on a permitted node; the Job manifest itself decides which rank goes where.
#   TIMEOUT        seconds to wait for the Job, default the Job's own activeDeadlineSeconds + 600
#   RESULTS        default ./eks-results
# For build: REPOSITORY (ECR repository URI), TAG, CONTEXT_URL (an HTTPS URL of a .tar.gz of the repository whose
#   single top-level directory is the repository root: a GitHub archive URL or a presigned S3 URL), and BUILDER_SA (a
#   service account in NAMESPACE that may push to REPOSITORY, through Pod Identity or IRSA).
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
if [ "$name" = build ]; then
    manifest=$HERE/build-image.yaml
    vars="NAMESPACE REPOSITORY TAG CONTEXT_URL BUILDER_SA NODE_NAMES"
else
    manifest=$HERE/jobs/$name.yaml
    vars="NAMESPACE IMAGE INSTANCE_TYPE GPU_TAINT NODE_NAMES"
fi
[ -f "$manifest" ] || { echo "no such job: $manifest" >&2; exit 2; }

# Only the named settings are substituted, each written ${NAME} in the manifest; a shell variable inside a command
# ($x, ${x}) of another name is left as it is. A setting that is empty is an error, not an empty field.
render() {
    local text v
    text=$(cat "$manifest")
    for v in $vars; do
        [ -n "${!v:-}" ] || { echo "set $v" >&2; exit 2; }
        case "${!v}" in *[$'\n'\"\\]*) echo "$v holds a newline, a quote or a backslash" >&2; exit 2 ;; esac
        # Quoted, so that an & in the value (a presigned URL has several) is not read as the matched text.
        text=${text//"\${$v}"/"${!v}"}
    done
    printf '%s\n' "$text"
}

if [ "$dry" -eq 1 ]; then render; exit 0; fi
command -v kubectl >/dev/null || { echo "kubectl is not on PATH" >&2; exit 2; }
job=$(render | sed -n 's/^  name: //p' | head -1)
deadline=$(render | sed -n 's/^  activeDeadlineSeconds: //p' | head -1)
TIMEOUT=${TIMEOUT:-$(( ${deadline:-3600} + 600 ))}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out=$RESULTS/$stamp-$name
mkdir -p "$out"

kubectl -n "$NAMESPACE" delete job "$job" --ignore-not-found --wait=true >/dev/null
render > "$out/manifest.yaml"
kubectl apply -f "$out/manifest.yaml"
# The uid of the Job just applied, so that its pod, and not one left terminating by a Job of the same name deleted
# above, is the one whose log is kept.
uid=$(kubectl -n "$NAMESPACE" get job "$job" -o jsonpath='{.metadata.uid}')
echo "waiting up to ${TIMEOUT}s for job/$job in $NAMESPACE (log: $out/log.txt)"

# Wait for the Job to finish either way; a pod that never schedules is reported with its events. A Job that
# disappears mid-wait (deleted by something other than this script, e.g. the shared cluster's own housekeeping;
# seen for real with a build Job cleaned up between its own completion and this loop's next poll) is a third
# outcome, distinct from "still running": kubectl reports it as NotFound, not as an empty/pending condition list,
# so it is detected here instead of being silently retried until TIMEOUT claims a Job that is not running at all
# "did not finish".
end=$((SECONDS + TIMEOUT))
state=""
gone=0
while [ "$SECONDS" -lt "$end" ]; do
    if ! raw=$(kubectl -n "$NAMESPACE" get job "$job" \
        -o jsonpath='{range .status.conditions[?(@.status=="True")]}{.type}{" "}{end}' 2>&1); then
        case "$raw" in *NotFound*) gone=1; break ;; esac
        sleep 10; continue
    fi
    state=$raw
    case " $state " in *" Complete "*|*" Failed "*) break ;; esac
    sleep 10
done
pod=$(kubectl -n "$NAMESPACE" get pods -l controller-uid="$uid" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
if [ -n "$pod" ]; then
    kubectl -n "$NAMESPACE" logs "$pod" --all-containers > "$out/log.txt" 2>&1 || true
    kubectl -n "$NAMESPACE" describe pod "$pod" > "$out/pod.txt" 2>&1 || true
fi
kubectl -n "$NAMESPACE" get events --field-selector involvedObject.name="${pod:-$job}" > "$out/events.txt" 2>&1 || true
# The verdict is the last line "VERDICT <name> PASS|FAIL [detail]" whose name is this one; the word after the name
# decides, not the end of the line (the build appends the image it pushed).
verdict=$(grep -E "^VERDICT $name (PASS|FAIL)( |\$)" "$out/log.txt" 2>/dev/null | tail -1 || true)
if [ "$gone" -eq 1 ]; then
    echo "the Job object for $job disappeared before this script saw it reach Complete or Failed" \
         "(deleted by something other than this run); this is not the same as still running." \
         "${pod:+log/events for pod $pod were} ${pod:-no pod was found either,} saved under $out for inspection." >&2
    exit 1
fi
case " $state " in
    *" Complete "*) ;;
    *" Failed "*) ;;
    *) echo "job/$job did not finish within ${TIMEOUT}s; it is left running for inspection"; cat "$out/events.txt"; exit 1 ;;
esac
kubectl -n "$NAMESPACE" delete job "$job" --wait=false >/dev/null
# PASS needs both the line and a Job that completed: a PASS printed by a pod that then failed is not a pass.
word=$(printf '%s\n' "$verdict" | awk '{print $3}')
case " $state " in *" Complete "*) if [ "$word" = PASS ]; then echo "$verdict"; exit 0; fi ;; esac
if [ "$word" = PASS ]; then echo "VERDICT $name FAIL (the log says PASS but job/$job did not complete: $state)"
else echo "${verdict:-VERDICT $name FAIL (no verdict line; see $out)}"; fi
exit 1
