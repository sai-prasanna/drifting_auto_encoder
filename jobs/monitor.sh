#!/bin/bash
# Monitor dae jobs: wait for completion, print results summary

JOBS=(2388970 2388971 2388972)
NAMES=(uncond wta cohesion)
LOGS=(jobs/logs/uncond_2388970.out jobs/logs/wta_2388971.out jobs/logs/cohesion_2388972.out)
OUTPUTS=(outputs/mnist_uncond_50k.png outputs/mnist_wta_k10_30k.png outputs/mnist_cohesion_k10_30k.png)

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder

echo "=== Job Status ==="
for i in "${!JOBS[@]}"; do
    jid=${JOBS[$i]}
    name=${NAMES[$i]}
    state=$(squeue -j $jid -h -o "%T" 2>/dev/null || echo "DONE")
    echo "  $jid ($name): $state"
done

echo ""
echo "=== Results Summary ==="
for i in "${!JOBS[@]}"; do
    name=${NAMES[$i]}
    log=${LOGS[$i]}
    out=${OUTPUTS[$i]}
    echo ""
    echo "--- $name ---"
    if [ -f "$log" ]; then
        grep -E "loss=|Separation|Done|Error|Traceback" "$log" | tail -15
    else
        echo "  (log not found yet)"
    fi
    if [ -f "$out" ]; then
        echo "  Output: $out ✓"
    else
        echo "  Output: not yet"
    fi
done
