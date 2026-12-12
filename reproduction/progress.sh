#!/bin/bash
# Show how far the run queue (reproduction/run_queue.sh) has got. Read-only: safe to run at any time.
#   bash reproduction/progress.sh            one snapshot
#   watch -n 30 bash reproduction/progress.sh    refresh every 30 seconds (Ctrl+C to stop watching)

cd /home/aodhan/projects/expressive-losses || exit 1

echo "Time now: $(date '+%a %d %b %H:%M')"
if tmux has-session -t queue 2>/dev/null; then
    echo "Queue: RUNNING (tmux session 'queue')"
else
    echo "Queue: NOT RUNNING (finished, or stopped)"
fi
echo

# name : folder : total epochs
for entry in \
    "CC-IBP a=1e-2 seed 1:model_cifar_ccibp_seed1:160" \
    "MTL-IBP a=3e-3:model_cifar_mtlibp_a3e-3:160" \
    "MTL-IBP a=7e-3:model_cifar_mtlibp_a7e-3:160" \
    "CC-IBP eps=8/255:model_cifar8_ccibp:260" \
    "CC-IBP a=1.0:model_cifar_ccibp_a1:160"; do
    IFS=: read -r name dir epochs <<< "$entry"

    if [ ! -d "$dir" ]; then
        printf "%-22s waiting\n" "$name"
        continue
    fi
    if [ -f "$dir/VERIFY_DONE" ]; then
        printf "%-22s DONE\n" "$name"
        sed -n '3,$p' "$dir/summary.txt" 2>/dev/null
        continue
    fi
    if [ ! -f "$dir/TRAIN_DONE" ]; then
        # last progress line of the training log, e.g. "[T] epoch=7, nat_loss=..., eps=0.0000:  81%|"
        last=$(tail -c 4000 "$dir/train_output.txt" 2>/dev/null | tr '\r' '\n' | grep "epoch=" | tail -1)
        epoch=$(echo "$last" | sed -E 's/.*epoch=([0-9]+).*/\1/')
        printf "%-22s TRAINING  epoch %s of %s\n" "$name" "${epoch:-?}" "$epochs"
        echo "    $(echo "$last" | sed -E 's/:[ ]+[0-9]+%.*//' | cut -c1-110)"
    else
        ckpt=$(ls -t "$dir"/*_ckpt_last 2>/dev/null | head -1)
        n=$(ls "${ckpt}_ver" 2>/dev/null | grep -c '\.p$')
        printf "%-22s VERIFYING  %s of 1000 images\n" "$name" "$n"
    fi
done

echo
echo "GPU: $(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader)"
if grep -q "FAILED" reproduction/queue_log.txt 2>/dev/null; then
    echo "PROBLEM in queue log:"
    grep "FAILED" reproduction/queue_log.txt
fi
