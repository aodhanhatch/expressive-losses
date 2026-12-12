#!/bin/bash
# Queue of the remaining reproduction runs, one after another: train, verify the first 1000 test
# images, summarise, count unstable ReLUs. Safe to re-run: finished steps are skipped and an
# interrupted verification continues from the last image it saved.
#
# Start it inside tmux from the repo folder:
#   tmux new -s queue
#   bash reproduction/run_queue.sh 2>&1 | tee -a reproduction/queue_log.txt
# Detach with Ctrl+B then D. Progress: tail reproduction/queue_log.txt

cd /home/aodhan/projects/expressive-losses || exit 1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate expressive-losses

# Shared training flags for CIFAR-10 at eps = 2/255 (README) and at 8/255 (README)
TRAIN_2="--method=fast --scheduler_opts=start=2,length=80 --lr-decay-milestones=120,140 --num-epochs=160 --config=config/cifar_2_255.json --model=cnn --train_att_n_steps 8 --train_att_step_size 0.25 --test_att_n_steps 40 --test_att_step_size 0.1 --attack_eps_factor 2.1 --test-interval 20"
TRAIN_8="--method=fast --scheduler_opts=start=2,length=80 --lr-decay-milestones=180,220 --num-epochs=260 --config=config/cifar.json --model=cnn --train_att_n_steps 1 --train_att_step_size 10.0 --test_att_n_steps 40 --test_att_step_size 0.1 --test-interval 20"

# run_one <dir> <config> "<training flags>"
run_one() {
    local dir=$1 config=$2 flags=$3
    echo
    echo "################ $dir   started $(date)"
    mkdir -p "$dir"

    if [ ! -f "$dir/TRAIN_DONE" ]; then
        python train.py --dir="$dir" $flags 2>&1 | tee -a "$dir/train_output.txt"
        if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "TRAINING FAILED for $dir, skipping it"; return 1; fi
        touch "$dir/TRAIN_DONE"
    fi
    local ckpt
    ckpt=$(ls -t "$dir"/*_ckpt_last 2>/dev/null | head -1)
    if [ -z "$ckpt" ]; then echo "no checkpoint found in $dir, skipping it"; return 1; fi
    echo "checkpoint: $ckpt   training finished $(date)"

    if [ ! -f "$dir/VERIFY_DONE" ]; then
        # continue after the last saved image if a previous verification was interrupted
        local start
        start=$(ls "${ckpt}_ver" 2>/dev/null | grep -c '\.p$')
        echo "verifying from image $start"
        python verify.py --config="$config" --model=cnn --ib_batch_size 500 \
            --oval_bab_config ./bab_configs/cnn7_naive_wsl.json --oval_bab_timeout 1800 \
            --load "$ckpt" --test_att_n_steps 40 --test_att_step_size 0.035 \
            --start_idx "$start" --end_idx 1000 2>&1 | tee -a "$dir/verify_output.txt" > /dev/null
        if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "VERIFICATION FAILED for $dir"; return 1; fi
        touch "$dir/VERIFY_DONE"
    fi
    echo "verification finished $(date)"
    python reproduction/summarize_ver.py "${ckpt}_ver" 1000 | tee "$dir/summary.txt"
    CROWN_N=1000 python reproduction/unstable_relus.py --config="$config" --model=cnn --load "$ckpt" \
        --end_idx 1000 2>&1 | awk '/^checkpoint:/{f=1} f' | tee "$dir/unstable_relus.txt"
}

# 4. Second seed of the CC-IBP baseline (alpha = 1e-2), to measure seed variation.
# Not seed 0: train.py uses "args.seed or config seed", so --seed 0 silently falls back to the default 100.
run_one model_cifar_ccibp_seed1 config/cifar_2_255.json "$TRAIN_2 --ccibp --l1_coeff 3e-6 --ccibp_coeff 1e-2 --seed 1"

# 5. MTL-IBP at the two other alphas in the paper's Table 8
run_one model_cifar_mtlibp_a3e-3 config/cifar_2_255.json "$TRAIN_2 --mtlibp --l1_coeff 3e-6 --mtlibp_coeff 3e-3"
run_one model_cifar_mtlibp_a7e-3 config/cifar_2_255.json "$TRAIN_2 --mtlibp --l1_coeff 3e-6 --mtlibp_coeff 7e-3"

# 6. Table 1 at eps = 8/255, CC-IBP (README command)
run_one model_cifar8_ccibp config/cifar.json "$TRAIN_8 --ccibp --l1_coeff 0 --ccibp_coeff 0.5"

# 7. CC-IBP at alpha = 1 (pure IBP loss) at eps = 2/255, for the far end of the alpha curve
run_one model_cifar_ccibp_a1 config/cifar_2_255.json "$TRAIN_2 --ccibp --l1_coeff 3e-6 --ccibp_coeff 1.0"

echo
echo "################ queue finished $(date)"
