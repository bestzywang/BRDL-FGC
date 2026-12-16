#!/bin/bash
# CUDA_VISIBLE_DEVICES=4 PYTHONPATH="../../" bash .sh
# ps | grep -ie python | awk '{print $1}' | xargs kill -9 

# Verify the breakdown point
# The following codes are used to run exp_1.py; Change niid to run them
function run_exp1 {
    COMMON_OPTIONS="--use-cuda --identifier all -n 15 -b 32 --momentum 0.99 --lr 0.05 --bucketing 0"
    for seed in  1 2 3
    do
        for atk in  "SF" "IPM" 
        do
            for f in   1 2 3 4 5 6
            do
                for agg in    "rfa" "tm" "cp" "cm" "krum" "avg" "nacp"
                do
                    for niid in  0.5
                    do
                        python exp_1.py $COMMON_OPTIONS --attack $atk --agg $agg -f $f --seed $seed --niid $niid &
                        pids[$!]=$!
                    done
                done

                # wait for all pids
                for pid in ${pids[*]}; do
                    wait $pid
                done
                unset pids
            done
        done
    done
}





