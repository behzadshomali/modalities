#!/bin/bash
#SBATCH --job-name=acc_rebuttal_266M
#SBATCH --output=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.out
#SBATCH --error=/leonardo_scratch/large/userexternal/bshomali/MTP_woAlignemnt_small/logs/downstream_evals/%x-%A_%a.err
#SBATCH --gpus-per-node=2
#SBATCH --nodes=1
#SBATCH --partition=boost_usr_prod
#SBATCH --time=23:59:00
#SBATCH --exclusive
#SBATCH --account=aifac_s07_154
#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=1
#SBATCH --qos=normal
#SBATCH --mem=0
#SBATCH --array=0-6

export CXX=g++
export CC=gcc
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONDONTWRITEBYTECODE=1
export NCCL_IB_TIMEOUT=50
export UCX_RC_TIMEOUT=4s
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
export NCCL_IB_RETRY_CNT=10

export DEVICES_PER_NODE=1
export NUM_NODES="$SLURM_JOB_NUM_NODES"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
 
set -x

WORKING_DIR=/leonardo_work/AIFAC_S07_154/bshomali/modalities/
cd $WORKING_DIR


source $(conda info --base)/etc/profile.d/conda.sh
source /leonardo_work/AIFAC_S07_154/bshomali/olmes/.venv/bin/activate
source ~/export_env_variables.sh




MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=$((6000 + SLURM_ARRAY_TASK_ID))
 

echo "START TIME: $(date)"
begin_time=$(date +%s) 

# ---------------------------------------------------------------------------
# FOLDER_MAPPING_ARRAY: add one "FOLDER:RUN_ID" entry per line.
# The SLURM array index selects which entry this task processes.
# Remember to update --array=0-(N-1) above when adding/removing entries.
# ---------------------------------------------------------------------------
FOLDER_MAPPING_ARRAY=(
    # --- rebuttal ablations, 266M, 6.85B tokens, finished 2026-09-17 (jobs 57999036 / 58000976) ---
    "2026-09-17__11-23-49_232b864136aae190:sgwobvs6"   # task5  5MTP_hardMTP
    "2026-09-17__11-23-49_b093e91c46c92318:svbn2ceo"   # task5  5MTP_alignNextToken
    "2026-09-17__11-23-49_aff718f1f03da09c:w9otspg4"   # task5  5MTP_alignPermutedHorizon
    "2026-09-17__11-23-49_552542bf20957b6f:a3rh2fbe"   # task5  7MTP_alignNextToken
    "2026-09-17__11-23-49_1488ebed7a9613e3:ruy56yqo"   # task5  7MTP_alignPermutedHorizon
    "2026-09-17__11-13-45_875391c5ddc4fee1:bmp7wfgz"   # task9  5MTP_noLNS
    "2026-09-17__11-13-49_b65b7680ac2c565c:azopygky"   # task10 5MTP_sharedLoopNorm

    # --- previous campaign (952M large, 27B), kept for reference ---
    # "large_5MTP_27B:ebff9378eb9cbb9d"                 # LoopMTP L=5, hidden-state aligned
    # "large_5MTP_wohidden_27B:76dc3945c4bdea62"        # LoopMTP L=5, no hidden-state alignment
    # "large_7MTP_27B:5e3ffcfe122f117d"                 # LoopMTP L=7, hidden-state aligned
    # "large_7MTP_wohidden_27B:2da3b122f7a7e93e"        # LoopMTP L=7, no hidden-state alignment
    # "large_BASELINE_952M_27B:7ebe2577142e9639"        # non-recurrent baseline

    # --- previous campaign (266M), kept for reference ---
    # "2026-07-23__01-35-09_5ede711f63427265:m0x4lpif" #baseline_266M_seed540
    # "2026-07-23__01-42-10_fe2b12c3f5cef599:78359y3g" #baseline_266M_seed3812

    # "2026-07-03__16-00-00_14da840436bab578:3uc8vgsu"
    
    # "2026-07-20__10-51-54_f694ea2424997bb1:hrj4yxyw"
    
    # "2026-07-01__03-41-40_810df85b00591a9f:3mzkg1il"
    # "2026-07-02__02-23-06_214654766c13a8e9:v6xhkbsy"
    # "2026-07-02__02-39-09_45c97e650685f018:3yieq5b9"
    # "2026-07-02__02-39-05_f1d2617843ed5124:ofswku5a"
    # "2026-07-03__15-56-33_0f021f0f5a1a9dcd:cup1kxkr"
    # "2026-07-06__17-55-01_490f7d373834220a:j2hr9q4y"

    # "2026-06-27__02-26-29_c4453740dd482d2e:7sdzrx9z"
    # "2026-06-27__04-15-21_2e41101e5a28cd10:uzit1lot"
    # "2026-06-27__09-07-52_8155b19fb9f32e5e:hy2t0sm4"
    # "2026-06-27__09-37-34_6d80bb1d50da2c80:8goqbsco"
    # "2026-06-27__09-42-01_c3c01710302a2f2d:wvs5qm2l"
    # "2026-06-27__09-48-31_ffbf2128f0df13d8:q0118tgh"
    # "2026-06-27__11-36-39_1d9cfaaa1bbd8270:334h62eh"
    # "2026-06-27__12-05-31_1c09a3d8423c6c03:2se83ggv"
    # "2026-06-27__12-52-56_ce49d3efba5aa46b:s2mno616"
    # "2026-06-27__13-18-31_8794656fc132e803:8i3wxabe"
    # "2026-06-27__15-24-11_09aa808bdaf8bdf1:l750yzms"
    # "2026-06-27__16-25-37_046e4623b21f5c30:05csok01"

    # "2026-06-25__18-19-52_43e211e2ca96ec26:auo7s7j7"
    # "2026-06-25__21-47-03_0fdac7e70784e0d6:28dse2e6"
    # "2026-06-25__22-00-02_0b3b227ff4edd7c8:9ayq4fk2"
    # "2026-06-25__22-16-22_31521db8019cac5d:uvxwgurv"
    # "2026-06-25__22-16-36_4a263c53e4cc2f9d:daoqr7ls"
    # "2026-06-25__22-24-45_61eb62a2d3e6d7b8:yczqqg8g"
    # "2026-06-25__22-32-02_1509fa6a37aa5806:kttb6y1m"
    # "2026-06-25__22-45-03_7e9c6fa8cef9d150:msu0xvvx"
    # "2026-06-25__22-58-13_5a113b7e0ae50939:ocz4wvxi"
    # "2026-06-26__01-30-35_975d6b0980cb0739:br1f00nv"
    # "2026-06-26__01-58-28_4214afe742805d0b:0eaw8kvc"
    # "2026-06-26__02-19-36_f3cdaeb860228034:5klveozl"
    # "2026-06-26__04-03-52_5e871859f9b0918c:ixuhzgh7"
    # "2026-06-26__04-18-57_ca1caa5f37a41b5b:ybt15lqg"
    # "2026-06-26__04-25-54_c5453b777f51b8d6:kvd3m7fr"
    # "2026-06-26__04-35-57_57b0477f6496f613:heeok3gv"
    # "2026-06-26__05-51-22_1c925434ce13562d:zx1f5we1"
    # "2026-06-26__07-05-15_5870355a87395643:56qfh9cj"
    # "2026-06-26__07-44-37_6c569ea414db7adb:flimd1yv"
    # "2026-06-26__08-10-06_f3825211329086a6:69qkfkau"
    # "2026-06-26__09-51-32_342cd6c98a0743d5:pclwjcsh"
    # "2026-06-26__10-09-15_100bb1b44c86e03a:p1g8peur"
    # "2026-06-26__10-11-09_3f3eaa48cc0cf229:hdz4ix94"
    # "2026-06-26__13-36-40_39a6751133f029f3:3uoc43h5"
    # "2026-06-26__14-31-33_affd2d8e40680dce:4hw01o0k"
    # "2026-06-26__15-24-04_287f977620f5b495:u3aevpc3"
    # "2026-06-26__15-44-07_ae5c1df46c5ba49d:ct3si1nv"
    # "2026-06-26__22-41-02_63c7c8fa2ee2d2f4:a0bltv2j"
    # "2026-06-26__23-20-58_960c57011a13e2ef:mfmd7ik8"
    # "2026-06-26__23-22-08_ee0c07168e784e6e:k2f25on1"
    # "2026-06-27__01-40-15_7e570577e4ef35b3:o1drrhn4"
    # "2026-06-27__04-58-25_5c91aa9ddf02a337:nryl3795"

    # "2026-06-18__22-56-02_d23bbd820da6a6e7:i792pfe9"

    # "2026-06-07__23-14-24_cb5ae3cb305e9d1b:zn5t361b"
    # "2026-06-07__23-14-24_fd871e959ed5e880:0a0nwd5d"
    # "2026-06-08__04-04-39_112092bb0530c268:xan93gz4"
    # "2026-06-08__04-40-27_bb7c32616e41c5fe:ij1iz5kw"
    # "2026-06-08__04-40-27_0bdba59eac28274b:ycxhdq74"
    # "2026-06-08__05-03-58_0e7b86eed50fb5d1:m4gvjtrf"
    # "2026-06-08__05-17-14_86f18b17d147f258:81fksom7"
    # "2026-06-08__06-26-58_9de2d5ab542fcf3a:ms708ftr"
    # "2026-06-08__07-20-32_5d6a19bf4302f2e3:amv95t1w"
    # "2026-06-11__06-54-22_fabb7fa6999bd725:lrip78jv"
    # "2026-06-11__06-56-58_5d965d1f03df0149:qkfl783i"
    # "2026-06-11__07-02-44_c88309d08d9c46ba:1tl9ugvx"
    # "2026-06-11__16-59-14_a49f47d00e906e49:nvzuyydz"
    # "2026-06-11__17-01-21_be777ccf4b62d389:ruoadr6b"
    # "2026-06-11__17-01-21_34d602763d07f35d:jmg3omw5"
    # "2026-06-11__17-05-31_3336bc29b6a86451:qja3uj1k"


    # # "2026-06-01__10-35-39_2cbbd4736ede2a37:8x4w5rkx"
    # # "2026-06-01__10-35-39_d396de8867efad7b:l6bthsuz"
    # # "2026-06-01__10-35-39_d324cd4c29ffc73c:9xgx110c"
    # # "2026-06-01__10-35-39_5ae3f51bbd950f70:kif5b8yi"
    # # "2026-06-01__10-36-09_382702e94560bb41:esmgcz37"
    # # "2026-06-01__10-45-07_d85441c844f8f306:telxenb6"
    # # "2026-05-27__21-40-44_27f328e9b97eefd4:r8u3kvgz"
    # "2026-05-27__21-41-35_edc0621911083e45:3t3h5r7e"
    # # "2026-05-27__21-44-00_3587083dea21f19c:nunzbesq"
    # # "2026-05-27__21-44-50_46e7575553cb67c7:lkyun2cp"
    # # "2026-05-27__21-46-43_78cfe97add77c897:yz495ruv"
    # # "2026-05-27__21-50-43_41f7e54638f5f002:dv8f63tp"
    # "2026-05-28__01-27-04_7dac93dbde1d0c9e:e3g7yfid"
    # # "2026-05-28__01-31-53_923deca8746ca801:paxbsr6k"
    # # "2026-05-28__01-40-32_c8962504c12ea51e:uph8mabu"
    # # "2026-05-28__01-45-57_a4c6aa858d4f0cde:fg9wkx7t"
    # # "2026-05-28__01-48-52_a04797059e817388:v7plfcht"
    # # "2026-05-28__02-10-13_49f03cc790708006:7wz0pr0p"
    # # "2026-05-28__05-25-14_2a58e07694fc97a8:nxvmo7ju"
    # # "2026-05-28__05-33-15_fae75086ad59ec14:st9vlvf6"
    # # "2026-05-28__05-38-40_2d5a0496afcf700f:iwh1tm5a"
    # # "2026-05-28__05-44-26_fd934848e5e7a503:8xr6oui5"
    # # "2026-05-30__01-08-28_7b237eb4fb7f21ea:sg2rk19z"
    # # "2026-05-30__01-14-47_f0e124cd553968ff:gmutsikp"
    # # "2026-05-30__01-40-25_c57c9f7b4252055e:xk1rjw12"
    # # "2026-05-30__04-51-46_f3716c7ae0f44dcc:vd6x55yj"
    # # "2026-05-30__04-53-54_0567b8d3bac19f35:af5zsy9o"
    # # "2026-05-30__04-54-15_18887c47e36c1467:6webxrji"
    # # "2026-05-30__04-57-22_4f40856a8c29686f:90f47pz0"
    # # "2026-05-30__05-05-42_c902792cd99e16da:y51l2qtu"
    # # "2026-05-30__09-35-22_174a50fe5e6ac593:3aso8ghu"
    # # "2026-05-30__09-35-59_5dd90a77fab32a74:4jpngc2o"
    # # "2026-05-30__09-37-54_ec341d571e9f2573:sp1nxfpz"
    # # "2026-05-30__12-09-28_d324cd4c29ffc73c:qtvazqdu"
    # # "2026-05-30__12-15-57_129317f30a91da23:0tk75cfh"
    # # "2026-05-30__12-36-47_d396de8867efad7b:iu12jni7"
    # # "2026-05-30__13-36-00_10dc631133f2a445:a3l9azn2"
    # # "2026-05-30__14-28-25_f2782a9801ba5ca2:2fzbpo0d"
    # # "2026-05-30__16-03-33_0bd5a608f1e2f8d2:yyq8dqf2"
    # # "2026-05-30__16-05-33_eab70ba85008f4aa:qzof4p4a"

    # "2026-05-26__16-42-50_606d54402e632e0c:ad6birqi" # L=3 hidden 0.1
    # "2026-05-26__16-42-50_2463703bd78bc8c9:xjf1islo" # L=7 hidden 0.1
    # "2026-05-26__16-42-50_a26ac26da4e9a18f:qrcfe5c5" # L=5 hidden 0.1


    # "2026-05-21__03-19-00_a49f47d00e906e49:5v63sy94"
    # "2026-05-21__03-19-00_fd871e959ed5e880:i67pg12p"
    # "2026-05-21__03-19-00_112092bb0530c268:a3jj3350"
    # "2026-05-21__13-56-48_9de2d5ab542fcf3a:g5w0qq7j"
    # "/leonardo_work/AIFAC_S07_154/bshomali/HF_cache/hub/models--armenjeddi--LoopFormer-3block-8iterations/snapshots/2b4fbaaf4e2510353ef7cfe07a07c671b5226739:loopformer_3b_8it"
    # "/leonardo_work/AIFAC_S07_154/bshomali/HF_cache/hub/models--armenjeddi--Base-Loop-3block-8iterations/snapshots/04e086e466330e8aaf7bc4bc6e016000ed3dc8b8:loopbase_3b_8it"


    # "2026-05-07__07-37-14_abb524b3fc3370e2:3ia81wok" #L=3 main
    # "2026-05-17__00-57-54_5e9dbc75f3518e2e:c3wuzzby" #L=9 main
    # "2026-05-18__19-30-56_169892cda08b4809:fv279t18" #L=7 main
    # "2026-05-18__19-30-55_fabb7fa6999bd725:7jaqderl" #L=3 Uniform 
    # "2026-05-17__01-39-59_5d6a19bf4302f2e3:v21gxrtx" #L=9 uniform
    # "2026-05-17__01-00-17_cb5ae3cb305e9d1b:bi4iz5uf" #L=3 Last only
    # "2026-05-17__05-18-23_5d965d1f03df0149:aii2845g" #L=5 Last only learned
    # "2026-05-17__06-18-27_bb7c32616e41c5fe:jwoispjb" #L=7 Last only learned
    # "2026-05-17__06-49-10_86f18b17d147f258:ggfiajab" #L=9 Last only learned
    # "2026-05-14__12-55-34_3336bc29b6a86451:3k5tgsg0" #L=11 Last only learned
    # "2026-05-08__03-02-32_83106d6e042d53d7:nryl7th7" #L=9 wo/ MTP
    # "2026-05-08__03-00-42_dcf4c23ecb57c709:x0dqjrj2" #L=7 wo/ MTP
    # "2026-05-08__02-55-20_7b57d910d04cc5a8:g3klydul" #L=5 wo/ MTP
    # "2026-05-08__02-12-28_0babab66b6a84cbe:rfskunl5" #L=3 wo/ MTP

    # "2026-05-08__07-24-48_04fffd25d37adc24:jtwzdxdc"
    # "2026-05-08__03-02-32_83106d6e042d53d7:nryl7th7"
    # "2026-05-08__03-00-42_dcf4c23ecb57c709:x0dqjrj2"
    # "2026-05-08__02-55-20_7b57d910d04cc5a8:g3klydul"
    # "2026-05-08__02-12-28_139abaca038317c5:hml41qlo"
    # "2026-05-08__02-12-28_0babab66b6a84cbe:rfskunl5"
    # "2026-05-07__06-43-11_6f7a052fb1eeee22:fl21zp8j"
    # "2026-05-07__06-42-14_d4ba40ed1c82d28a:jfpqn2fi"
    # "2026-05-07__06-15-58_454672f3a7527563:1jbcdqfk"
    # "2026-05-06__04-40-02_20970c09112aa1bf:vtu0aefr"
    


    # "2026-05-14__10-47-31_447b566404f553d3:zk6fao8a"
    # "2026-05-14__01-28-53_e6d4201a4047c909:g1pdip1u"
    # "2026-05-14__01-24-12_5a826f404c054571:npdljzbj"
    # "2026-05-14__01-21-38_0e7b86eed50fb5d1:bvfzrg11"
    # "2026-05-14__01-21-38_34d602763d07f35d:2xldvlwj"
    # "2026-05-14__01-21-38_0bdba59eac28274b:58txt0ph"
    # "2026-05-14__01-21-37_be777ccf4b62d389:ptdwdit1"
    # "2026-05-14__01-18-48_c88309d08d9c46ba:y0vzmw4a"
    # "2026-05-13__10-10-24_7fafc4be5bb3f649:8syrnqb3"
    # "2026-05-13__10-08-08_a485b3a9373bda28:nktfeqyc"
    # "2026-05-13__10-08-08_62014ea17a7bc98a:equo9x1b"
    # "2026-05-13__10-07-45_df239682ed1249b2:zcp9w5e4"
    # "2026-05-13__10-07-45_21c02d14da94bdd9:tunaukal"
    # "2026-05-08__02-07-35_661065fc2f4f796f:nol0xl4s"
    # "2026-05-08__03-02-32_9cb9c1fcbce0f3b4:zmkcvqvy"
    # "2026-05-08__07-26-00_139abaca038317c5:45qb50c1"
    # "2026-05-07__07-37-14_c2f3a32d5e38fbb9:e9d71ri8"
    # "2026-05-07__07-06-09_366503442d1b9e9d:ug26qksw"
    # "2026-05-07__06-25-32_729e95b5e38aeb12:c69lz8a0"
    # "2026-05-06__04-40-02_9faf696bbf3e9b58:hagge48m"
    # "2026-05-06__04-34-31_53b69b5d36cdfd94:hqutbiab"
    # "2026-05-06__02-38-18_4bc18b10ce774602:009eczfl"
    # "2026-05-06__02-32-43_d7e0557d0359234b:868bxva9"
)

# A single mapping can be injected at submit time with
#   sbatch --array=0-0 --export=ALL,MAPPING_OVERRIDE="folder:run_id" ...
# which bypasses FOLDER_MAPPING_ARRAY entirely. Unset, behaviour is unchanged.
MAPPING="${MAPPING_OVERRIDE:-${FOLDER_MAPPING_ARRAY[$SLURM_ARRAY_TASK_ID]}}"
echo "Array task ${SLURM_ARRAY_TASK_ID}: processing mapping '${MAPPING}'"

CUDA_VISIBLE_DEVICES=0,1 python /leonardo_work/AIFAC_S07_154/bshomali/modalities/src/modalities/evaluation/eval_latest_full_math_offline.py  \
    --mapping "${MAPPING}"
EVAL_EXIT=$?
    # --hf-model ${MAPPING}

echo "END TIME: $(date)"
echo "=== FINISHED ==="
end_time=$(date +%s)

elapsed_seconds=$((end_time - begin_time))
elapsed_hours=$(awk "BEGIN {printf \"%.2f\", $elapsed_seconds/3600}")

echo "Elapsed time: $elapsed_hours hours"

# Propagate the evaluator's exit code. Without this the trailing echoes above are the
# last command, so the job always exits 0 and SLURM records COMPLETED even when every
# single evaluation failed -- which is exactly what happened on 2026-09-13.
exit $EVAL_EXIT
 