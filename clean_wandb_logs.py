import os
logs_folder = "/leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final/wandb"
# logs_folder = "/leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/wandb"
# logs_folder = "/leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations/wandb"



big_string = """
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260722_105608-4ide5sio
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/4ide5sio ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260722_105608-5bbtrdag
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/5bbtrdag ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260722_105608-lg2reu6r
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/lg2reu6r ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260722_105608-x28e1mek
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/x28e1mek ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260722_110910-8e3j21bj
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/8e3j21bj ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260722_110910-say87p5k
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/say87p5k ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260722_110910-sriidnha
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/sriidnha ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260722_140120-4yu111ik
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/4yu111ik ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260722_180526-c1gxj2j5
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/c1gxj2j5 ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260724_181005-c1zkifp9
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/c1zkifp9 ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260724_181005-vfdumoml
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/vfdumoml ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260724_181023-bf36ogsi
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/bf36ogsi ... done.
Syncing /leonardo_work/EUHPC_D21_101/bshomali/wandb_storage/offline_downstream_evaluations_final//wandb/offline-run-20260724_181023-ek3a0c89
Find logs at: /scratch_local/debug-cli.bshomali.log
Syncing: https://wandb.ai/behzadshomali/loop_MTP_paper_evals/runs/ek3a0c89 ... done.
"""

print("Parsing the logs to find run IDs and their corresponding URLs...")
lines = big_string.splitlines()
runs = {}
for run in lines:
    if run.startswith("Syncing: "):
        url = run[len("Syncing: "):].split(" ... ")[0]
        # if "gating" in url.lower():
        run_id = url.split("/")[-1]
        runs[run_id] = url
    elif "was previously created and deleted" in run:
        run_id = run.split("run ")[1].split(" ")[0]
        runs[run_id] = None

# find the folder of the run: inn the logs folder, there are folders with 
# the following format: offline-run-<yearmonthday>-<hourminutesecond>-<run_id>
for run_id, url in runs.items():
    for folder in os.listdir(logs_folder):
        if folder.endswith(run_id):
            run_folder = os.path.join(logs_folder, folder)
            print(f"Run ID: {run_id}, Folder: {run_folder}")
            ## delete the folder
            if os.path.exists(run_folder):
                os.system(f"rm -rf {run_folder}")

