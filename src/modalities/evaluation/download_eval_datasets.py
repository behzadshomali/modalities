# import os
# os.environ["HF_HOME"] = "/leonardo_work/EUHPC_D21_101/bshomali/.cache/huggingface"
# os.environ["HF_DATASETS_CACHE"] = os.environ["HF_HOME"] + "/datasets"

# import copy
# import datasets as hf_datasets
# from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
# from oe_eval.configs.tasks import TASK_CONFIGS
# from oe_eval.tasks.oe_eval_tasks import TASK_REGISTRY

# TASKS_TO_RUN = [
#     "modalities::math_ac",
#     "modalities:base_easy:qa_rc",
#     "modalities:base_easy:math_bpb",
#     "modalities:base_easy:code_bpb",
#     "modalities:base_easy:qa_bpb",
# ]


# def expand(name):
#     """Recursively expand task suite names into individual task names."""
#     if name in TASK_SUITE_CONFIGS:
#         return [t for suite_task in TASK_SUITE_CONFIGS[name]["tasks"]
#                 for t in expand(suite_task)]
#     return [name]


# # Deduplicate while preserving order
# seen = set()
# individual = []
# for suite in TASKS_TO_RUN:
#     for t in expand(suite):
#         if t not in seen:
#             seen.add(t)
#             individual.append(t)

# print("Downloading:", individual)

# for task_name in individual:
#     if task_name not in TASK_CONFIGS:
#         print(f"  Skipping (no TASK_CONFIGS entry): {task_name}")
#         continue

#     flat_cfg = TASK_CONFIGS[task_name]
#     registry_key = flat_cfg.get("task_name", task_name)

#     # dataset_path / dataset_name live in the task class's TASK_CONFIG_DEFAULTS,
#     # not in the flat TASK_CONFIGS entry.
#     task_cls = TASK_REGISTRY.get(registry_key)
#     if task_cls is None:
#         print(f"  Skipping (no TASK_REGISTRY entry for '{registry_key}'): {task_name}")
#         continue

#     defaults = getattr(task_cls, "TASK_CONFIG_DEFAULTS", {})
#     path = flat_cfg.get("dataset_path") or defaults.get("dataset_path")
#     name = flat_cfg.get("dataset_name") or defaults.get("dataset_name")

#     if path is None:
#         print(f"  Skipping (no dataset_path found): {task_name}")
#         continue

#     print(f"  {task_name}: {path!r} / {name!r}")
#     try:
#         hf_datasets.load_dataset(path, name, trust_remote_code=True)
#         print(f"    OK")
#     except Exception as e:
#         print(f"    ERROR: {e}")

# print("Done.")

import os, copy
from oe_eval.configs.tasks import TASK_CONFIGS
from oe_eval.launch import resolve_task_suite
from oe_eval.run_eval import load_task

tasks_input = os.environ['OLMES_TASKS'].split()
all_tasks = []
for t in tasks_input:
    try:
        all_tasks += resolve_task_suite(t, {})
    except Exception as e:
        print(f'!! could not resolve {t}: {e}')

print(f'Will download {len(all_tasks)} tasks')
for task_name in all_tasks:
    if task_name not in TASK_CONFIGS:
        print(f'?? not in TASK_CONFIGS: {task_name}')
        continue
    try:
        cfg = copy.deepcopy(TASK_CONFIGS[task_name])
        task = load_task(cfg, '.')
        print(f'-> downloading {task_name}')
        task.download()
        print(f'   done')
    except Exception as e:
        print(f'!! failed {task_name}: {e}')