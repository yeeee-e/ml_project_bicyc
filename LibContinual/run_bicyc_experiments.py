import argparse
import copy
import glob
import os
import subprocess
import sys
import warnings

import yaml

os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(os.path.join("..", "tmp", "mpl")))
warnings.filterwarnings("ignore", category=FutureWarning)

from core.config import Config


BASE_CONFIGS = {
    "cifar100_t10": "bicyc-resnet18-cifar100-b10-10-10.yaml",
    "cifar100_t20": "bicyc-resnet18-cifar100-b5-5-20.yaml",
    "tiny_t10": "bicyc-resnet18-tiny-b20-20-10.yaml",
    "tiny_t20": "bicyc-resnet18-tiny-b10-10-20.yaml",
}


def deep_update(dst, src):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            deep_update(dst[key], value)
        else:
            dst[key] = value
    return dst


def safe_name(name):
    return name.replace("/", "_").replace("\\", "_").replace(" ", "_").replace(".", "p")


def make_jobs(suite):
    jobs = []

    if suite in ("smoke", "all"):
        jobs.append(("smoke", "bicyc-smoke-cifar100-b2-2-2.yaml", {}))

    if suite in ("main", "all"):
        for name, cfg in BASE_CONFIGS.items():
            jobs.append((f"main_{name}", cfg, {}))

    if suite in ("table4", "all"):
        variants = {
            "no_bi_no_cyc": {
                "classifier": {
                    "kwargs": {
                        "lamb": 10.0,
                        "lambda_bi": 0.0,
                        "lambda_new_old": 10.0,
                        "lambda_old_new": 0.0,
                        "lambda_cycle": 0.0,
                        "pair_preserve": False,
                        "adaptation_strategy": "full",
                    }
                }
            },
            "bi_only": {
                "classifier": {
                    "kwargs": {
                        "lambda_bi": 5.0,
                        "lambda_cycle": 0.0,
                        "pair_preserve": False,
                        "adapter_finetune_epochs": 0,
                    }
                }
            },
            "cyc_only": {
                "classifier": {
                    "kwargs": {
                        "lamb": 10.0,
                        "lambda_bi": 0.0,
                        "lambda_new_old": 10.0,
                        "lambda_old_new": 0.0,
                        "lambda_cycle": 2.0,
                        "pair_preserve": False,
                        "adaptation_strategy": "full",
                    }
                }
            },
            "full": {"classifier": {"kwargs": {"lambda_bi": 5.0, "lambda_cycle": 2.0}}},
        }
        for split in ("cifar100_t10", "cifar100_t20"):
            for variant, patch in variants.items():
                jobs.append((f"table4_{split}_{variant}", BASE_CONFIGS[split], patch))

    if suite in ("table5a", "all"):
        for split in ("cifar100_t10", "cifar100_t20"):
            jobs.append((f"table5a_{split}_direct", BASE_CONFIGS[split], {
                "classifier": {"kwargs": {"adapter_finetune_epochs": 0}}
            }))
            jobs.append((f"table5a_{split}_finetune", BASE_CONFIGS[split], {}))

    if suite in ("table5b", "all"):
        for split in ("cifar100_t10", "cifar100_t20"):
            for arch in ("mlp", "linear", "xattn", "moe"):
                jobs.append((f"table5b_{split}_{arch}", BASE_CONFIGS[split], {
                    "classifier": {"kwargs": {"adapter_arch": arch}}
                }))

    if suite in ("table6", "all"):
        settings = [
            (5, 1, 1), (0, 1, 1), (5, 0, 1), (0, 0, 1),
            (5, 1, 0), (5, 1, 0.5), (5, 1, 2),
            (0.5, 1, 1), (1, 1, 1), (10, 1, 1),
            (5, 0.5, 1), (5, 2, 1),
        ]
        for split in ("cifar100_t10", "cifar100_t20"):
            for lbi, lcyc, alpha in settings:
                label = f"lbi{lbi}_lcyc{lcyc}_a{alpha}"
                jobs.append((f"table6_{split}_{safe_name(label)}", BASE_CONFIGS[split], {
                    "classifier": {"kwargs": {"lambda_bi": float(lbi), "lambda_cycle": float(lcyc), "alpha": float(alpha)}}
                }))

    if suite in ("table7", "all"):
        for split in ("cifar100_t10", "cifar100_t20"):
            for clf in ("bayes", "linear"):
                jobs.append((f"table7_{split}_{clf}", BASE_CONFIGS[split], {
                    "classifier": {"kwargs": {"classifier": clf}}
                }))

    return jobs


def write_generated_config(label, base_config, patch):
    config = Config(os.path.join("./config", base_config)).get_config_dict()
    config = deep_update(copy.deepcopy(config), patch)
    config["save_path"] = os.path.join("..", "results_libcontinual_bicyc", safe_name(label)).replace("\\", "/")
    config["disable_tqdm"] = True

    path = os.path.join("config", f"bicyc-generated-{safe_name(label)}.yaml")
    with open(path, "w", encoding="utf-8") as fout:
        yaml.safe_dump(config, fout, sort_keys=False)
    return os.path.basename(path)


def completed_log_exists(label, seed, task_num):
    log_dir = os.path.join("..", "results_libcontinual_bicyc", safe_name(label), "log", "BiCYC")
    pattern = os.path.join(log_dir, f"*--s{seed}__*.log")
    marker = f"Overall Result of {task_num} Tasks!"
    for path in glob.glob(pattern):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fin:
                if marker in fin.read():
                    return path
        except OSError:
            continue
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["smoke", "main", "table4", "table5a", "table5b", "table6", "table7", "all"], required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--only", nargs="*", default=None, help="Run only jobs whose label contains one of these substrings.")
    parser.add_argument("--skip-completed", action="store_true", help="Skip a job/seed when a complete log already exists.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = make_jobs(args.suite)
    if args.only:
        jobs = [job for job in jobs if any(token in job[0] for token in args.only)]
    if not jobs:
        raise ValueError(f"No jobs generated for suite={args.suite}")

    for label, base_config, patch in jobs:
        generated = write_generated_config(label, base_config, patch)
        task_num = Config(os.path.join("./config", generated)).get_config_dict()["task_num"]
        for seed in args.seeds:
            if args.skip_completed:
                completed = completed_log_exists(label, seed, task_num)
                if completed:
                    print(f"skip completed {label} seed={seed}: {completed}", flush=True)
                    continue
            cmd = [
                sys.executable,
                "run_trainer.py",
                "--config",
                generated,
                "--seed",
                str(seed),
                "--device",
                str(args.device),
            ]
            print(" ".join(cmd), flush=True)
            if not args.dry_run:
                env = os.environ.copy()
                env.setdefault("MPLCONFIGDIR", os.path.abspath(os.path.join("..", "tmp", "mpl")))
                subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
