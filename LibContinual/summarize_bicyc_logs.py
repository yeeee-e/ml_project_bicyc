import argparse
import csv
import os
import re


PATTERNS = {
    "batch_last": re.compile(r"\* \[Batch\] Last Average Acc: ([0-9.]+)"),
    "task_last": re.compile(r"\* \[Task\] Last Average Acc: ([0-9.]+)"),
    "batch_inc": re.compile(r"\* \[Batch\] Overall Avg Acc : ([0-9.]+)"),
    "task_inc": re.compile(r"\* \[Task\] Overall Avg Acc : ([0-9.]+)"),
    "overall_frgt": re.compile(r"\* Overall Frgt : ([0-9.+\-inf]+)"),
    "overall_bwt": re.compile(r"\* Overall BwT : ([0-9.+\-inf]+)"),
}
SEED_PATTERN = re.compile(r"--s(\d+)__")


def parse_log(path):
    metrics = {}
    complete = False
    with open(path, "r", encoding="utf-8", errors="ignore") as fin:
        for line in fin:
            if "Overall Result of" in line:
                complete = True
            for key, pattern in PATTERNS.items():
                match = pattern.search(line)
                if match:
                    metrics[key] = match.group(1)
    if not complete:
        return None
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="../results_libcontinual_bicyc")
    parser.add_argument("--out", default="../results_libcontinual_bicyc/summary.csv")
    parser.add_argument("--include-root-log", action="store_true", help="Also include old logs written directly under root/log.")
    args = parser.parse_args()

    rows = []
    for dirpath, _, filenames in os.walk(args.root):
        for filename in filenames:
            if not filename.endswith(".log"):
                continue
            path = os.path.join(dirpath, filename)
            metrics = parse_log(path)
            if not metrics:
                continue
            rel = os.path.relpath(path, args.root)
            parts = rel.split(os.sep)
            if parts and parts[0] == "log" and not args.include_root_log:
                continue
            if parts and parts[0].startswith("_"):
                continue
            variant = parts[0] if len(parts) > 2 else "default"
            seed_match = SEED_PATTERN.search(filename)
            rows.append({
                "variant": variant,
                "seed": seed_match.group(1) if seed_match else "",
                "log": rel,
                **metrics,
            })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fieldnames = ["variant", "seed", "log", "batch_last", "task_last", "batch_inc", "task_inc", "overall_frgt", "overall_bwt"]
    with open(args.out, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
