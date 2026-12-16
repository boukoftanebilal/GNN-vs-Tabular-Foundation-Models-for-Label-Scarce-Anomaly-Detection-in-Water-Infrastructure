"""Matrix of the v0.5 revision jobs (read by .github/workflows/v05.yml).

    python ci/plan.py <tasks> <smoke>      tasks: "all" or a comma-separated list of task kinds
Prints  matrix=<json list of {name, task, dataset, arg, envs}>  for $GITHUB_OUTPUT.
"""
import json
import sys

DS = ["skab", "smartfarm", "wdsevent", "gecco", "hai"]
GROUP_ENVS = {"tfm": "v1", "tabicl": "tabicl", "gnn": "", "light": "", "zero": "chronos"}
BIG = ("hai", "gecco")            # tables too large for one TabICL job within the 6-h job limit


def plan(kinds, smoke):
    jobs = []
    ds_list = ["skab"] if smoke else DS
    if "main" in kinds:
        for ds in ds_list + (["hai"] if smoke else []):
            for g, envs in GROUP_ENVS.items():
                if smoke and ds == "hai" and g != "light":
                    continue
                if g == "tabicl" and ds in BIG and not smoke:
                    continue                    # TabICL on HAI and GECCO 2018: one job per budget (task tabicl_k)
                jobs.append(dict(name=f"main-{g}-{ds}", task=f"main_{g}", dataset=ds, arg="", envs=envs))
    if "tabicl_k" in kinds and not smoke:
        for ds in BIG:
            for k in (1, 2, 4, 7, 14):
                jobs.append(dict(name=f"tabicl-{ds}-k{k}", task="tabicl_k", dataset=ds, arg=str(k), envs="tabicl"))
    if "window" in kinds:
        for ds in ds_list:
            for w in ([6] if smoke else [6, 24]):
                jobs.append(dict(name=f"window{w}-{ds}", task="window", dataset=ds, arg=str(w), envs="v1"))
    if "fixed" in kinds:
        for ds in ds_list:
            jobs.append(dict(name=f"fixed-{ds}", task="fixed", dataset=ds, arg="", envs="v1"))
    if "extra" in kinds:
        for ds in ds_list:
            jobs.append(dict(name=f"extra-{ds}", task="extra", dataset=ds, arg="", envs="v1"))
    if "graphtype" in kinds and not smoke:
        jobs.append(dict(name="graphtype-hai", task="graphtype", dataset="hai", arg="", envs=""))
    if "tabpfn2" in kinds:
        for ds in ds_list:
            for k in ([1] if smoke else ([1, 4] if ds == "wdsevent" else [1, 4, 14])):
                jobs.append(dict(name=f"tabpfn2-{ds}-k{k}", task="tabpfn2", dataset=ds, arg=str(k), envs="cur"))
    if "timing" in kinds:
        for ds in ds_list:
            jobs.append(dict(name=f"timing-{ds}", task="timing", dataset=ds, arg="", envs="v1,cur,tabicl,chronos"))
    return jobs


if __name__ == "__main__":
    tasks = sys.argv[1] if len(sys.argv) > 1 else "all"
    smoke = len(sys.argv) > 2 and sys.argv[2].lower() == "true"
    ALL = {"main", "tabicl_k", "window", "fixed", "extra", "graphtype", "tabpfn2", "timing"}
    names = [t.strip() for t in tasks.split(",") if t.strip()]
    if tasks == "all":
        jobs = plan(ALL, smoke)
    elif all(n in ALL for n in names):
        jobs = plan(set(names), smoke)
    else:                                   # a list of job names, e.g. main-zero-hai,timing-gecco (reruns)
        jobs = [j for j in plan(ALL, smoke) if j["name"] in names]
    print("matrix=" + json.dumps(jobs))
