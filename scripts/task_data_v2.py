import json
from pathlib import Path
from t03_io import ROOT, sha


def read_ids(name):
    return {s.strip() for s in (ROOT/"data/splits"/name).read_text().splitlines() if s.strip() and not s.startswith("#")}


def load_file(path, population):
    from tau2.data_model.tasks import Task
    obj=json.loads(Path(path).read_bytes())
    if obj["population"]!=population:
        raise ValueError(f"expected {population} task definitions")
    parsed=[Task.model_validate(t) for t in obj["tasks"]]
    ids=[t.id for t in parsed]
    if len(set(ids))!=len(ids):
        raise ValueError("duplicate synthetic task IDs")
    return {t.id:t for t in parsed}


def schedule(path):
    s=json.loads(Path(path).read_bytes())
    if not isinstance(s,list) or len(s)!=20 or any(not isinstance(g,list) or len(g)!=4 for g in s):
        raise ValueError("schedule must be 20 x 4")
    ids=[t for g in s for t in g]
    if any(not isinstance(t,str) for t in ids) or len(set(ids))!=80:
        raise ValueError("schedule requires 80 unique task IDs")
    return s


def training_tasks(groups, custom=None):
    import tau2_bridge
    ids={tid for g in groups for tid in g}
    canonical=read_ids("train_pool.txt")
    deny=set.union(*(read_ids(x) for x in ("holdout.txt","test.txt","quarantine.txt")))
    synthetic=load_file(custom,"train") if custom else {}
    if set(synthetic)&(canonical|deny) or ids&deny or ids-(canonical|synthetic.keys()):
        raise ValueError("training task outside its permitted split")
    if custom:
        from split_fingerprints import check_registration
        from tau2.multilingual.runtime import pin_language_artifacts,resolve_task,task_digest
        registry=ROOT/"data/protected_fingerprints.json"
        if registry.is_file():
            check_registration(synthetic.values(),json.loads(registry.read_bytes()))
        elif sha(custom)!=json.loads((ROOT/"data/asset_freeze.json").read_bytes())["t03_data_synthetic_tasks.json"]:
            raise ValueError("missing protected split fingerprints for external task registration")
        if set(synthetic)-ids:
            raise ValueError("unreferenced synthetic task")
        binding=pin_language_artifacts(tau2_bridge.run_config())
        for t in synthetic.values():
            if resolve_task(binding,t,42).task_sha256!=task_digest(t):
                raise ValueError("tau2 registry resolved a different task payload")
    original=ids-set(synthetic)
    return (tau2_bridge.load_tasks(sorted(original)) if original else {}) | synthetic

