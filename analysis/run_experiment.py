"""Reproduce Reed Hundertmark's C-MAPSS FD001 binary warning experiment.

Run `python run_experiment.py select`, then `python run_experiment.py test`.
The select command opens only the training file. The test command consumes its lock.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
import threadpoolctl
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
SEED = 6630
WINDOW = 10
WARNING_RUL = 30
CUTOFF = 0.5
MODELS = ["logistic_current", "logistic_history", "forest_current", "forest_history"]
GRIDS = {"logistic": [0.1, 1.0, 10.0], "forest": [2, 5, 10]}
HASHES = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
METRICS = ["precision", "recall", "f1", "false_positive_rate", "balanced_accuracy", "accuracy"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_verified(data_dir, name):
    path = data_dir / name
    if sha(path) != HASHES[name]:
        raise ValueError(f"Unexpected bytes for {path}; check original NASA files.")
    a = np.loadtxt(path, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"Missing or nonfinite data in {name}")
    return a


def features(raw):
    """Only 21 sensor columns. Work within one engine, in consecutive cycle order.

    Center each sensor's window on its first value before aggregation to enforce
    exact zero slopes on constant inputs and avoid roundoff from large levels.
    np.sliding_window_view(..., axis=0) has shape [n_windows, n_sensors, 10].
    """
    assert raw.ndim == 2 and raw.shape[1] == 26
    ids = np.unique(raw[:, 0]).astype(int)
    assert np.array_equal(ids, np.arange(1, 101))
    group, cycle, chunks = [], [], []
    x = np.arange(WINDOW, dtype=float) - (WINDOW - 1) / 2
    for engine in ids:
        a = raw[raw[:, 0] == engine]
        assert len(a) >= WINDOW and np.array_equal(a[:, 1], np.arange(1, len(a) + 1))
        # Columns: id, cycle, setting 1-3, sensor 1-21.
        w = np.lib.stride_tricks.sliding_window_view(a[:, 5:], WINDOW, axis=0)
        delta = w - w[:, :, :1]
        mean = w[:, :, 0] + delta.mean(axis=2)
        slope = np.einsum('nst,t->ns', delta, x) / np.dot(x, x)
        current = a[WINDOW-1:, 5:]
        assert np.array_equal(current, w[:, :, -1])
        if engine == 1:
            # Independent checks of first and final eligible windows on sensor 2.
            for row in [0, len(w)-1]:
                values = a[row:row + WINDOW, 6]
                assert np.isclose(mean[row, 1], sum(values)/WINDOW, rtol=0, atol=1e-9)
                assert np.isclose(slope[row, 1], np.polyfit(np.arange(WINDOW), values, 1)[0], rtol=0, atol=1e-9)
        chunks.append(np.concatenate([current, mean, slope], axis=1))
        group.extend([engine] * len(current)); cycle.extend(a[WINDOW-1:, 1].astype(int))
    hist = np.vstack(chunks)
    return np.array(group), np.array(cycle), {"current": hist[:, :21], "history": hist}


def train_data(data):
    raw = load_verified(data, "train_FD001.txt")
    groups, cycles, matrices = features(raw)
    ends = {int(g): int(raw[raw[:, 0] == g, 1].max()) for g in np.unique(groups)}
    rul = np.array([ends[int(g)] for g in groups]) - cycles
    y = (rul <= WARNING_RUL).astype(int)
    assert raw.shape == (20631, 26) and len(y) == 19731 and int(y.sum()) == 3100 and rul.min() == 0
    return groups, cycles, matrices, rul, y


def pipeline(model, param, jobs):
    if model == "logistic":
        return Pipeline([("nonconstant", VarianceThreshold(0.0)), ("standardize", StandardScaler()),
                         ("classifier", LogisticRegression(C=float(param), solver="lbfgs", penalty="l2", tol=1e-7, max_iter=3000, random_state=SEED))])
    return Pipeline([("nonconstant", VarianceThreshold(0.0)),
                     ("classifier", RandomForestClassifier(n_estimators=160, min_samples_leaf=int(param),
                        max_depth=None, max_features="sqrt", bootstrap=True, n_jobs=jobs, random_state=SEED))])


def score(y, p):
    found = p >= CUTOFF
    tn, fp, fn, tp = [int(np.sum(pair)) for pair in [((y == 0) & ~found), ((y == 0) & found), ((y == 1) & ~found), ((y == 1) & found)]]
    def div(a, b): return a/b if b else 0.0
    return {"n": len(y), "tn": tn, "fp": fp, "fn": fn, "tp": tp, "precision": div(tp, tp+fp),
            "recall": div(tp, tp+fn), "f1": div(2*tp, 2*tp+fp+fn), "false_positive_rate": div(fp, fp+tn),
            "balanced_accuracy": 0.5*(div(tp,tp+fn) + div(tn,tn+fp)), "accuracy": div(tp+tn,len(y))}


def sensor_names(featureset):
    suffixes = ["current"] if featureset == "current" else ["current", "mean10", "slope10"]
    return np.array([f"s{i:02d}_{s}" for s in suffixes for i in range(1, 22)])


def select(data, out, jobs):
    groups, cycles, mx, rul, y = train_data(data)
    folds = list(GroupKFold(n_splits=5).split(mx["current"], y, groups))
    split_log = []
    for number, (tr, va) in enumerate(folds, 1):
        trids = np.unique(groups[tr]); vids = np.unique(groups[va]); assert set(trids).isdisjoint(vids)
        split_log.append({"fold":number,"train_engines":trids.tolist(),"validation_engines":vids.tolist(),
                          "train_n":len(tr),"validation_n":len(va),"validation_pos":int(y[va].sum())})
    assert sorted(g for f in split_log for g in f['validation_engines']) == list(range(1,101))
    dump(out / "engine_folds.json", split_log)
    agg, detail, locked, oof = [], [], {}, {}
    for approach in MODELS:
        model, fs = approach.split("_"); best = -1
        for i, value in enumerate(GRIDS[model]):
            prob = np.full(len(y), np.nan); one = []
            for fold, (tr, va) in enumerate(folds, 1):
                pipe = pipeline(model, value, jobs)
                pipe.fit(mx[fs][tr], y[tr]); prob[va] = pipe.predict_proba(mx[fs][va])[:,1]
                item = score(y[va], prob[va]); one.append(item)
                detail.append({"approach":approach,"parameter":("C" if model=="logistic" else "min_samples_leaf"),"value":value,
                               "fold":fold,"n_fit":len(tr),"n_features_after_filter":int(pipe[0].get_support().sum()),**item})
            assert np.isfinite(prob).all()
            means = {f"mean_{k}":float(np.mean([a[k] for a in one])) for k in METRICS}
            sd = float(np.std([a['f1'] for a in one], ddof=1))
            agg.append({"approach":approach,"parameter":detail[-1]['parameter'],"value":value,**means,"fold_f1_sample_sd":sd,"pooled_oof_f1":score(y,prob)['f1']})
            print(f"CV {approach:17s} {value:>4}: mean fold F1 {means['mean_f1']:.6f}", flush=True)
            if means['mean_f1'] > best:
                best = means['mean_f1']; locked[approach] = dict(agg[-1]); oof[approach] = prob.copy()
    table(out/"cv_candidates.csv", agg); table(out/"cv_folds.csv", detail)
    pref = max(MODELS, key=lambda a: locked[a]['mean_f1'])
    dump(out/"selection_lock.json", {"selected_by":"Highest arithmetic mean of 5 per-fold F1 scores, fixed probability cutoff >= 0.5. Ties keep first candidate/approach in script order.",
        "preferred_approach":pref,"window":WINDOW,"positive_if_rul_le":WARNING_RUL,"threshold":CUTOFF,"seed":SEED,
        "train_sha256":HASHES['train_FD001.txt'],"train_rows":20631,"eligible_train_rows":len(y),"train_positives":int(y.sum()),
        "selected":locked,"candidate_grid":GRIDS,"source_script_sha256":sha(Path(__file__)),
        "versions":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"scikit-learn":sklearn.__version__,"joblib":joblib.__version__,"threadpoolctl":threadpoolctl.__version__}})
    with (out/"validation_oof.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(["engine_id","cycle","rul","truth","validation_fold",*[a+'_p' for a in MODELS]])
        fold_id=np.zeros(len(y),int)
        for fold,(_,va) in enumerate(folds,1): fold_id[va]=fold
        for j in range(len(y)): writer.writerow([groups[j],cycles[j],rul[j],y[j],fold_id[j],*[repr(float(oof[a][j])) for a in MODELS]])
    print('Validation-only preferred approach:',pref,flush=True)


def evaluate(data, out, jobs):
    lockfile = out/"selection_lock.json"; lock = json.loads(lockfile.read_text(encoding="utf-8"))
    assert lock['source_script_sha256'] == sha(Path(__file__)), "Run select again: analysis code differs from the training-only selection lock."
    g, cy, trainx, train_rul, train_y = train_data(data)
    raw = load_verified(data, "test_FD001.txt")
    tg, tc, testx = features(raw)
    ids, endpoint_idx = np.unique(tg[::-1], return_index=True); endpoint_idx = len(tg)-1-endpoint_idx
    endpoints = tc[endpoint_idx]; assert np.array_equal(tg[endpoint_idx],np.arange(1,101))
    r = load_verified(data, "RUL_FD001.txt"); assert r.shape == (100,) and np.array_equal(r, r.astype(int)) and np.all(r >= 0)
    r=r.astype(int); y=(r <= WARNING_RUL).astype(int)
    metrics, result, mask_meta = [], {}, {}
    for a in MODELS:
        model, fs = a.split('_'); pipe = pipeline(model, lock['selected'][a]['value'], jobs)
        pipe.fit(trainx[fs],train_y); prob = pipe.predict_proba(testx[fs][endpoint_idx])[:,1]
        result[a] = prob; mask_meta[a] = sensor_names(fs)[pipe[0].get_support()].tolist()
        metrics.append({"approach":a,"parameter":lock['selected'][a]['parameter'],"value":lock['selected'][a]['value'],**score(y,prob)})
    table(out/"test_metrics.csv", metrics); rows=[]; errors=[]
    for j,engine in enumerate(ids):
        row={"engine_id":int(engine),"last_cycle":int(endpoints[j]),"rul":int(r[j]),"actual_warning":int(y[j])}
        for a in MODELS:
            p=float(result[a][j]); pred=int(p>=CUTOFF); row[a+'_p']=p; row[a+'_warning']=pred
            if pred!=int(y[j]): errors.append({"approach":a,"engine_id":int(engine),"last_cycle":int(endpoints[j]),"rul":int(r[j]),"actual_warning":int(y[j]),"prediction":pred,"warning_probability":p,"error":"FP" if pred else "FN"})
        rows.append(row)
    table(out/"test_predictions.csv",rows); table(out/"test_errors.csv",errors)
    # Paired bootstrap by independent test engine; settings and fits remain fixed.
    rng=np.random.default_rng(SEED); boot=rng.integers(0,len(y),size=(10000,len(y))); diffs=[]
    def bootf1(probs):
        pred=(probs>=CUTOFF)[boot]; gt=y[boot].astype(bool); tp=(pred & gt).sum(axis=1)
        denominator=pred.sum(axis=1)+gt.sum(axis=1)
        return np.divide(2*tp,denominator,out=np.zeros(len(tp),float),where=denominator>0)
    for fam in ['logistic','forest']:
        curr=result[fam+'_current']; hist=result[fam+'_history']; d=bootf1(hist)-bootf1(curr)
        ca=(curr>=CUTOFF)==y; ha=(hist>=CUTOFF)==y
        diffs.append({"model":fam,"delta_f1_history_minus_current":score(y,hist)['f1']-score(y,curr)['f1'],
            "n_engines_history_only_correct":int(np.sum(ha & ~ca)),"n_engines_current_only_correct":int(np.sum(ca & ~ha)),
            "paired_engine_bootstrap_f1_delta_95pct_low":float(np.quantile(d,.025)),"paired_engine_bootstrap_f1_delta_95pct_high":float(np.quantile(d,.975))})
    table(out/"history_effects.csv",diffs)
    dump(out/"results.json",{"training_lock_sha256":sha(lockfile),"preferred_from_training_cv":lock['preferred_approach'],"selected_cv":lock['selected'],
        "test_raw_rows":int(len(raw)),"test_engines":len(y),"test_positives":int(y.sum()),"test_negatives":int(len(y)-y.sum()),
        "test_history_cycles_min":int(endpoints.min()),"test_history_cycles_max":int(endpoints.max()),"metrics":metrics,
        "features_kept_final_fit":mask_meta,"history_effects":diffs,"paired_bootstrap_replicates":10000,"paired_bootstrap_seed":SEED})
    print(json.dumps(metrics,indent=2), flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('stage',choices=['select','test'])
    ap.add_argument('--data-dir',type=Path,default=HERE.parent/'data'); ap.add_argument('--out-dir',type=Path,default=HERE/'results')
    ap.add_argument('--jobs',type=int,default=4,help='Threads per forest; fold selection stays sequential.')
    args=ap.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    with threadpoolctl.threadpool_limits(limits=1, user_api='blas'):
        (select if args.stage=='select' else evaluate)(args.data_dir,args.out_dir,args.jobs)
