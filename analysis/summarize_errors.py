"""Descriptive held-out error inspection, performed after all predictions are fixed.

No fitted models, selected settings, probabilities, or warning cutoffs are changed.
"""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ['logistic_current', 'logistic_history', 'forest_current', 'forest_history']


def summarize(path):
    with (path/'test_predictions.csv').open(encoding='utf-8', newline='') as f:
        obs=list(csv.DictReader(f))
    lock=json.loads((path/'selection_lock.json').read_text(encoding='utf-8'))
    preferred=lock['preferred_approach']
    bands=[('0-20',0,20),('21-30',21,30),('31-40',31,40),('41+',41,float('inf'))]
    rows=[]; near=0; total_err=0; examples=[]
    for a in NAMES:
        for b,low,high in bands:
            cases=[row for row in obs if low <= int(row['rul']) <= high]
            fp=[int(row['engine_id']) for row in cases if int(row[a+'_warning']) > int(row['actual_warning'])]
            fn=[int(row['engine_id']) for row in cases if int(row[a+'_warning']) < int(row['actual_warning'])]
            rows.append(dict(approach=a,rul_band=b,n_engines=len(cases),n_incorrect=len(fp)+len(fn),n_fp=len(fp),n_fn=len(fn),
                             fp_engine_ids=' '.join(map(str,fp)),fn_engine_ids=' '.join(map(str,fn))))
        if a==preferred:
            for row in obs:
                if int(row[a+'_warning'])!=int(row['actual_warning']):
                    rid=int(row['rul']); total_err+=1; near+=int(abs(rid-30)<=10)
                    examples.append({'engine_id':int(row['engine_id']),'rul':rid,'probability':float(row[a+'_p']),
                                     'prediction':int(row[a+'_warning']),'truth':int(row['actual_warning'])})
    with (path/'test_rul_bands.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)
    base={'validation_selected_approach':preferred,'preferred_errors':examples,'n_preferred_errors':total_err,
          'preferred_errors_at_rul_20_to_40_inclusive':near,
          'test_disagreement_engine_ids':[int(z['engine_id']) for z in obs if len({z[k+'_warning'] for k in NAMES})>1],
          'always_negative_reference':{'n':len(obs),'tn':sum(int(z['actual_warning'])==0 for z in obs),
                                      'fn':sum(int(z['actual_warning'])==1 for z in obs),'tp':0,'fp':0,'recall':0,'f1':0}}
    (path/'error_summary.json').write_text(json.dumps(base,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(base,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out-dir',type=Path,default=HERE/'results'); summarize(p.parse_args().out_dir)
