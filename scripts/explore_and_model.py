#!/usr/bin/env python3
"""Local research workflow. Run only with the original BTS-derived dataset.
Study and review the feature choices and model assumptions before use.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'late_arrival_15plus'
CAT = ['airline', 'origin', 'destination', 'day_of_week', 'scheduled_departure_hour', 'scheduled_arrival_hour', 'month']
NUM = ['scheduled_elapsed_minutes', 'distance_miles']
FEATURES = CAT + NUM

def load_data(root):
    manifest = json.loads((root/'outputs/manifest.json').read_text())
    if manifest['months_processed'] != list(range(1,13)):
        raise ValueError('Full-year processing required. Run prepare_bts.py --months all first.')
    df = pd.read_csv(root/'data/processed/flights_2025_model_ready.csv', parse_dates=['flight_date'])
    quality = pd.read_csv(root/'outputs/monthly_quality_summary.csv')
    if len(df) != quality['model_eligible_flights'].sum() or df[TARGET].sum() != quality['late_arrivals_15plus'].sum():
        raise ValueError('Processed data and quality summary disagree; rerun preprocessing.')
    if sorted(df.flight_date.dt.month.unique()) != list(range(1,13)) or not df.flight_date.dt.year.eq(2025).all():
        raise ValueError('Unexpected date range.')
    if df[FEATURES+[TARGET]].isna().any().any() or not df[TARGET].isin([0,1]).all():
        raise ValueError('Invalid model-ready records.')
    if not (df['arrival_delay_minutes'].ge(15).astype(int) == df[TARGET]).all():
        raise ValueError('Outcome mismatch.')
    return df, manifest

def eda(df, out):
    for field in ['origin', 'airline', 'month', 'day_of_week', 'scheduled_departure_hour']:
        s = df.groupby(field, observed=True)[TARGET].agg(flights='size', late_arrivals='sum').reset_index()
        s['late_rate_pct'] = 100*s.late_arrivals/s.flights
        s.to_csv(out/f'eda_{field}.csv', index=False)
        if field == 'airline':
            # Display carriers with meaningful sample size; retain all in the CSV.
            s = s[s.flights >= 1000].sort_values('late_rate_pct', ascending=False)
        elif field == 'origin':
            s = s.sort_values('late_rate_pct', ascending=False)
        else:
            s = s.sort_values(field)
        if len(s):
            fig, ax = plt.subplots(figsize=(9,4.5))
            ax.bar(s[field].astype(str), s.late_rate_pct)
            ax.set(ylabel='Late arrivals (%)', xlabel=field.replace('_',' ').title(), title=f'2025 late-arrival rate by {field.replace("_"," ")}')
            ax.tick_params(axis='x', labelrotation=45 if field in ['origin','airline'] else 0)
            fig.tight_layout(); fig.savefig(out/f'eda_{field}.png', dpi=150); plt.close(fig)
    return {'eligible_flights':len(df),'late_arrivals':int(df[TARGET].sum()),'late_rate_pct':float(100*df[TARGET].mean())}

def model(df, out, max_train=200000):
    train = df[df.flight_date < pd.Timestamp('2025-10-01')]
    test = df[df.flight_date >= pd.Timestamp('2025-10-01')]
    if train[TARGET].nunique()!=2 or test[TARGET].nunique()!=2:
        raise ValueError('Both classes needed in both partitions.')
    # Same fixed, representative training sample for both models to bound memory on a laptop.
    fit = train.sample(n=min(max_train,len(train)), random_state=42)
    if fit[TARGET].nunique()!=2:
        raise ValueError('Both classes required in training sample.')
    X,y=fit[FEATURES],fit[TARGET]
    Xt,yt=test[FEATURES],test[TARGET]
    models = {
      'majority_baseline': DummyClassifier(strategy='most_frequent'),
      'logistic_regression': LogisticRegression(max_iter=500, solver='liblinear', random_state=42),
      'random_forest': RandomForestClassifier(n_estimators=80, max_depth=16, min_samples_leaf=10, random_state=42, n_jobs=2),
    }
    rows=[]; fig,ax=plt.subplots(figsize=(6,5))
    for name, estimator in models.items():
        print('Fitting',name,flush=True)
        pre = ColumnTransformer([('categorical',OneHotEncoder(handle_unknown='ignore'),CAT),('numeric',StandardScaler(),NUM)])
        pipeline=Pipeline([('features',pre),('classifier',estimator)])
        pipeline.fit(X,y)
        pred=pipeline.predict(Xt); prob=pipeline.predict_proba(Xt)[:,1]
        tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
        row={'model':name,'accuracy':accuracy_score(yt,pred),'precision':precision_score(yt,pred,zero_division=0),
             'recall':recall_score(yt,pred,zero_division=0),'f1':f1_score(yt,pred,zero_division=0),
             'roc_auc':roc_auc_score(yt,prob),'average_precision':average_precision_score(yt,prob),
             'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
        rows.append(row)
        fpr,tpr,_=roc_curve(yt,prob); ax.plot(fpr,tpr,label=f'{name} ({row["roc_auc"]:.3f})')
    ax.plot([0,1],[0,1],linestyle='--',label='chance'); ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Oct–Dec 2025 holdout ROC curves'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'model_roc.png',dpi=150); plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'model_metrics.csv',index=False)
    meta={'training_pool_rows':len(train),'training_sample_rows':len(fit),'test_rows':len(test),
          'training_sample_late_rate':float(y.mean()),'test_late_rate':float(yt.mean()),'training_period':'Jan–Sep 2025',
          'testing_period':'Oct–Dec 2025','features':FEATURES,'threshold':0.5,'seed':42,
          'model_parameters':{k:v.get_params() for k,v in models.items()},
          'note':'Initial fixed-parameter comparison; no hyperparameter optimization or test-driven selection.'}
    (out/'model_run.json').write_text(json.dumps(meta,indent=2,default=str))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=['eda','models','all'],default='all'); p.add_argument('--max-train',type=int,default=200000); args=p.parse_args()
    if args.max_train<100: p.error('--max-train must be at least 100')
    df,manifest=load_data(ROOT)
    # Separate timestamped run directories prevent mixing old metrics with new EDA.
    out=ROOT/'outputs'/('analysis_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')); out.mkdir()
    result={'generated_utc':datetime.now(timezone.utc).isoformat(),'source_manifest':manifest,'stage':args.stage}
    if args.stage in ('eda','all'): result.update(eda(df,out))
    if args.stage in ('models','all'): model(df,out,args.max_train)
    (out/'analysis_manifest.json').write_text(json.dumps(result,indent=2))
    print('Outputs:',out,flush=True)

if __name__=='__main__': main()
