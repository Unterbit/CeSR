"""Predict with the saved end-to-end pipeline from a trusted local run.
Usage: python -m paretosignal.predict_selected --model reports/run/selected_model.joblib \
 --data new_samples.csv --out new_predictions.csv
Never load joblib files from untrusted senders.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
from joblib import load


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--data',required=True)
    p.add_argument('--out',default='predictions.csv')
    args=p.parse_args()
    modelpath=Path(args.model)
    cols=json.loads((modelpath.parent/'feature_columns.json').read_text())
    df=pd.read_csv(args.data)
    missing=[col for col in cols if col not in df.columns]
    if missing:raise ValueError(f'Missing required feature columns: {missing}')
    model=load(modelpath)  # local/trusted file ONLY
    df['prediction']=model.predict(df[cols].to_numpy(dtype=float))
    df.to_csv(args.out,index=False)
    print('Saved predictions to',args.out)

if __name__=='__main__':main()
