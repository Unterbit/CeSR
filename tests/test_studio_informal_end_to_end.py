"""Exercise informal goals through inspection, training, report and prediction."""
import io, json, time
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from paretosignal.studio.server import create_app


@pytest.mark.parametrize('loader,target,goal', [
    (load_breast_cancer, 'diagnosis', 'Can you tell me diagnosis based on the measurements?'),
    (load_diabetes, 'progression', 'I wanna guess progression using these measurements'),
    (load_wine, 'wine_type', 'figure out wine type from the chemical readings'),
])
def test_real_data_inspect_train_report_and_predict(tmp_path, loader, target, goal):
    X,y=loader(return_X_y=True,as_frame=True)
    frame=X.iloc[:150, :8].copy();frame[target]=y.iloc[:150].to_numpy()
    data=frame.to_csv(index=False).encode()
    options={'preset':'quick','time_budget_s':15,'trial_timeout_s':5,'max_trials':6,'folds':2,
             'symbolic':'off','experience_mode':'off'}
    with TestClient(create_app(tmp_path/'studio')) as client:
        response=client.post('/api/inspect',files={'dataset':('data.csv',data)},
            data={'goal':goal,'options':json.dumps(options)})
        assert response.status_code==200, response.text
        plan=response.json();assert plan['ready'],plan.get('questions')
        assert plan['interpretation']['target']==target
        run=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']})
        assert run.status_code==200,run.text
        ident=run.json()['run_id'];deadline=time.monotonic()+55
        while time.monotonic()<deadline:
            state=client.get(f'/api/runs/{ident}').json()
            if state['status']!='running':break
            time.sleep(.25)
        assert state['status']=='complete',state
        report=client.get(state['result']['downloads']['readable_report'])
        assert report.status_code==200 and 'not an independent test score' in report.text
        predictions=frame.drop(columns=[target]).iloc[:5].to_csv(index=False).encode()
        response=client.post(f'/api/runs/{ident}/predict',files={'dataset':('new.csv',predictions)})
        assert response.status_code==200,response.text
        assert response.json()['total_rows']==5
