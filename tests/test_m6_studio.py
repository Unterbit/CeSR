"""Reviewed Studio settings and actual experimental confirmation runs."""
import io
import json
import time
import zipfile

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification

from paretosignal.studio.server import create_app


def dataset(seed=21):
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=seed)
    frame=pd.DataFrame(X,columns=[f'feature_{i}' for i in range(5)]);frame['outcome']=y
    return frame.to_csv(index=False)


def options(**changes):
    result={'preset':'quick','time_budget_s':35,'trial_timeout_s':10,'max_trials':10,'folds':3,
            'symbolic':'off','target':'outcome','task':'classification','input_kind':'tabular',
            'metric':'accuracy','split':'iid','experience_mode':'off','resume_mode':'off',
            'selection_mode':'accuracy','search_policy':'adaptive_multifidelity',
            'confirmation_mode':'common_cv','confirmation_repeats':2}
    result.update(changes);return result


def test_confirmed_plan_is_explicit_and_invalid_combinations_do_not_touch_history(tmp_path):
    root=tmp_path/'workspace'
    with TestClient(create_app(root)) as client:
        original=client.post('/api/inspect',files={'dataset':('train.csv',dataset())},
            data={'goal':'Predict outcome','options':json.dumps(options(search_policy='coverage_first',confirmation_mode='off'))})
        assert original.status_code==200,original.text
        prior=original.json();assert prior['ready']
        assert prior['plan']['settings']['search_policy']=='coverage_first'
        assert prior['plan']['settings']['ensemble'] is True
        reviewed=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome','options':options()})
        assert reviewed.status_code==200,reviewed.text
        plan=reviewed.json();settings=plan['plan']['settings']
        assert plan['ready'] and settings['search_policy']=='adaptive_multifidelity'
        assert settings['confirmation_mode']=='common_cv' and settings['confirmation_repeats']==2
        assert settings['ensemble'] is False and settings['experience_mode']=='off'
        assert 'falls back' in plan['plan']['confirmation_explanation']
        assert 'one training fold' in plan['plan']['search_explanation']
        assert any(step['title']=='Confirm finalists' for step in plan['plan']['steps'])
        assert plan['plan_token'] != prior['plan_token']
        invalid_ensemble=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(confirmation_mode='off',ensemble='false')})
        assert invalid_ensemble.status_code==422 and 'true or false' in invalid_ensemble.json()['detail']
        conflict=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(ensemble=True,confirmation_ensemble=False)})
        assert conflict.status_code==422 and 'conflicts' in conflict.json()['detail']
        assert client.post('/api/runs',json={'dataset_id':prior['dataset_id'],'plan_token':prior['plan_token']}).status_code==409
        invalid=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(experience_mode='read_write',resume_mode='off',retain_checkpoints=True)})
        assert invalid.status_code==422 and 'requires Warm start' in invalid.json()['detail']
        assert not (root/'experience'/'experience.sqlite3').exists()
        recording=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(experience_mode='read_write',resume_mode='off',meta_routing='heuristic')})
        assert recording.status_code==200,recording.text
        assert recording.json()['plan']['settings']['experience_mode']=='read_write'
        assert 'Only discovery-CV observations are saved' in recording.json()['plan']['confirmation_explanation']
        warmed=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(experience_mode='read_write',resume_mode='warm_start',meta_routing='heuristic')})
        assert warmed.status_code==200,warmed.text
        assert warmed.json()['plan']['settings']['resume_mode']=='warm_start'
        assert 'revalidated incumbent' in warmed.json()['plan']['confirmation_explanation']
        checkpoint=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(experience_mode='read_write',resume_mode='warm_start',retain_checkpoints=True)})
        assert checkpoint.status_code==200,checkpoint.text
        assert 'saves no new checkpoint' in checkpoint.json()['plan']['confirmation_explanation']
        neighbor=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(experience_mode='read_write',resume_mode='off',meta_routing='neighbors',lineage_id='fixture-target')})
        assert neighbor.status_code==200,neighbor.text
        assert neighbor.json()['plan']['settings']['meta_routing']=='neighbors'
        assert 'may guide search priorities' in neighbor.json()['plan']['experience']['explanation']
        weights={'accuracy':20,'latency':60,'size':20}
        reviewed_preferences=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(selection_mode='preferences',objective_weights=weights,accuracy_guardrail=.1)})
        assert reviewed_preferences.status_code==200,reviewed_preferences.text
        preferred_settings=reviewed_preferences.json()['plan']['settings']
        assert preferred_settings['selection_mode']=='preferences' and preferred_settings['objective_weights']==weights
        assert preferred_settings['accuracy_guardrail']==.1 and preferred_settings['confirmation_mode']=='common_cv'
        ensemble=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(confirmation_ensemble=True)})
        assert ensemble.status_code==200,ensemble.text
        assert ensemble.json()['plan']['settings']['confirmation_ensemble'] is True
        assert ensemble.json()['plan']['settings']['ensemble'] is True
        assert 'nested training-only folds' in ensemble.json()['plan']['confirmation_explanation']
        assert ensemble.json()['plan_token'] != plan['plan_token']
        invalid=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(confirmation_ensemble=True,selection_mode='preferences')})
        assert invalid.status_code==422 and 'accuracy-first' in invalid.json()['detail']
        invalid=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(confirmation_ensemble=True,experience_mode='read_write',resume_mode='off')})
        assert invalid.status_code==422 and 'no ensemble' in invalid.json()['detail']
        invalid=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome',
            'options':options(confirmation_repeats=4)})
        assert invalid.status_code==422
        for bad in (options(confirmation_repeats=True),options(search_policy=[]),options(confirmation_mode={})):
            invalid=client.post('/api/interpret',json={'dataset_id':prior['dataset_id'],'goal':'Predict outcome','options':bad})
            assert invalid.status_code==422,invalid.text


def test_studio_runs_reviewed_confirmation_and_exports_reviewed_plan(tmp_path):
    with TestClient(create_app(tmp_path/'workspace')) as client:
        response=client.post('/api/inspect',files={'dataset':('train.csv',dataset())},
            data={'goal':'Predict outcome','options':json.dumps(options())})
        assert response.status_code==200,response.text
        plan=response.json();assert plan['ready'],plan
        started=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']})
        assert started.status_code==200,started.text
        run_id=started.json()['run_id'];deadline=time.monotonic()+75
        while time.monotonic()<deadline:
            run=client.get('/api/runs/'+run_id).json()
            if run['status']!='running':break
            time.sleep(.15)
        assert run['status']=='complete',run
        result=run['result']
        assert result['confirmation']['status']=='complete'
        assert result['confirmation']['effective_repeats']==2
        assert result['score_kind']=='confirmation_cv'
        assert result['audit']['selection']['confirmation_audit']['status']=='verified'
        assert sum(bool(row['selected']) for row in result['leaderboard'])==1
        assert any(event.get('stage')=='confirmation' for event in run['events'])
        exported=client.get(result['downloads']['model']);assert exported.status_code==200
        with zipfile.ZipFile(io.BytesIO(exported.content)) as bundle:
            reviewed=json.loads(bundle.read('training_plan.json'))
            assert reviewed['plan']['settings']['confirmation_mode']=='common_cv'
            assert reviewed['plan']['settings']['confirmation_repeats']==2


def test_studio_runs_explicit_nested_ensemble_confirmation(tmp_path):
    with TestClient(create_app(tmp_path/'workspace')) as client:
        opts=options(confirmation_ensemble=True,confirmation_repeats=1,time_budget_s=60,max_trials=14)
        response=client.post('/api/inspect',files={'dataset':('train.csv',dataset(24))},
            data={'goal':'Predict outcome','options':json.dumps(opts)})
        assert response.status_code==200,response.text
        plan=response.json();assert plan['ready'] and plan['plan']['settings']['confirmation_ensemble']
        started=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']})
        assert started.status_code==200,started.text
        run_id=started.json()['run_id'];deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            run=client.get('/api/runs/'+run_id).json()
            if run['status']!='running':break
            time.sleep(.15)
        assert run['status']=='complete',run
        result=run['result']
        assert result['confirmation']['status']=='complete',result['confirmation']
        assert result['confirmation']['ensemble_candidate_status']=='frozen'
        assert result['audit']['selection']['confirmation_audit']['status']=='verified'
        assert sum(bool(row['selected']) for row in result['leaderboard'])==1
        exported=client.get(result['downloads']['model']);assert exported.status_code==200
        with zipfile.ZipFile(io.BytesIO(exported.content)) as bundle:
            reviewed=json.loads(bundle.read('training_plan.json'))
            assert reviewed['plan']['settings']['confirmation_ensemble'] is True


def test_studio_confirmation_can_save_discovery_experience(tmp_path):
    import sqlite3
    root=tmp_path/'workspace'
    with TestClient(create_app(root)) as client:
        opts=options(experience_mode='read_write',resume_mode='off',meta_routing='heuristic',confirmation_repeats=1)
        response=client.post('/api/inspect',files={'dataset':('train.csv',dataset())},
            data={'goal':'Predict outcome','options':json.dumps(opts)})
        assert response.status_code==200,response.text
        plan=response.json();assert plan['ready'] and plan['plan']['settings']['experience_mode']=='read_write'
        assert 'discovery-CV observations' in plan['plan']['confirmation_explanation']
        started=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']})
        assert started.status_code==200,started.text
        run_id=started.json()['run_id'];deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            run=client.get('/api/runs/'+run_id).json()
            if run['status']!='running':break
            time.sleep(.15)
        assert run['status']=='complete',run
        assert run['result']['confirmation']['status']=='complete'
        assert run['result']['audit']['selection']['confirmation_audit']['status']=='verified'
        with sqlite3.connect(root/'experience'/'experience.sqlite3') as db:
            assert db.execute("select count(*) from trials where evidence_kind='full_training_cv' and status='complete'").fetchone()[0]>0
            assert db.execute('select count(*) from incumbents').fetchone()[0]==0


def test_studio_warm_confirmation_reuses_reviewed_recipes(tmp_path):
    root=tmp_path/'workspace'
    with TestClient(create_app(root)) as client:
        seed_options=options(experience_mode='read_write',resume_mode='off',
                             confirmation_mode='off',confirmation_repeats=1,
                             ensemble=False,retain_checkpoints=True)
        response=client.post('/api/inspect',files={'dataset':('train.csv',dataset())},
            data={'goal':'Predict outcome','options':json.dumps(seed_options)})
        assert response.status_code==200,response.text
        plan=response.json()
        def run_plan(plan):
            started=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']})
            assert started.status_code==200,started.text
            deadline=time.monotonic()+90
            while time.monotonic()<deadline:
                run=client.get('/api/runs/'+started.json()['run_id']).json()
                if run['status']!='running':break
                time.sleep(.15)
            assert run['status']=='complete',run
            return run['result']
        initial=run_plan(plan)
        assert initial['experience']['incumbent']['checkpoint_status']=='saved'
        warm=client.post('/api/interpret',json={'dataset_id':plan['dataset_id'],'goal':'Predict outcome',
            'options':options(experience_mode='read_write',resume_mode='warm_start',retain_checkpoints=True,confirmation_repeats=1)})
        assert warm.status_code==200,warm.text
        result=run_plan(warm.json())
        assert result['confirmation']['status']=='complete'
        assert result['experience']['compatible_prior_recipes']>0
        assert result['experience']['counts']['warm_started']>0
        assert result['experience']['incumbent']['prior_found']
        assert result['experience']['incumbent']['checkpoint_status']=='verified'
        report=client.get(result['downloads']['report'])
        assert report.status_code==200
        evidence=report.json()['confirmation']
        assert evidence['incumbent_trial'] in evidence['frozen_trials']
        assert result['audit']['selection']['confirmation_audit']['status']=='verified'


def test_studio_discloses_read_only_confirmation(tmp_path):
    from paretosignal.automl.experience import ExperienceStore
    root=tmp_path/'workspace';path=root/'experience'/'experience.sqlite3'
    path.parent.mkdir(parents=True)
    store=ExperienceStore(path);store.close()
    with TestClient(create_app(root)) as client:
        opts=options(experience_mode='read',resume_mode='off',meta_routing='neighbors',
                     lineage_id='fixture-target',confirmation_repeats=1)
        response=client.post('/api/inspect',files={'dataset':('train.csv',dataset())},
            data={'goal':'Predict outcome','options':json.dumps(opts)})
        assert response.status_code==200,response.text
        plan=response.json()
        assert plan['ready'] and plan['plan']['experience']['mode']=='read'
        assert 'writes no experience' in plan['plan']['confirmation_explanation']
        assert 'may guide search priorities' in plan['plan']['experience']['explanation']


def test_studio_neighbor_confirmation_uses_reviewed_snapshot(tmp_path):
    from paretosignal.automl import AutoML,SearchSettings,TaskSpec
    root=tmp_path/'workspace';path=root/'experience'/'experience.sqlite3';path.parent.mkdir(parents=True)
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    def seed_prior(seed,lineage):
        X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=seed)
        frame=pd.DataFrame(X,columns=[f'feature_{i}' for i in range(5)])
        cfg=SearchSettings(time_budget_s=30,trial_timeout_s=10,max_trials=7,shortlist_size=5,finalists=2,folds=3,
            symbolic='off',signal_backends=False,ensemble=False,experience_mode='read_write',experience_path=str(path),
            lineage_id=lineage,candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb')])
        model=AutoML(task,cfg).fit(frame,y)
        assert sum(row['status']=='complete' and row['stage']!='screen' for row in model.leaderboard_)>=2
    seed_prior(7,'fixture-source')
    with TestClient(create_app(root)) as client:
        opts=options(experience_mode='read_write',resume_mode='off',meta_routing='neighbors',
                     lineage_id='fixture-target',confirmation_repeats=1)
        response=client.post('/api/inspect',files={'dataset':('train.csv',dataset())},
            data={'goal':'Predict outcome','options':json.dumps(opts)})
        assert response.status_code==200,response.text
        plan=response.json();assert plan['ready'] and plan['plan']['experience']['snapshot_sha256']
        seed_prior(9,'fixture-late')
        started=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']})
        assert started.status_code==200,started.text
        run_id=started.json()['run_id'];deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            run=client.get('/api/runs/'+run_id).json()
            if run['status']!='running':break
            time.sleep(.15)
        assert run['status']=='complete',run
        assert run['result']['confirmation']['status']=='complete'
        assert run['result']['experience']['transfer_lineages']==1
        assert run['result']['audit']['selection']['confirmation_audit']['status']=='verified'


def test_studio_explains_time_and_group_confirmation_boundaries(tmp_path):
    with TestClient(create_app(tmp_path/'workspace')) as client:
        timed=client.post('/api/inspect',files={'dataset':('train.csv',dataset())},
            data={'goal':'Predict outcome','options':json.dumps(options(split='time',gap=1))})
        assert timed.status_code==200,timed.text
        assert 'rolling time blocks' in timed.json()['plan']['confirmation_explanation']
        sample=client.get('/api/samples/groups').content
        grouped_options=options(target='output',task='regression',metric='rmse',split='group',group_column='machine_id')
        grouped=client.post('/api/inspect',files={'dataset':('groups.csv',sample)},
            data={'goal':'Predict output for new machines','options':json.dumps(grouped_options)})
        assert grouped.status_code==200,grouped.text
        assert 'whole groups' in grouped.json()['plan']['confirmation_explanation']
