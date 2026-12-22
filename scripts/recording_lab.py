"""Participant-held-out SVM on fixed-length summaries of variable-width CSI."""
import csv,json,sys
from pathlib import Path
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score,confusion_matrix
import joblib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/recording_svm'

def read_clip(path):
    local=path.parent.name=='S01'
    info=json.loads(path.with_suffix('.json').read_text()) if local else {}
    rows=[]
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            if local and float(row['host_time_s'])<info.get('exclude_first_s',0):continue
            raw=row['line'].split('[',1)[1].split(']')[0] if local else row['data'][1:-1]
            v=np.fromstring(raw,sep=',')
            if len(v)!=(384 if local else 104):raise ValueError((path,len(v)))
            rows.append(v)
    x=np.stack(rows)
    assert np.isfinite(x).all()
    return x,info

def features(x):
    # Pair norms are numerical summaries. No physical I/Q interpretation is required.
    a=np.hypot(x[:,::2],x[:,1::2])
    a/=max(a.mean(),1e-8)
    def rms(v):return np.sqrt(np.mean(v*v,axis=1))
    level=a.mean(1)
    shape=a/np.maximum(level[:,None],1e-8)
    out=[]
    for b in [a,shape]:
        for k in [1,max(2,len(x)//20),len(x)//4]:
            d=rms(b[k:]-b[:-k])
            out.extend([d.mean(),d.std(),*np.percentile(d,[10,50,90,99])])
        out.extend([np.mean(b.std(0)),np.std(b.std(0))])
    out.extend([level.std(),np.ptp(level),np.abs(np.diff(level)).mean()])
    return np.array(out),level

def fit(x,y,g):
    # Equal total training weight for each participant, then each class within them.
    weights=np.array([1/(2*sum((g==p)&(y==c))) for p,c in zip(g,y)])
    weights*=len(y)/weights.sum()
    return make_pipeline(StandardScaler(),SVC(C=3,kernel='rbf')).fit(x,y,standardscaler__sample_weight=weights,svc__sample_weight=weights)

def build():
    OUT.mkdir(exist_ok=True,parents=True)
    paths=sorted((ROOT/'WiFall').rglob('*.csv'))+sorted((ROOT/'data/S01').glob('*.csv'))
    records=[]
    for path in paths:
        if path.name.startswith('continuous_'):continue
        a,info=read_clip(path)
        feat,level=features(a)
        subject=info.get('session',path.parent.parent.name)
        activity=info.get('activity',path.parent.name.lower())
        r=dict(group=subject,activity=activity,label=int(activity in ('fall','fall_forward')),rep=info.get('rep'),n=len(a),features=feat.tolist(),id=path.stem if not info else activity+str(info['rep']))
        if info:r.update(trace=level.round(6).tolist(),start=info.get('exclude_first_s',0),duration=info['clip_s'],cue=info['action_cue_s'])
        records.append(r)
    (OUT/'features.json').write_text(json.dumps(records))
    return records

def browser_model(model):
    sc,svc=model.steps[0][1],model.steps[1][1]
    return dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),sv=svc.support_vectors_.tolist(),coef=svc.dual_coef_[0].tolist(),bias=svc.intercept_[0],gamma=svc._gamma)

def evaluate(records):
    x=np.array([r['features'] for r in records])
    y=np.array([r['label'] for r in records])
    groups=np.array([r['group'] for r in records])
    assert len(set(groups))==11
    rows=[]
    for p in np.unique(groups):
        test=groups==p
        m=fit(x[~test],y[~test],groups[~test])
        scores=m.decision_function(x[test])
        for i,s in zip(np.where(test)[0],scores):records[i]['score']=float(s)
        cm=confusion_matrix(y[test],scores>=0).ravel().tolist()
        rows.append(dict(subject=p,counts=cm,balanced=balanced_accuracy_score(y[test],scores>=0)))
    print(rows)
    print('macro',np.mean([r['balanced'] for r in rows]),'WiFall',np.mean([r['balanced'] for r in rows[:-1]]))
    local=groups=='S01'
    reps=np.array([r['rep'] or 0 for r in records])
    # Same-session personalization: a full repetition (four activities) is left out.
    session_models={}
    for rep in range(1,6):
        test=local & (reps==rep)
        train=local & ~test
        assert test.sum()==4 and train.sum()==16
        m=fit(x[train],y[train],groups[train])
        session_models[rep]=browser_model(m)
        scores=m.decision_function(x[test])
        for i,s in zip(np.where(test)[0],scores):records[i]['sessionScore']=float(s)
    print('local',confusion_matrix(y[local],[r['sessionScore']>=0 for r in records if r['group']=='S01']))
    baseline=[]
    for p in np.unique(groups[~local]):
        test=groups==p
        train=~test & ~local
        scores=fit(x[train],y[train],groups[train]).decision_function(x[test])
        for i,s in zip(np.where(test)[0],scores):records[i]["wifiScore"]=float(s)
        baseline.append(balanced_accuracy_score(y[test],scores>=0))
    print('WiFall only',np.mean(baseline))
    (OUT/'wifall_only.json').write_text(json.dumps(baseline))
    # Keep separate models for the two acquisition formats.
    model=fit(x[~local],y[~local],groups[~local])
    joblib.dump(model,OUT/'wifall.joblib')
    model=fit(x[local],y[local],groups[local])
    joblib.dump(model,OUT/'s01.joblib')
    # Check the separate, long empty-room capture using non-overlapping clips.
    stream=next((ROOT/'data/S01').glob('continuous_*.csv'))
    times,valid=[],[]
    rejected=0
    with stream.open(newline='') as f:
        for row in csv.DictReader(f):
            stamp=float(row['host_time_s'])
            if stamp<3:continue
            try:
                val=np.fromstring(row['line'].split('[',1)[1].split(']')[0],sep=',')
                if len(val)!=384 or not np.isfinite(val).all():raise ValueError()
            except (ValueError,IndexError):
                rejected+=1
                continue
            valid.append(val)
            times.append(stamp)
    print('invalid continuous packets',rejected)
    a,t=np.stack(valid),np.array(times)
    checks=np.stack([features(a[(t>=i)&(t<i+10)])[0] for i in range(3,591,10)])
    stress=model.decision_function(checks).tolist()
    (OUT/'empty_room.json').write_text(json.dumps(stress))
    print('empty room alerts',sum(v>=0 for v in stress),len(stress))
    export=browser_model(model)
    (OUT/'evaluation.json').write_text(json.dumps(rows,indent=2))
    (OUT/'predictions.json').write_text(json.dumps([{k:v for k,v in r.items() if k not in ('trace','features')} for r in records]))
    (ROOT/'demo/data.js').write_text('const experiment='+json.dumps(dict(sessionModels=session_models,folds=rows,stress=stress,baseline=baseline,clips=[r for r in records if r['group']=='S01'],model=export),separators=(',',':'))+';')
if __name__=='__main__':
    evaluate(json.loads((OUT/'features.json').read_text()) if '--cached' in sys.argv else build())
