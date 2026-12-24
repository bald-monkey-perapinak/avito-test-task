"""Reproducible, train-only chronological Avito ranking baselines.

Run from any directory: python -X utf8 run_baselines.py [--stage prepare|train|explain|report|all]
Local .notebook_deps is optional; otherwise install requirements.txt.
"""
from __future__ import annotations
import os, sys, json, time, gc, re, math, pickle, argparse, hashlib, unicodedata
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
def csv_path(directory, stem):
    """Resolve plain or compressed CSV; prefer the compressed file when both exist."""
    compressed = directory / f'{stem}.csv.gz'
    plain = directory / f'{stem}.csv'
    for path in (compressed, plain):
        if path.is_file():
            return path
    raise FileNotFoundError(f'Expected {plain.name} or {compressed.name} in {directory}')


def has_dataset(directory):
    return (directory / 'sample_submission.csv').is_file() and all(
        any((directory / f'{stem}{suffix}').is_file() for suffix in ('.csv', '.csv.gz'))
        for stem in ('train', 'test')
    )


def discover_data_directory():
    configured = os.environ.get('AVITO_DATA_DIR')
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if not has_dataset(candidate):
            raise FileNotFoundError(f'Expected train/test CSV (plain or gzip) and sample_submission.csv in {candidate}')
        return candidate
    kaggle = Path('/kaggle/input')
    if kaggle.is_dir():
        candidates = sorted({
            sample.parent for sample in kaggle.rglob('sample_submission.csv')
            if has_dataset(sample.parent)
        })
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise RuntimeError(f'Several Kaggle datasets found; set AVITO_DATA_DIR explicitly: {candidates}')
        raise FileNotFoundError('Attach the dataset to Kaggle Input with train/test CSV (plain or gzip) and sample_submission.csv')
    return HERE.parent


DATA = discover_data_directory()
WORK=Path(os.environ['AVITO_OUTPUT_DIR']).expanduser().resolve() if os.environ.get('AVITO_OUTPUT_DIR') else (Path('/kaggle/working')/'ranking_baselines' if Path('/kaggle/working').is_dir() else HERE)
WORK.mkdir(parents=True,exist_ok=True)
if (ROOT/'.notebook_deps').exists(): sys.path.insert(0,str(ROOT/'.notebook_deps'))
os.environ.setdefault('OMP_NUM_THREADS','6')
os.environ.setdefault('MPLCONFIGDIR',str(WORK/'.mplconfig'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

OUT=WORK/'results'; CACHE=WORK/'cache'
OUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
SEED=42; THREADS=6; ROUNDS=200
TOKEN=re.compile(r'[^\W_]+',re.UNICODE)
DISCOUNT=1/np.log2(np.arange(2,12)); PREFIX=np.r_[0,np.cumsum(DISCOUNT)]
CAT=['category','location_id']
TEXT=['query_n_tokens','title_n_tokens','query_missing','title_missing','query_redacted','title_redacted',
      'token_recall','jaccard','title_query_len_ratio','query_oov_fraction','bm25','bm25_percentile','bm25_gap_to_max']
RAW=['pctr','price','item_age_days','user_known','user_history_present','user_views_7d',
     'user_item_views_7d','user_logcat_views_7d','user_item_hours_since_view','user_logcat_view_share_7d',
     'user_logcat_hours_since_view','user_logcat_median_view_price_7d','price_vs_user_logcat_median_7d']

def log(s): print(time.strftime('%H:%M:%S'),s,flush=True)
def dump_json(obj,path): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def normalize(x):
    if pd.isna(x): return ''
    text=unicodedata.normalize('NFKC',str(x)).casefold().replace('ё','е').replace('[скрыто]',' ')
    return ' '.join(TOKEN.findall(text))
def bm25_score(q:tuple[str,...],t:tuple[str,...],idf:dict,avgdl:float,k1=1.5,b=.75):
    if not q or not t: return 0.
    counts=Counter(t);norm=k1*(1-b+b*len(t)/avgdl)
    return math.fsum(idf.get(w,0.)*counts[w]*(k1+1)/(counts[w]+norm) for w in dict.fromkeys(q) if w in counts)

def fit_bm25(fit_before_day=4, cache_dir=None, output_dir=None):
    cache_dir=Path(cache_dir) if cache_dir is not None else CACHE
    output_dir=Path(output_dir) if output_dir is not None else OUT
    cache_dir.mkdir(parents=True,exist_ok=True);output_dir.mkdir(parents=True,exist_ok=True)
    log(f'BM25: unique (item_id, normalized title), days < {fit_before_day}')
    seen=set();df=Counter();N=0;total_len=0
    for ci,ch in enumerate(pd.read_csv(csv_path(DATA, 'train'),usecols=['item_id','day','title'],dtype={'item_id':'string'},chunksize=200_000)):
        ch=ch.loc[ch.day<fit_before_day,['item_id','title']].copy()
        ch['norm']=ch.title.map(normalize)
        hashes=pd.util.hash_pandas_object(ch[['item_id','norm']],index=False).to_numpy()
        local=set()
        for h,title in zip(hashes,ch.norm):
            h=int(h)
            if not title or h in seen or h in local: continue
            words=title.split();N+=1;total_len+=len(words);df.update(set(words));local.add(h)
        seen.update(local)
        if ci%4==0: log(f'corpus chunk {ci}: {N:,} unique title variants; vocab {len(df):,}')
    assert N>0
    idf={w:math.log1p((N-n+.5)/(n+.5)) for w,n in df.items()}
    state={'idf':idf,'N':N,'avgdl':total_len/N,'k1':1.5,'b':.75,'vocab':len(idf),
        'corpus':f'nonempty normalized item-title variants, days < {fit_before_day}; 64-bit dedup hash',
        'dedup_hash_collision_caveat':'64-bit pandas hashes; negligible but not impossible collision risk'}
    with open(cache_dir/'bm25.pkl','wb') as f: pickle.dump(state,f,protocol=5)
    dump_json({k:v for k,v in state.items() if k!='idf'},output_dir/'bm25_corpus.json')
    log(f'BM25 corpus ready N={N:,}, avgdl={state["avgdl"]:.3f}, vocab={len(idf):,}')
    return state

def prepare(fit_before_day=4, cache_dir=None, output_dir=None, include_test=False):
    cache_dir=Path(cache_dir) if cache_dir is not None else CACHE
    output_dir=Path(output_dir) if output_dir is not None else OUT
    cache_dir.mkdir(parents=True,exist_ok=True);output_dir.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();state=fit_bm25(fit_before_day,cache_dir,output_dir);parts=[]
    def chunks():
        sources=[('train',csv_path(DATA, 'train'))]
        if include_test: sources.append(('test',csv_path(DATA, 'test')))
        for partition,path in sources:
            for chunk in pd.read_csv(path,dtype={'search_id':'string','item_id':'string'},chunksize=200_000):
                if partition=='test' and 'target' in chunk.columns:
                    raise ValueError('test must not contain target')
                chunk['_partition']=partition
                yield chunk
    for ci,ch in enumerate(chunks()):
        qs={x:tuple(normalize(x).split()) for x in ch['query'].dropna().unique()}
        ts={x:tuple(normalize(x).split()) for x in ch.title.dropna().unique()}
        rows=[]
        for q,t in zip(ch['query'],ch.title):
            a,b=qs.get(q,()),ts.get(t,());sa,sb=set(a),set(b);over=len(sa&sb)
            rows.append((len(a),len(b),not a,not b,'[скрыто]' in str(q).lower(),'[скрыто]' in str(t).lower(),
                over/len(sa) if sa and sb else np.nan,over/len(sa|sb) if sa and sb else np.nan,
                len(b)/len(a) if a else np.nan,sum(w not in state['idf'] for w in sa)/len(sa) if sa else np.nan,
                bm25_score(a,b,state['idf'],state['avgdl'])))
        values=np.asarray(rows,dtype='float32')
        for j,c in enumerate(TEXT[:11]): ch[c]=values[:,j]
        parts.append(ch.drop(columns=['query','title']))
        if ci%4==0: log(f'feature chunk {ci} / train rows {sum(len(x) for x in parts):,}')
    frame=pd.concat(parts,ignore_index=True);del parts;gc.collect()
    # Exact baseline retains source float64 pctr; model predictors use float32 below.
    frame['pctr_exact']=frame.pctr
    # Keep query-relative features separate if train and test reuse identifiers.
    frame['qcode']=pd.factorize(pd.MultiIndex.from_frame(frame[['_partition','search_id']]),sort=False)[0].astype('int32')
    frame['item_lex']=pd.factorize(frame.item_id,sort=True)[0].astype('int32')
    group=frame.groupby('qcode',sort=False)
    frame['query_size']=group.pctr.transform('size').astype('float32')
    for f in ['pctr','price','item_age_days','bm25']:
        stem={'item_age_days':'age'}.get(f,f)
        frame[f'{stem}_percentile']=group[f].rank(method='average',pct=True).astype('float32')
    frame['bm25_gap_to_max']=(group.bm25.transform('max')-frame.bm25).astype('float32')
    frame['pctr_gap_to_max']=(group.pctr.transform('max')-frame.pctr).astype('float32')
    frame['price_log_vs_search_median']=(np.log1p(frame.price.clip(lower=0))-np.log1p(group.price.transform('median').clip(lower=0))).astype('float32')
    frame['abs_user_price_gap']=frame.price_vs_user_logcat_median_7d.abs().astype('float32')
    frame['item_repeat']=np.where(frame.user_item_views_7d.notna(),frame.user_item_views_7d.gt(0),np.nan).astype('float32')
    for f in ['price','item_age_days','user_views_7d','user_item_views_7d','user_logcat_views_7d']:
        frame['log1p_'+f]=np.log1p(frame[f].clip(lower=0)).astype('float32')
    # All learned unsupervised dictionaries only see fitting days. Each library receives the reserved
    # unseen category level. Native encoders differ; feature identities and split remain shared.
    fitmask=frame['_partition'].eq('train') & frame.day.lt(fit_before_day)
    for c in CAT:
        original=frame[c].astype('string').fillna('__MISSING__')
        cats=sorted(original[fitmask].unique().tolist())
        frame[c]=pd.Categorical(original.where(original.isin(cats),'__UNSEEN__'),categories=cats+['__UNSEEN__'])
        freq=original[fitmask].value_counts(normalize=True)
        frame[c+'_fit_frequency']=original.map(freq).fillna(0).to_numpy(dtype='float32')
    engineered=['query_size','pctr_percentile','price_percentile','age_percentile','pctr_gap_to_max',
        'price_log_vs_search_median','abs_user_price_gap','item_repeat']+['log1p_'+f for f in ['price','item_age_days','user_views_7d','user_item_views_7d','user_logcat_views_7d']]+[c+'_fit_frequency' for c in CAT]
    candidates=RAW+CAT+TEXT+engineered
    # Data-dependent filtering is train-only and target-free. Per-query invariants stay as interactions.
    dropped=[f for f in candidates if frame.loc[fitmask,f].nunique(dropna=False)<=1]
    features=[f for f in candidates if f not in dropped]
    for f in features:
        if f not in CAT: frame[f]=pd.to_numeric(frame[f],errors='coerce').replace([np.inf,-np.inf],np.nan).astype('float32')
    assert len(set(features))==len(features)
    assert not {'target','day','search_id','item_id','qcode','item_lex','pctr_exact'}&set(features)
    assert frame.groupby('qcode').day.nunique().max()==1
    assert not frame.duplicated(['_partition','search_id','item_id']).any()
    frame.to_pickle(cache_dir/'features_train.pkl',protocol=5)
    info={'features':features,'text_features':[f for f in TEXT if f in features],
        'bm25_features':[f for f in features if f.startswith('bm25')], 'categorical':CAT,
        'dropped_constant_train_only':dropped,'excluded_by_design':['search_id','item_id','day','query','title','target','raw query/item target aggregates'],
        'rows':len(frame),'prepare_seconds':time.perf_counter()-started,'seed':SEED,'rounds':ROUNDS,'threads':THREADS,
        'fit_before_day':fit_before_day,'includes_test':include_test,
        'split':f'feature dictionaries fit on labeled train days < {fit_before_day}; other rows transformed only',
        'pctr_precision':'original float64 for baseline, float32 for model predictors',
        'bm25_zero_policy':'missing/empty/OOV query or title contributes score0; separate missing/OOV indicators'}
    dump_json(info,output_dir/'feature_manifest.json')
    log(f'PREPARE DONE {len(frame):,} rows; {len(features)} features; {info["prepare_seconds"]:.1f}s')

class ExactMetric:
    def __init__(self,frame):
        self.q,self.ids=pd.factorize(frame.search_id,sort=False)
        self.item=pd.factorize(frame.item_id,sort=True)[0]
        self.y=frame.target.to_numpy();self.nq=len(self.ids)
        self.n=np.bincount(self.q,minlength=self.nq)
        self.n1=np.bincount(self.q,weights=self.y==1,minlength=self.nq).astype(int)
        self.n3=np.bincount(self.q,weights=self.y==3,minlength=self.nq).astype(int)
        self.idcg=3*PREFIX[np.minimum(self.n3,10)]+PREFIX[np.minimum(self.n1+self.n3,10)]-PREFIX[np.minimum(self.n3,10)]
    def evaluate(self,score):
        score=np.asarray(score);assert np.isfinite(score).all()
        order=np.lexsort((self.item,-score,self.q));q=self.q[order]
        starts=np.r_[0,np.flatnonzero(np.diff(q))+1]
        rank=np.arange(len(order))-np.repeat(starts,np.diff(np.r_[starts,len(order)]))+1
        top=rank<=10
        dcg=np.bincount(q[top],weights=self.y[order[top]]*DISCOUNT[rank[top]-1],minlength=self.nq)
        val=np.divide(dcg,self.idcg,out=np.full(self.nq,np.nan),where=self.idcg>0)
        recalls={}
        for label in [1,3]:
            total=self.n1 if label==1 else self.n3
            found=np.bincount(q[top],weights=self.y[order[top]]==label,minlength=self.nq)
            m=total>0
            recalls[f'macro_recall_{label}_at10']=np.mean(found[m]/total[m])
            recalls[f'micro_recall_{label}_at10']=found.sum()/total.sum()
            recalls[f'hit_{label}_at10']=(found[m]>0).mean()
        return {'ndcg':np.nanmean(val),'eligible_searches':int((self.idcg>0).sum()),'all_searches':self.nq,
            'contact_searches':int((self.n3>0).sum()),'ndcg_contact_searches':val[self.n3>0].mean(),
            'ndcg_open_only_searches':val[(self.n1>0)&(self.n3==0)].mean(),**recalls},val

def metric_checks(valid,metric):
    score=valid.pctr_exact.to_numpy()
    _,values=metric.evaluate(score)
    r=np.random.default_rng(SEED)
    for q in r.choice(metric.nq,40,replace=False):
        g=valid.iloc[np.flatnonzero(metric.q==q)]
        ordered=g.sort_values(['pctr_exact','item_id'],ascending=[False,True])
        ideal=np.sort(g.target.to_numpy())[::-1][:10]
        den=(ideal*DISCOUNT[:len(ideal)]).sum()
        exact=(ordered.target.to_numpy()[:10]*DISCOUNT[:min(10,len(g))]).sum()/den if den else np.nan
        assert np.isclose(exact,values[q],equal_nan=True)
    assert np.allclose(metric.evaluate(valid.target.to_numpy())[1][metric.idcg>0],1)
    toy=pd.DataFrame({'search_id':['x','x','x','z'],'item_id':['2','10','3','0'],'target':[3,0,1,0]})
    m=ExactMetric(toy);v=m.evaluate(np.zeros(4))[1]
    assert np.isclose(v[0],(3*DISCOUNT[1]+DISCOUNT[2])/(3+DISCOUNT[1])) and np.isnan(v[1])
    log('Exact metric checks passed: 40 independent queries, linear gain, lex ties, all-zero, oracle')

def paired_ci(a,b,B=2000):
    delta=np.asarray(a)-np.asarray(b);delta=delta[np.isfinite(delta)]
    r=np.random.default_rng(SEED);boot=[]
    for start in range(0,B,40):
        size=min(40,B-start);boot.extend(delta[r.integers(0,len(delta),size=(size,len(delta)))].mean(axis=1))
    return {'delta':delta.mean(),'ci95_low':np.quantile(boot,.025),'ci95_high':np.quantile(boot,.975),
        'improved_queries':(delta>1e-12).mean(),'worsened_queries':(delta< -1e-12).mean()}

def load_data():
    frame=pd.read_pickle(CACHE/'features_train.pkl')
    info=json.loads((OUT/'feature_manifest.json').read_text(encoding='utf-8'))
    sums=frame.groupby('qcode',sort=False).target.transform('sum')
    # All-zero fitting groups give no useful positive/negative ranking pairs.
    fit=frame[(frame.day<4)&(sums>0)].copy()
    valid=frame[frame.day==4].copy()
    # Factorized group codes ensure whole groups are contiguous, regardless of CSV ordering.
    for d in [fit,valid]:
        d['group_id']=pd.factorize(d.search_id,sort=False)[0].astype('int32')
        d.sort_values('group_id',kind='stable',inplace=True);d.reset_index(drop=True,inplace=True)
    del frame,sums;gc.collect()
    log(f'FIT {len(fit):,} rows/{fit.group_id.nunique():,} eligible groups; VALID {len(valid):,}/{valid.group_id.nunique():,} groups')
    return fit,valid,info

def cat_frame(data,features):
    x=data[features].copy()
    for c in CAT:
        if c in x: x[c]=x[c].astype('string').fillna('__MISSING__').astype(object)
    return x

def train_models():
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRanker,Pool
    fit,valid,info=load_data();features=info['features']
    metric=ExactMetric(valid);metric_checks(valid,metric)
    text_coverage=valid.groupby('group_id',sort=False).bm25.agg(['min','max','size'])
    dump_json({'validation_searches':len(text_coverage),'any_positive_bm25_share':float(text_coverage['max'].gt(0).mean()),
        'variable_bm25_share':float(text_coverage['max'].gt(text_coverage['min']).mean()),
        'all_zero_bm25_searches':int(text_coverage['max'].eq(0).sum()),
        'query_missing_rows':int(valid.query_missing.sum()),'title_missing_rows':int(valid.title_missing.sum()),
        'query_oov_fraction_mean':float(valid.query_oov_fraction.mean())},OUT/'bm25_validation_coverage.json')
    groups=fit.groupby('group_id',sort=False).size().to_numpy()
    per_query=pd.DataFrame({'search_id':metric.ids,'candidate_count':metric.n,'n_open':metric.n1,'n_contact':metric.n3,'idcg':metric.idcg})
    predictions=valid[['search_id','item_id','target','pctr_exact','bm25']].copy()
    results=[];baseline=None
    def record(name,pred,seconds=0.,nfeatures=0,params=None):
        nonlocal baseline
        report,values=metric.evaluate(pred)
        if baseline is None: baseline=values.copy()
        report.update(paired_ci(values,baseline));report.update(model=name,fit_seconds=seconds,features=nfeatures,
            fit_rows=len(fit),fit_queries=len(groups),rounds=ROUNDS if nfeatures else 0)
        results.append(report);per_query[name]=values;predictions[name]=pred
        pd.DataFrame(results).to_csv(OUT/'metrics.csv',index=False)
        per_query.to_csv(OUT/'per_query_metrics.csv.gz',index=False,compression='gzip')
        dump_json(params or {},OUT/(name+'_params.json'))
        log(f'{name}: NDCG={report["ndcg"]:.8f}, delta={report["delta"]:+.8f}, fit={seconds:.1f}s')
    record('pctr',valid.pctr_exact.to_numpy())
    record('bm25_only',valid.bm25.to_numpy())
    base_lgb={'objective':'lambdarank','metric':'None','label_gain':[0,1,2,3],'n_estimators':ROUNDS,
        'learning_rate':.06,'num_leaves':31,'max_depth':6,'min_child_samples':80,'reg_lambda':3.,
        'subsample':1.,'colsample_bytree':1.,'max_bin':127,'lambdarank_truncation_level':13,
        'random_state':SEED,'n_jobs':THREADS,'verbosity':-1,'deterministic':True,'force_col_wise':True}
    variants=[('lightgbm',features),('lightgbm_no_bm25',[f for f in features if f not in info['bm25_features']]),
        ('lightgbm_no_text',[f for f in features if f not in info['text_features']]),
        ('lightgbm_compact',[f for f in features if not f.startswith('log1p_')])]
    for name,fs in variants:
        log('Fitting '+name);t=time.perf_counter()
        model=lgb.LGBMRanker(**base_lgb)
        model.fit(fit[fs],fit.target,group=groups,categorical_feature=[c for c in CAT if c in fs])
        sec=time.perf_counter()-t
        model.booster_.save_model(str(OUT/(name+'.txt')))
        record(name,model.predict(valid[fs]),sec,len(fs),dict(base_lgb,features=fs))
        del model;gc.collect()
    xp={'objective':'rank:ndcg','ndcg_exp_gain':False,'eval_metric':'ndcg@10','tree_method':'hist',
        'device':'cpu','n_estimators':ROUNDS,'learning_rate':.06,'max_depth':6,'min_child_weight':20,
        'reg_lambda':3.,'max_bin':127,'subsample':1.,'colsample_bytree':1.,'enable_categorical':True,
        'max_cat_to_onehot':8,'lambdarank_pair_method':'topk','lambdarank_num_pair_per_sample':10,
        'lambdarank_unbiased':False,'random_state':SEED,'n_jobs':THREADS,'verbosity':1}
    log('Fitting xgboost');t=time.perf_counter();model=xgb.XGBRanker(**xp)
    model.fit(fit[features],fit.target,qid=fit.group_id.to_numpy(),verbose=False)
    sec=time.perf_counter()-t;model.save_model(OUT/'xgboost.json')
    record('xgboost',model.predict(valid[features]),sec,len(features),dict(xp,features=features))
    del model;gc.collect()
    cp={'loss_function':'YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=5',
        'eval_metric':'NDCG:top=10;type=Base;denominator=LogPosition','iterations':ROUNDS,'learning_rate':.06,
        'depth':6,'l2_leaf_reg':3.,'random_seed':SEED,'thread_count':THREADS,'task_type':'CPU',
        'allow_writing_files':False,'verbose':50,'one_hot_max_size':10,'bootstrap_type':'No',
        'max_ctr_complexity':1,'border_count':127,'use_best_model':False}
    log('Fitting catboost');t=time.perf_counter()
    pool=Pool(cat_frame(fit,features),label=fit.target,group_id=fit.group_id.to_numpy(),cat_features=CAT)
    model=CatBoostRanker(**cp);model.fit(pool)
    sec=time.perf_counter()-t;model.save_model(str(OUT/'catboost.cbm'))
    record('catboost',model.predict(cat_frame(valid,features)),sec,len(features),dict(cp,features=features))
    del model,pool;gc.collect()
    predictions.to_csv(OUT/'validation_predictions.csv.gz',index=False,compression='gzip')
    # Ablations use same fitting rows/rounds/config; paired differences do not select a model.
    ablations=[]
    for variant in ['lightgbm_no_bm25','lightgbm_no_text','lightgbm_compact']:
        ablations.append({'comparison':f'lightgbm minus {variant}',**paired_ci(per_query.lightgbm,per_query[variant])})
    pd.DataFrame(ablations).to_csv(OUT/'ablations.csv',index=False)
    versions={k:mod.__version__ for k,mod in [('numpy',np),('pandas',pd),('lightgbm',lgb),('xgboost',xgb)]}
    import catboost
    versions['catboost']=catboost.__version__;versions['python']=sys.version
    dump_json(versions,OUT/'versions.json')
    log('TRAINING DONE')

def explain_models():
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRanker,Pool
    import shap
    _,valid,info=load_data();features=info['features']
    # Uniform complete queries includes all-zero searches; not target-stratified.
    ids=valid.group_id.drop_duplicates().to_numpy()
    chosen=np.random.default_rng(SEED).choice(ids,size=min(128,len(ids)),replace=False)
    sample=valid[valid.group_id.isin(chosen)].copy();x=sample[features]
    sample[['search_id','item_id','target']].to_csv(OUT/'shap_sample.csv.gz',index=False,compression='gzip')
    log(f'SHAP same sample: {len(sample):,} rows / {len(chosen)} complete valid searches')
    aggregate=[];timings=[]
    sns.set_theme(style='whitegrid',palette='colorblind')
    for name in ['lightgbm','xgboost','catboost']:
        t=time.perf_counter()
        if name=='lightgbm':
            model=lgb.Booster(model_file=str(OUT/'lightgbm.txt'))
            contributions=model.predict(x,pred_contrib=True,num_threads=THREADS)
            pred=model.predict(x,num_threads=THREADS)
        elif name=='xgboost':
            model=xgb.Booster();model.load_model(OUT/'xgboost.json');model.set_param({'nthread':THREADS})
            matrix=xgb.DMatrix(x,enable_categorical=True)
            contributions=model.predict(matrix,pred_contribs=True);pred=model.predict(matrix)
        else:
            model=CatBoostRanker();model.load_model(str(OUT/'catboost.cbm'))
            pool=Pool(cat_frame(sample,features),cat_features=CAT)
            contributions=model.get_feature_importance(pool,type='ShapValues',thread_count=THREADS)
            pred=model.predict(pool,thread_count=THREADS)
        contributions=np.asarray(contributions)
        phi=contributions[:,:-1];bias=contributions[:,-1]
        residual=np.max(np.abs(phi.sum(axis=1)+bias-pred))
        assert np.allclose(phi.sum(axis=1)+bias,pred,rtol=2e-4,atol=2e-4), (name,residual)
        phi_frame=pd.DataFrame(phi,columns=features)
        centered=phi_frame-phi_frame.groupby(sample.group_id.to_numpy()).transform('mean')
        mean_abs=np.abs(phi).mean(axis=0);within=np.abs(centered).mean(axis=0)
        for f,a,w in zip(features,mean_abs,within):aggregate.append({'model':name,'feature':f,'mean_abs_shap':a,'mean_abs_query_centered_shap':w})
        np.savez_compressed(OUT/(name+'_shap.npz'),phi=phi,base=bias,group_id=sample.group_id.to_numpy())
        # Native exact TreeSHAP implementations support categorical splits; SHAP library renders Explanation.
        expl=shap.Explanation(values=phi,base_values=bias,feature_names=features)
        shap.plots.bar(expl,max_display=18,show=False)
        plt.title(f'{name}: mean |SHAP|, raw ranking score')
        plt.tight_layout();plt.savefig(OUT/(name+'_shap_bar.png'),dpi=140,bbox_inches='tight');plt.close('all')
        table=pd.DataFrame({'feature':features,'value':within}).nlargest(18,'value').sort_values('value')
        fig,ax=plt.subplots(figsize=(9,6));ax.barh(table.feature,table.value)
        ax.set(xlabel='mean |SHAP − mean SHAP within search|',title=name+': вариация вклада внутри выдачи')
        fig.tight_layout();fig.savefig(OUT/(name+'_shap_within.png'),dpi=140,bbox_inches='tight');plt.close(fig)
        timings.append({'model':name,'seconds':time.perf_counter()-t,'sample_rows':len(sample),'sample_queries':len(chosen),'max_additivity_error':float(residual)})
        log(f'SHAP {name}: {timings[-1]}')
    pd.DataFrame(aggregate).to_csv(OUT/'shap_importance.csv',index=False)
    pd.DataFrame(timings).to_csv(OUT/'shap_timings.csv',index=False)
    versions=json.loads((OUT/'versions.json').read_text());versions['shap']=shap.__version__;dump_json(versions,OUT/'versions.json')

def report():
    metrics=pd.read_csv(OUT/'metrics.csv');ablation=pd.read_csv(OUT/'ablations.csv')
    importance=pd.read_csv(OUT/'shap_importance.csv')
    sns.set_theme(style='whitegrid',palette='colorblind')
    fig,ax=plt.subplots(figsize=(11,4));sns.barplot(data=metrics,x='model',y='ndcg',ax=ax)
    ax.set(ylabel='Exact contest NDCG@10',xlabel='',title='День 4: фиксированные baseline и ablation')
    ax.tick_params(axis='x',rotation=25);fig.tight_layout();fig.savefig(OUT/'ranking_comparison.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));m=metrics[metrics.model!='pctr'].copy()
    ax.errorbar(m.delta,m.model,xerr=[m.delta-m.ci95_low,m.ci95_high-m.delta],fmt='o',capsize=4)
    ax.axvline(0,color='black',linestyle='--');ax.set(xlabel='Δ NDCG@10 vs pctr, day4',title='Парный bootstrap, 2000 ресэмплов выдач')
    fig.tight_layout();fig.savefig(OUT/'ranking_paired_ci.png',dpi=140);plt.close(fig)
    dump_json({'created':time.strftime('%Y-%m-%d %H:%M:%S'),'metric_checks':'40 independent queries plus ties, zero group, perfect oracle',
        'test_used':False,'fixed_rounds':ROUNDS,'same_features_primary_models':True,'native_categorical':True,
        'fit_all_zero_groups':'removed consistently for all models; no label preference pairs',
        'validation_scope':'day4, all search candidates; average only eligible queries',
        'ci_scope':'paired day4 query bootstrap only, not gap/user/item dependence or post-selection protection',
        'shap_scope':'native exact TreeSHAP, raw scores, same128 complete validation queries; library SHAP Explanation plots',
        'features_filtering':'train-only constants removed; raw IDs/day/raw text excluded; query-invariants retained for interactions',
        'ablation_scope':'predeclared LightGBM no-BM25, no-text, no log1p copies, same rows/rounds/settings; no SHAP-based retraining',
        'shap_warning':'raw score scales differ across models; correlated features share credit, importance is not causal or gain guarantee'},OUT/'run_summary.json')
    # The unexecuted 05 launcher stays intact. A separate executed report is optional:
    # build_notebook()
    log('REPORT DONE')

def build_notebook():
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    # Report notebook has embedded executed tables/figures and transparent reproducible command.
    # Training source remains portable in run_baselines.py; reopening notebook does not retrain by default.
    nb=nbformat.v4.new_notebook()
    def md(s):nb.cells.append(nbformat.v4.new_markdown_cell(s))
    def code(s):nb.cells.append(nbformat.v4.new_code_cell(s))
    md('''# Авито: BM25 и три baseline ранжирования\n\nПолный воспроизводимый запуск на **train.csv.gz**. Test не читается. Fit: дни 0–3, validation: день 4.\nЧисло деревьев заранее фиксировано: 200; ранняя остановка и подбор по дню 4 не применяются.\nВсе нулевые fitting-выдачи исключены одинаково у трёх ранкеров: в них нет пар с разными метками.\nВ validation сохраняются все кандидаты; итоговый NDCG усредняет только выдачи с действием.\n\nМетрика: линейный gain 0/1/3, top10, log2 discount, равный вес eligible выдач, ties по лексикографическому item_id.\nОфициальные метрики пакетов имеют другие corner cases; финальное сравнение использует независимый общий расчёт.''')
    md('''## Воспроизведение и протокол\n\nИсходный код: `ranking_baselines/run_baselines.py`, зависимости: `ranking_baselines/requirements.txt`.\n```bash\npython -m pip install -r ranking_baselines/requirements.txt\npython -X utf8 ranking_baselines/run_baselines.py --stage all\n```\nСтадии `prepare`, `train`, `explain`, `report` доступны отдельно. Результаты, параметры, модели и validation-прогнозы сохраняются в `ranking_baselines/results`.\nОбработка выполняется на CPU с 6 потоками. Одинаковое число деревьев не означает одинаковую ёмкость алгоритмов или оптимальный подбор.\n\nBM25: k1=1.5, b=.75; положительный Robertson IDF `log(1+(N-df+.5)/(df+.5))`; уникальные пары `(item_id, нормализованный title)` только дней 0–3.\nНормализация Unicode, нижний регистр, ё→е, пунктуация и `[скрыто]` заменяются разделителями. Нет лемматизации/стоп-слов/обучения на validation.\nИзменённые заголовки одного item — отдельные документы; повторные показы одинакового варианта считаются один раз. Дедупликация по 64-битному хешу имеет пренебрежимо малый ненулевой риск коллизии.\nПустой/OOV запрос или заголовок дают BM25=0; отдельные признаки показывают пропуски и OOV. При ties BM25 работает тот же item_id tie-break.\n\nLightGBM: LambdaRank, `label_gain=[0,1,2,3]`, truncation13. XGBoost: rank:ndcg, `ndcg_exp_gain=False`, topk10.\nCatBoost: CPU YetiRank NDCG, `dcg_type=Base`, `dcg_denominator=LogPosition`, top10; это приближённая оптимизация NDCG.\n[LightGBM](https://lightgbm.readthedocs.io/en/stable/Parameters.html) · [XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html) · [CatBoost](https://catboost.ai/docs/en/concepts/loss-functions-ranking)''')
    code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
here=Path.cwd()
BASE=next(p for p in [here/'ranking_baselines',here/'DS Bootcamp Classic ML + LLM 27w1'/'ranking_baselines',here.parent/'DS Bootcamp Classic ML + LLM 27w1'/'ranking_baselines'] if (p/'results'/'metrics.csv').exists())
RESULTS=BASE/'results'
pd.set_option('display.max_columns',25)
pd.set_option('display.max_rows',80)
pd.set_option('display.float_format',lambda x:f'{x:.6f}')
manifest=json.loads((RESULTS/'feature_manifest.json').read_text(encoding='utf-8'))
display(pd.Series(json.loads((RESULTS/'versions.json').read_text(encoding='utf-8'))).to_frame('version'))
display(pd.Series(json.loads((RESULTS/'bm25_corpus.json').read_text(encoding='utf-8'))).to_frame('BM25'))
print('Features:',len(manifest['features']))
print('Dropped train-only constants:',manifest['dropped_constant_train_only'])
print('All predictors:',', '.join(manifest['features']))""")
    md('''## Общие признаки и фильтрация\n\nВсе три основных ранкера видят один и тот же набор: исходные числовые признаки, native категории category/location,\nBM25 и overlap, относительные pctr/price/age внутри полной выдачи, отношение цены к её медиане, повторные просмотры,\nразрыв с пользовательской ценой и train-only частоты категорий. Типы категорий и частоты определяются только на fitting-днях.\nНеизвестные категориальные значения получают отдельный sentinel. Сырые search/item ID, day и raw query/title в модели не передаются.\nПризнаки с единственным значением (включая пропуск как значение) удаляются только по fit. Query-invariant история сохранена: она может участвовать во взаимодействиях.\nТаргетные item/query-агрегаты не строятся; относительные признаки используют только признаки текущей известной выдачи.\nВ модельных матрицах числа float32; независимый pctr baseline сохраняет исходную float64 точность.\n\nДополнительный контекст: [проверенные источники 2025–26](03_baseline_research.md), [многомерный EDA](04_multivariate_eda.ipynb).''')
    code("""metrics=pd.read_csv(RESULTS/'metrics.csv')
display(metrics[['model','ndcg','delta','ci95_low','ci95_high','ndcg_contact_searches','macro_recall_1_at10','macro_recall_3_at10','fit_seconds','features','fit_rows','fit_queries']])
print('Validation searches / eligible / contact:',metrics.iloc[0][['all_searches','eligible_searches','contact_searches']].to_dict())
display(Image(filename=str(RESULTS/'ranking_comparison.png')))
display(Image(filename=str(RESULTS/'ranking_paired_ci.png')))""")
    md('''## Ablation без выбора по validation\n\nЗаранее выделены три проверки на LightGBM с теми же fit-строками и параметрами: удалить только семейство BM25 (score, percentile, gap), удалить все текстовые признаки, удалить пять log1p-копий числовых признаков (compact).\nLog1p монотонен на неотрицательных исходных значениях: такой вариант проверяет избыточность представления в конкретной гистограммной реализации, а не утверждает равенство моделей.\nРазница в таблице: **полный LightGBM минус ablation**. Это маргинальная польза семейства при данных остальных признаках, архитектуре и бюджете.\nОна не доказывает превосходство BM25 над любым другим текстовым представлением. SHAP используется для объяснения, признаки после просмотра SHAP не удаляются автоматически.''')
    code("""display(pd.read_csv(RESULTS/'ablations.csv'))
display(metrics[['model','ndcg_open_only_searches','ndcg_contact_searches','hit_3_at10','macro_recall_3_at10','micro_recall_3_at10','improved_queries','worsened_queries']])""")
    md('''## SHAP: одинаковые полные выдачи и два вида важности\n\n128 validation-выдач выбираются равновероятно с seed42; все их кандидаты включены. Отбор не зависит от target.\nДля каждого пакета используется встроенная реализация TreeSHAP, совместимая с native categorical splits; графики строит библиотека SHAP через `Explanation`.\nПроверяется аддитивность: сумма вкладов + base value восстанавливает raw score. Mean |SHAP| отражает изменение raw score по всем строкам;\nвторой график центрирует вклад внутри каждой выдачи и лучше показывает вариативность для порядка. Это не прирост NDCG и не причинный эффект.\nМасштабы raw score у моделей различаются; абсолютные величины между моделями не сравниваются. При коррелирующих pctr/rank и текстовых признаках кредит может распределяться между ними.''')
    code("""importance=pd.read_csv(RESULTS/'shap_importance.csv')
display(pd.read_csv(RESULTS/'shap_timings.csv'))
for name in ['lightgbm','xgboost','catboost']:
    print(name)
    display(importance[importance.model.eq(name)].nlargest(15,'mean_abs_query_centered_shap'))
    display(Image(filename=str(RESULTS/(name+'_shap_bar.png'))))
    display(Image(filename=str(RESULTS/(name+'_shap_within.png'))))""")
    md('''## Как читать результаты\n\nСравнение фиксированных baseline проводится на уже исследованном дне 4 и остаётся разведочным.\nПарный bootstrap использует 2000 ресэмплов **eligible выдач дня4**, одинаковые выдачи в каждой паре. Он не учитывает временной gap до test,\nзависимость между выдачами одного пользователя/item и последующий выбор победителя. Контактный срез содержит существенно меньше выдач.\nНельзя судить о причинном position bias без исходных позиций и рандомизированных логов.\n\nУлучшения требуют следующего хронологического эксперимента: отдельного дня для early stopping/подбора, новых временных окон и заранее заданных ablation.\nЭти baseline не оптимизированы по hyperparameters и не являются окончательным сравнением библиотек. Тестовые метки и test-признаки здесь не использованы.''')
    nb.metadata={'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},'language_info':{'name':'python'}}
    shell=InteractiveShell.instance();count=0
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        count+=1
        with capture_output() as cap:result=shell.run_cell(cell.source,store_history=True)
        err=result.error_before_exec or result.error_in_exec
        assert err is None,str(err)
        cell.execution_count=count;cell.outputs=[]
        for name in ['stdout','stderr']:
            text=getattr(cap,name)
            if text:cell.outputs.append(nbformat.v4.new_output('stream',name=name,text=text))
        for output in cap.outputs:cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
    nbformat.validate(nb);nbformat.write(nb,WORK/'05_ranking_baselines_report.ipynb')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','train','explain','report','all'],default='all')
    args=parser.parse_args()
    for name,fn in [('prepare',prepare),('train',train_models),('explain',explain_models),('report',report)]:
        if args.stage in [name,'all']:fn()

if __name__=='__main__':main()
