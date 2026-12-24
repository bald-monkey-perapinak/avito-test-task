"""Optional chronological Optuna comparison. Importing does not train models.

Days 0–2 fit the inner feature dictionaries and models; day 3 selects parameters.
Days 0–3 then refit all dictionaries and models; day 4 is scored once per model.
"""
from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_baselines as rank

HERE = Path(__file__).resolve().parent
TUNE = rank.WORK / 'optuna_boosting'
INNER_CACHE = TUNE / 'inner_cache'
INNER_OUT = TUNE / 'inner_features'
NAMES = ('lightgbm', 'xgboost', 'catboost')


def configure(output_directory):
    """Use a separate experiment directory for the dedicated LambdaMART notebook."""
    global TUNE, INNER_CACHE, INNER_OUT
    TUNE = Path(output_directory).resolve()
    INNER_CACHE = TUNE / 'inner_cache'
    INNER_OUT = TUNE / 'inner_features'


def prepare_inner():
    """Explicitly builds a separate cache, with no day-3 learned text statistics."""
    rank.prepare(fit_before_day=3, cache_dir=INNER_CACHE, output_dir=INNER_OUT)


def inner_data():
    frame = pd.read_pickle(INNER_CACHE / 'features_train.pkl')
    info = json.loads((INNER_OUT / 'feature_manifest.json').read_text(encoding='utf-8'))
    assert info['fit_before_day'] == 3
    positive = frame.groupby('search_id', sort=False).target.transform('sum').gt(0)
    fit = frame.loc[(frame.day < 3) & positive].copy()
    valid = frame.loc[frame.day == 3].copy()
    del frame
    for data in (fit, valid):
        data['group_id'] = pd.factorize(data.search_id, sort=False)[0].astype('int32')
        data.sort_values('group_id', kind='stable', inplace=True)
        data.reset_index(drop=True, inplace=True)
    assert set(fit.search_id).isdisjoint(valid.search_id)
    return fit, valid, info


def suggest(trial, name):
    common = dict(learning_rate=trial.suggest_float('learning_rate', .02, .15, log=True))
    rounds = trial.suggest_int('rounds', 150, 600, step=50)
    depth = trial.suggest_int('depth', 4, 8)
    regularization = trial.suggest_float('regularization', .1, 30., log=True)
    if name == 'lightgbm':
        return dict(common, objective='lambdarank', metric='None', label_gain=[0, 1, 2, 3],
                    n_estimators=rounds, max_depth=depth,
                    num_leaves=trial.suggest_int('num_leaves', 15, min(127, 2 ** depth - 1)),
                    min_child_samples=trial.suggest_int('min_child_samples', 40, 240, step=40),
                    reg_lambda=regularization, max_bin=127, lambdarank_truncation_level=13,
                    random_state=rank.SEED, n_jobs=rank.THREADS, verbosity=-1,
                    deterministic=True, force_col_wise=True)
    if name == 'xgboost':
        return dict(common, objective='rank:ndcg', ndcg_exp_gain=False, eval_metric='ndcg@10',
                    tree_method='hist', device='cpu', n_estimators=rounds, max_depth=depth,
                    min_child_weight=trial.suggest_float('min_child_weight', 5., 100., log=True),
                    reg_lambda=regularization, max_bin=127, enable_categorical=True,
                    max_cat_to_onehot=8, lambdarank_pair_method='topk',
                    lambdarank_num_pair_per_sample=10, lambdarank_unbiased=False,
                    random_state=rank.SEED, n_jobs=rank.THREADS, verbosity=0)
    return dict(common,
                loss_function='YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=5',
                eval_metric='NDCG:top=10;type=Base;denominator=LogPosition',
                iterations=rounds, depth=depth, l2_leaf_reg=regularization,
                random_seed=rank.SEED, thread_count=rank.THREADS, task_type='CPU',
                allow_writing_files=False, verbose=False, one_hot_max_size=10,
                bootstrap_type='No', max_ctr_complexity=1, border_count=127,
                use_best_model=False)


def fit_model(name, params, fit, features):
    cats = [c for c in rank.CAT if c in features]
    if name == 'lightgbm':
        from lightgbm import LGBMRanker
        model = LGBMRanker(**params)
        model.fit(fit[features], fit.target,
                  group=fit.groupby('group_id', sort=False).size().to_numpy(),
                  categorical_feature=cats)
    elif name == 'xgboost':
        from xgboost import XGBRanker
        model = XGBRanker(**params)
        model.fit(fit[features], fit.target, qid=fit.group_id.to_numpy(), verbose=False)
    else:
        from catboost import CatBoostRanker, Pool
        model = CatBoostRanker(**params)
        model.fit(Pool(rank.cat_frame(fit, features), label=fit.target,
                       group_id=fit.group_id.to_numpy(), cat_features=cats))
    return model


def predict(model, name, frame, features):
    return model.predict(rank.cat_frame(frame, features) if name == 'catboost' else frame[features])


def tune(n_trials=20, timeout_per_model=7200, names=NAMES):
    """20 is a total target per study, including already completed/failed trials.

    No early stopping or pruning: each trial uses the sampled fixed tree budget.
    The same exact external day-3 metric chooses all three model configurations.
    """
    import optuna
    TUNE.mkdir(exist_ok=True)
    fit, valid, info = inner_data()
    metric = rank.ExactMetric(valid)
    # Refuse silently reusing studies after raw data / source / protocol changes.
    raw = rank.csv_path(rank.DATA, 'train')
    protocol = dict(seed=rank.SEED, fit_days=[0, 1, 2], tune_day=3, final_day=4,
                    data_size=raw.stat().st_size, data_mtime_ns=raw.stat().st_mtime_ns,
                    features=info['features'],
                    source_hash=hashlib.sha256(Path(__file__).read_bytes() +
                                               (HERE / 'run_baselines.py').read_bytes()).hexdigest())
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    rank.dump_json(dict(protocol, fingerprint=fingerprint), TUNE / 'protocol.json')
    storage = 'sqlite:///' + (TUNE / 'studies.sqlite3').as_posix()
    for name in names:
        assert name in NAMES
        study = optuna.create_study(direction='maximize', storage=storage,
                                    study_name=f'{name}_{fingerprint}', load_if_exists=True,
                                    sampler=optuna.samplers.TPESampler(seed=rank.SEED),
                                    pruner=optuna.pruners.NopPruner())

        def objective(trial):
            params = suggest(trial, name)
            trial.set_user_attr('model_params', params)
            start = time.perf_counter()
            model = fit_model(name, params, fit, info['features'])
            score = metric.evaluate(predict(model, name, valid, info['features']))[0]['ndcg']
            trial.set_user_attr('fit_and_predict_seconds', time.perf_counter() - start)
            del model
            gc.collect()
            return score

        remaining = max(0, n_trials - len(study.trials))
        if remaining:
            study.optimize(objective, n_trials=remaining, timeout=timeout_per_model, n_jobs=1,
                           gc_after_trial=True)
        best = study.best_trial
        rank.dump_json(dict(study_name=study.study_name, trial=best.number,
                            tuning_ndcg=best.value, params=best.user_attrs['model_params'],
                            protocol_fingerprint=fingerprint), TUNE / f'{name}_best.json')
        study.trials_dataframe().to_csv(TUNE / f'{name}_trials.csv', index=False)


def fit_final(names=NAMES):
    """Call after tuning; fits days 0–3 with frozen parameters, then scores day 4."""
    fit, valid, info = rank.load_data()
    assert info.get('fit_before_day', 4) == 4
    metric = rank.ExactMetric(valid)
    protocol = json.loads((TUNE / 'protocol.json').read_text(encoding='utf-8'))
    baseline = metric.evaluate(valid.pctr_exact.to_numpy())[1]
    metrics = []
    per_query = pd.DataFrame({'search_id': metric.ids, 'pctr': baseline})
    predictions = valid[['search_id', 'item_id', 'target']].copy()
    for name, score in [('pctr', valid.pctr_exact.to_numpy()), ('bm25_only', valid.bm25.to_numpy())]:
        report, values = metric.evaluate(score)
        metrics.append(dict(model=name, **report, **rank.paired_ci(values, baseline), fit_seconds=0.))
        per_query[name] = values
        predictions[name] = score
    for name in names:
        choice = json.loads((TUNE / f'{name}_best.json').read_text(encoding='utf-8'))
        assert choice['protocol_fingerprint'] == protocol['fingerprint'], 'Rerun all tuning studies under the same protocol.'
        start = time.perf_counter()
        model = fit_model(name, choice['params'], fit, info['features'])
        seconds = time.perf_counter() - start
        score = predict(model, name, valid, info['features'])
        report, values = metric.evaluate(score)
        rank.dump_json(dict(choice, features=info['features'], validation_day=4,
                            validation_ndcg=float(report['ndcg'])),
                       TUNE / f'{name}_validated_config.json')
        metrics.append(dict(model=name, **report, **rank.paired_ci(values, baseline),
                            fit_seconds=seconds, tuning_ndcg=choice['tuning_ndcg'],
                            features=len(info['features'])))
        per_query[name] = values
        predictions[name] = score
        if name == 'lightgbm':
            model.booster_.save_model(str(TUNE / f'{name}.txt'))
        elif name == 'xgboost':
            model.save_model(TUNE / f'{name}.json')
        else:
            model.save_model(str(TUNE / f'{name}.cbm'))
        del model
        gc.collect()
    pd.DataFrame(metrics).to_csv(TUNE / 'metrics.csv', index=False)
    per_query.to_csv(TUNE / 'per_query_metrics.csv.gz', index=False, compression='gzip')
    predictions.to_csv(TUNE / 'validation_predictions.csv.gz', index=False, compression='gzip')
    rank.dump_json(info, TUNE / 'final_feature_manifest.json')
    return pd.DataFrame(metrics)


def ablate_final():
    """Prespecified removal experiments; frozen selected LightGBM parameters."""
    fit, valid, info = rank.load_data()
    choice = json.loads((TUNE / 'lightgbm_best.json').read_text(encoding='utf-8'))
    metric = rank.ExactMetric(valid)
    predictions = pd.read_csv(TUNE / 'validation_predictions.csv.gz',
                              dtype={'search_id': 'string', 'item_id': 'string'})
    aligned = valid[['search_id', 'item_id']].merge(predictions, on=['search_id', 'item_id'],
                                                 how='left', validate='one_to_one', sort=False)
    full = metric.evaluate(aligned.lightgbm.to_numpy())[1]
    variants = {
        'no_bm25': [f for f in info['features'] if f not in info['bm25_features']],
        'no_text': [f for f in info['features'] if f not in info['text_features']],
        'compact': [f for f in info['features'] if not f.startswith('log1p_')],
    }
    rows = []
    for label, features in variants.items():
        model = fit_model('lightgbm', choice['params'], fit, features)
        report, values = metric.evaluate(predict(model, 'lightgbm', valid, features))
        rows.append(dict(variant=label, ndcg=report['ndcg'],
                         comparison='full minus removal', **rank.paired_ci(full, values)))
        del model
        gc.collect()
    pd.DataFrame(rows).to_csv(TUNE / 'ablations.csv', index=False)
    return pd.DataFrame(rows)


def explain_final(names=NAMES):
    """Native TreeSHAP for the tuned models; same complete day-4 queries for all."""
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRanker, Pool
    import shap
    import matplotlib.pyplot as plt
    _, valid, _ = rank.load_data()
    info = json.loads((TUNE / 'final_feature_manifest.json').read_text(encoding='utf-8'))
    features = info['features']
    ids = valid.group_id.drop_duplicates().to_numpy()
    chosen = np.random.default_rng(rank.SEED).choice(ids, min(128, len(ids)), replace=False)
    sample = valid.loc[valid.group_id.isin(chosen)].copy()
    sample[['search_id', 'item_id']].to_csv(TUNE / 'shap_sample.csv.gz', index=False)
    table, diagnostics = [], []
    for name in names:
        x = sample[features]
        if name == 'lightgbm':
            model = lgb.Booster(model_file=str(TUNE / f'{name}.txt'))
            contributions = model.predict(x, pred_contrib=True)
            pred = model.predict(x)
        elif name == 'xgboost':
            model = xgb.Booster()
            model.load_model(TUNE / f'{name}.json')
            model.set_param({'nthread': rank.THREADS})
            matrix = xgb.DMatrix(x, enable_categorical=True)
            contributions = model.predict(matrix, pred_contribs=True)
            pred = model.predict(matrix, output_margin=True)
        else:
            model = CatBoostRanker()
            model.load_model(str(TUNE / f'{name}.cbm'))
            pool = Pool(rank.cat_frame(sample, features), cat_features=[c for c in rank.CAT if c in features])
            contributions = model.get_feature_importance(pool, type='ShapValues', thread_count=rank.THREADS)
            pred = model.predict(pool, thread_count=rank.THREADS)
        contributions = np.asarray(contributions)
        phi, bias = contributions[:, :-1], contributions[:, -1]
        residual = float(np.max(np.abs(phi.sum(axis=1) + bias - pred)))
        assert np.allclose(phi.sum(axis=1) + bias, pred, rtol=2e-4, atol=2e-4)
        np.savez_compressed(TUNE / f'{name}_shap_values.npz', phi=phi, base=bias,
                            group_id=sample.group_id.to_numpy())
        centered = pd.DataFrame(phi).groupby(sample.group_id.to_numpy()).transform(lambda a: a - a.mean())
        for feature, raw, within in zip(features, np.abs(phi).mean(0), centered.abs().mean(0)):
            table.append(dict(model=name, feature=feature, mean_abs_shap=float(raw),
                              mean_abs_query_centered_shap=float(within)))
        diagnostics.append(dict(model=name, max_additivity_error=residual,
                                sample_queries=len(chosen), sample_rows=len(sample)))
        explanation = shap.Explanation(values=phi, base_values=bias, feature_names=features)
        shap.plots.bar(explanation, max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(TUNE / f'{name}_shap.png', dpi=140, bbox_inches='tight')
        plt.close('all')
    pd.DataFrame(table).to_csv(TUNE / 'shap_importance.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(TUNE / 'shap_diagnostics.csv', index=False)
    return pd.DataFrame(table)
