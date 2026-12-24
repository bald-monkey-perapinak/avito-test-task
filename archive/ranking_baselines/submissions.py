"""Explicit all-labeled-train refit and sample-aligned test predictions.

Called only through RUN_SUBMISSION cells. Model/configuration selection happens
from saved validation artifacts before any all-train fitting or test scoring.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_baselines as rank
import tune_boosting as boosting

KEY = ['search_id', 'item_id']
ALL_TRAIN = rank.WORK / 'submission_refit'


def select_boosting_model(experiment_directory):
    """Choose among tuned boosters by stored day-4 exact NDCG; deterministic ties."""
    table = pd.read_csv(Path(experiment_directory) / 'metrics.csv')
    table = table[table.model.isin(boosting.NAMES)].copy()
    table = table[np.isfinite(pd.to_numeric(table.ndcg, errors='coerce'))]
    if table.empty:
        raise ValueError('No completed day-4 tuned booster results; run validation before selecting.')
    return table.sort_values(['ndcg', 'model'], ascending=[False, True]).iloc[0]['model']


def prepare_all_train():
    """BM25/category/frequency statistics see only labeled train days0–4.

    Query-relative features use complete candidates separately in train and test.
    The common feature pipeline transforms both partitions with train dictionaries.
    """
    rank.prepare(fit_before_day=5, cache_dir=ALL_TRAIN / 'cache',
                 output_dir=ALL_TRAIN / 'features', include_test=True)


def load_all_train(selected_features):
    info = json.loads((ALL_TRAIN / 'features' / 'feature_manifest.json').read_text(encoding='utf-8'))
    assert info['fit_before_day'] == 5 and info['includes_test'] is True
    frame = pd.read_pickle(ALL_TRAIN / 'cache' / 'features_train.pkl')
    train_mask = frame['_partition'].eq('train')
    test_mask = frame['_partition'].eq('test')
    assert set(frame.loc[train_mask, 'day'].unique()).issubset({0, 1, 2, 3, 4})
    assert frame.loc[train_mask, 'target'].notna().all()
    assert frame.loc[test_mask, 'target'].isna().all()
    assert train_mask.any() and test_mask.any()
    # Freeze selected feature identities; extend only unsupervised vocabularies/statistics.
    missing = set(selected_features) - set(info['features'])
    if missing:
        raise ValueError(f'Final pipeline lacks selected features: {sorted(missing)}')
    positive = frame.groupby('qcode', sort=False).target.transform('sum').gt(0)
    fit = frame.loc[train_mask & positive].copy()
    test = frame.loc[test_mask].copy()
    for data in (fit, test):
        data['group_id'] = pd.factorize(data.search_id, sort=False)[0].astype('int32')
        data.sort_values('group_id', kind='stable', inplace=True)
        data.reset_index(drop=True, inplace=True)
    info['features'] = list(selected_features)
    info['submission_fit'] = 'all labeled train days0–4; no validation/early stopping'
    info['zero_group_policy'] = 'all train rows fit unsupervised dictionaries; zero-action groups excluded from model loss'
    return fit, test, info


def read_keys(path):
    keys = pd.read_csv(path, usecols=KEY, dtype={k: 'string' for k in KEY}, keep_default_na=False)
    if keys.empty or keys[KEY].isna().any().any() or keys[KEY].eq('').any().any():
        raise ValueError(f'Empty identifiers: {path}')
    if keys.duplicated(KEY).any():
        raise ValueError(f'Duplicate candidate pairs: {path}')
    return keys


def align_and_save(test_frame, scores, name, output_directory):
    """Validate complete pair equality with test AND sample, then use sample order."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    template = read_keys(rank.DATA / 'sample_submission.csv')
    test_keys = read_keys(rank.csv_path(rank.DATA, 'test'))
    keys_match = template.merge(test_keys, on=KEY, how='outer', validate='one_to_one', indicator=True)
    if not keys_match['_merge'].eq('both').all():
        raise ValueError('sample_submission candidate pairs differ from test')
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) != len(test_frame) or not np.isfinite(scores).all():
        raise ValueError('Expected one finite score per test candidate')
    predictions = test_frame[KEY].copy()
    predictions['score'] = scores
    if predictions.duplicated(KEY).any():
        raise ValueError('Prediction candidate pairs are duplicated')
    if len(predictions) != len(template):
        raise ValueError('Prediction count differs from sample_submission')
    aligned = template.merge(predictions, on=KEY, how='left', validate='one_to_one', sort=False)
    if aligned.score.isna().any() or not np.isfinite(aligned.score.to_numpy()).all():
        raise ValueError('Predictions do not cover the sample_submission pairs')
    assert list(aligned.columns) == KEY + ['score']
    assert aligned[KEY].equals(template[KEY])
    path = output_directory / f'submission_{name}.csv'
    temporary = path.with_suffix('.csv.tmp')
    aligned.to_csv(temporary, index=False)
    # Validate the serialized artifact before publishing its final filename.
    saved = pd.read_csv(temporary, dtype={k: 'string' for k in KEY}, keep_default_na=False,
                        float_precision='round_trip')
    assert saved[KEY].equals(template[KEY])
    assert list(saved.columns) == KEY + ['score'] and np.isfinite(saved.score.to_numpy()).all()
    temporary.replace(path)
    rank.dump_json(dict(file=path.name, rows=len(aligned), searches=int(aligned.search_id.nunique()),
                        pair_check='exact equality with test and sample; sample row order retained',
                        score_check='one finite numeric score per pair, checked after serialization'),
                   path.with_suffix('.manifest.json'))
    return path


def refit_boosting(experiment_directory, name=None, prepare=True):
    """Refit one selected tuned booster on all train, then write its test CSV.

    If name is None, stored validation chooses the best tuned booster. An explicit
    name can be used to write submissions for every previously validated booster.
    """
    experiment_directory = Path(experiment_directory)
    name = select_boosting_model(experiment_directory) if name is None else name
    if name not in boosting.NAMES:
        raise ValueError(f'Unknown booster: {name}')
    # Read the configuration actually fitted and scored on day4, not a later
    # Optuna best.json that may have changed without revalidation.
    choice = json.loads((experiment_directory / f'{name}_validated_config.json').read_text(encoding='utf-8'))
    validation = pd.read_csv(experiment_directory / 'metrics.csv')
    chosen_row = validation[validation.model.eq(name)]
    if len(chosen_row) != 1 or not np.isfinite(chosen_row.iloc[0].ndcg):
        raise ValueError('A completed day-4 score is required before all-train refit')
    if choice['validation_day'] != 4 or not np.isclose(choice['validation_ndcg'], chosen_row.iloc[0].ndcg):
        raise ValueError('Validated configuration does not match stored day-4 metrics')
    selected = json.loads((experiment_directory / 'final_feature_manifest.json').read_text(encoding='utf-8'))
    if prepare:
        prepare_all_train()
    assert choice['features'] == selected['features']
    fit, test, info = load_all_train(choice['features'])
    out = experiment_directory / 'submission'
    out.mkdir(parents=True, exist_ok=True)
    model = boosting.fit_model(name, choice['params'], fit, info['features'])
    score = boosting.predict(model, name, test, info['features'])
    if name == 'lightgbm':
        model.booster_.save_model(str(out / 'all_train_lightgbm.txt'))
    elif name == 'xgboost':
        model.save_model(out / 'all_train_xgboost.json')
    else:
        model.save_model(str(out / 'all_train_catboost.cbm'))
    rank.dump_json(info, out / f'{name}_all_train_feature_manifest.json')
    rank.dump_json(dict(model=name, params=choice['params'], source='stored validation experiment',
                        validation_ndcg=float(chosen_row.iloc[0].ndcg),
                        selection='day3 hyperparameters; model choice from day4 only; then frozen',
                        final_fit='all labeled train days0–4; no early stopping'), out / f'{name}_selection.json')
    return align_and_save(test, score, name, out)


def refit_neural(prepare=True):
    """Use frozen selected MLP parameters/epochs; rebuild preprocessing on all train."""
    import torch
    import neural_ranking as neural
    choice = json.loads((neural.OUT / 'validated_config.json').read_text(encoding='utf-8'))
    validation = pd.read_csv(neural.OUT / 'metrics.csv')
    chosen_row = validation[validation.model.eq('listnet_mlp')]
    if len(chosen_row) != 1 or not np.isfinite(chosen_row.iloc[0].ndcg):
        raise ValueError('A completed day-4 neural score is required before all-train refit')
    if choice['validation_day'] != 4 or not np.isclose(choice['validation_ndcg'], chosen_row.iloc[0].ndcg):
        raise ValueError('Validated neural configuration does not match day-4 metrics')
    selected = json.loads((neural.OUT / 'final_feature_manifest.json').read_text(encoding='utf-8'))
    if prepare:
        prepare_all_train()
    assert choice['features'] == selected['features']
    fit, test, info = load_all_train(choice['features'])
    model, prep, history = neural.fit_model(fit, info['features'], choice['params'])
    score = neural.predict(model, prep.transform(test))
    out = neural.OUT / 'submission'
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), prep=prep.state(), params=choice['params']),
               out / 'all_train_listnet_mlp.pt')
    pd.DataFrame(history).to_csv(out / 'all_train_history.csv', index=False)
    rank.dump_json(info, out / 'all_train_feature_manifest.json')
    rank.dump_json(dict(model='listnet_mlp', params=choice['params'],
                        validation_ndcg=float(chosen_row.iloc[0].ndcg),
                        selection='day3 hyperparameters; retained after day4 review; frozen epochs/features',
                        final_fit='all labeled train days0–4; preprocessing fit only on train'), out / 'selection.json')
    return align_and_save(test, score, 'listnet_mlp', out)
