"""Compact query-group ListNet MLP with chronological Optuna and SHAP.

No operation is called on import. The notebook controls each expensive stage.
Only structured and BM25-derived features are used, not pretrained text vectors.
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import run_baselines as rank

OUT = rank.WORK / 'neural_results'
DEVICE = torch.device('cpu')


def seed_everything(seed=rank.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(rank.THREADS)
    torch.use_deterministic_algorithms(True)


def prepare_inner():
    rank.prepare(fit_before_day=3, cache_dir=OUT / 'inner_cache', output_dir=OUT / 'inner_features')


def inner_data():
    frame = pd.read_pickle(OUT / 'inner_cache' / 'features_train.pkl')
    info = json.loads((OUT / 'inner_features' / 'feature_manifest.json').read_text(encoding='utf-8'))
    assert info['fit_before_day'] == 3
    positive = frame.groupby('search_id', sort=False).target.transform('sum').gt(0)
    fit, valid = frame.loc[(frame.day < 3) & positive].copy(), frame.loc[frame.day == 3].copy()
    for data in (fit, valid):
        data['group_id'] = pd.factorize(data.search_id, sort=False)[0].astype('int32')
        data.sort_values('group_id', kind='stable', inplace=True)
        data.reset_index(drop=True, inplace=True)
    assert set(fit.search_id).isdisjoint(valid.search_id)
    return fit, valid, info


class Preprocessor:
    """Train-only median/scaling and category vocabulary, with explicit missing flags."""
    def fit(self, frame, features):
        self.features = list(features)
        self.cats = [f for f in features if f in rank.CAT]
        self.nums = [f for f in features if f not in self.cats]
        x = frame[self.nums].to_numpy(dtype=np.float64)
        x[~np.isfinite(x)] = np.nan
        self.median = np.nanmedian(x, axis=0)
        self.median = np.nan_to_num(self.median, nan=0.)
        x = np.where(np.isnan(x), self.median, x)
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.
        self.vocab = {f: {v: i + 1 for i, v in enumerate(sorted(frame[f].astype('string').fillna('__MISSING__').unique()))}
                      for f in self.cats}
        self.names = self.nums + [f + '__missing' for f in self.nums] + self.cats
        self.numeric_width = 2 * len(self.nums)
        self.cardinalities = [len(self.vocab[f]) + 1 for f in self.cats]
        return self

    def transform(self, frame):
        x = frame[self.nums].to_numpy(dtype=np.float64)
        missing = ~np.isfinite(x)
        x = np.where(missing, self.median, x)
        # Clipping is fixed, independent of validation statistics.
        numeric = np.clip((x - self.mean) / self.scale, -20., 20.)
        categories = [frame[f].astype('string').fillna('__MISSING__').map(self.vocab[f]).fillna(0).to_numpy()
                      for f in self.cats]
        parts = [numeric, missing.astype(np.float32)]
        if categories:
            parts.append(np.column_stack(categories))
        return np.column_stack(parts).astype(np.float32)

    def state(self):
        return dict(features=self.features, cats=self.cats, nums=self.nums,
                    median=self.median.tolist(), mean=self.mean.tolist(), scale=self.scale.tolist(),
                    vocab=self.vocab, names=self.names, numeric_width=self.numeric_width,
                    cardinalities=self.cardinalities)

    @classmethod
    def from_state(cls, values):
        obj = cls()
        obj.__dict__.update(values)
        for key in ('median', 'mean', 'scale'):
            setattr(obj, key, np.asarray(getattr(obj, key)))
        return obj


class QueryDataset(Dataset):
    def __init__(self, x, frame):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(frame.target.to_numpy(dtype=np.float32))
        groups = frame.group_id.to_numpy()
        boundaries = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(groups)]
        self.slices = list(zip(boundaries[:-1], boundaries[1:]))

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, index):
        start, end = self.slices[index]
        return self.x[start:end], self.y[start:end]


def collate_queries(batch):
    # Every query retains every candidate; there is no truncation/negative sampling.
    return torch.cat([x for x, _ in batch]), torch.cat([y for _, y in batch]), [len(y) for _, y in batch]


class RankingMLP(nn.Module):
    def __init__(self, numeric_width, cardinalities, hidden=128, dropout=.1, embedding_dim=8):
        super().__init__()
        self.numeric_width = numeric_width
        self.embeddings = nn.ModuleList([nn.Embedding(n, embedding_dim) for n in cardinalities])
        width = numeric_width + embedding_dim * len(cardinalities)
        self.layers = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout),
                                    nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                                    nn.Linear(hidden // 2, 1))

    def forward(self, x):
        parts = [x[:, :self.numeric_width]]
        for i, embedding in enumerate(self.embeddings):
            # SHAP permutation masking swaps valid integer categories from background rows.
            index = x[:, self.numeric_width + i].round().long().clamp(0, embedding.num_embeddings - 1)
            parts.append(embedding(index))
        return self.layers(torch.cat(parts, dim=1)).squeeze(-1)


def listnet_loss(score, target, sizes):
    """One equal-weight cross entropy per eligible query; target mass uses linear 0/1/3 gain."""
    losses = []
    start = 0
    for size in sizes:
        y = target[start:start + size]
        s = score[start:start + size]
        assert bool(y.sum() > 0)
        losses.append(-((y / y.sum()) * torch.log_softmax(s, dim=0)).sum())
        start += size
    return torch.stack(losses).mean()


def predict(model, x, batch_size=8192):
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            values.append(model(torch.as_tensor(x[start:start + batch_size], device=DEVICE)).cpu().numpy())
    return np.concatenate(values)


def fit_model(fit, features, params):
    seed_everything()
    prep = Preprocessor().fit(fit, features)
    data = QueryDataset(prep.transform(fit), fit)
    loader = DataLoader(data, batch_size=params['batch_queries'], shuffle=True, num_workers=0,
                        collate_fn=collate_queries, generator=torch.Generator().manual_seed(rank.SEED))
    model = RankingMLP(prep.numeric_width, prep.cardinalities, params['hidden'],
                       params['dropout'], params['embedding_dim']).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])
    history = []
    for epoch in range(params['epochs']):
        model.train()
        total, count = 0., 0
        for x, y, sizes in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = listnet_loss(model(x), y, sizes)
            assert bool(torch.isfinite(loss))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.)
            optimizer.step()
            total += float(loss.detach()) * len(sizes)
            count += len(sizes)
        history.append(dict(epoch=epoch + 1, train_listnet_loss=total / count))
    return model, prep, history


def tune(n_trials=15, timeout=7200):
    import optuna
    OUT.mkdir(exist_ok=True)
    fit, valid, info = inner_data()
    metric = rank.ExactMetric(valid)
    raw = rank.csv_path(rank.DATA, 'train')
    fingerprint = hashlib.sha256(Path(__file__).read_bytes() +
                                (Path(__file__).parent / 'run_baselines.py').read_bytes() +
                                str((raw.stat().st_size, raw.stat().st_mtime_ns)).encode()).hexdigest()[:16]
    study = optuna.create_study(direction='maximize',
                                storage='sqlite:///' + (OUT / 'study.sqlite3').as_posix(),
                                study_name=f'listnet_mlp_{fingerprint}', load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=rank.SEED),
                                pruner=optuna.pruners.NopPruner())

    def objective(trial):
        params = dict(hidden=trial.suggest_categorical('hidden', [64, 128, 256]),
                      dropout=trial.suggest_float('dropout', 0., .3),
                      embedding_dim=trial.suggest_categorical('embedding_dim', [4, 8, 16]),
                      learning_rate=trial.suggest_float('learning_rate', 1e-4, 3e-3, log=True),
                      weight_decay=trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True),
                      batch_queries=trial.suggest_categorical('batch_queries', [16, 32, 64]),
                      epochs=trial.suggest_int('epochs', 3, 10))
        model, prep, _ = fit_model(fit, info['features'], params)
        score = metric.evaluate(predict(model, prep.transform(valid)))[0]['ndcg']
        del model, prep
        gc.collect()
        return score

    remaining = max(0, n_trials - len(study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining, timeout=timeout, n_jobs=1, gc_after_trial=True)
    rank.dump_json(dict(params=study.best_params, tuning_ndcg=study.best_value,
                        trial=study.best_trial.number, fingerprint=fingerprint,
                        protocol='fit0–2/tune3; refit0–3/final4; exact linear gain NDCG@10'), OUT / 'best.json')
    study.trials_dataframe().to_csv(OUT / 'trials.csv', index=False)
    return study


def fit_final():
    fit, valid, info = rank.load_data()
    assert info.get('fit_before_day', 4) == 4
    choice = json.loads((OUT / 'best.json').read_text(encoding='utf-8'))
    start = time.perf_counter()
    model, prep, history = fit_model(fit, info['features'], choice['params'])
    seconds = time.perf_counter() - start
    torch.save(dict(state_dict=model.state_dict(), prep=prep.state(), params=choice['params']), OUT / 'model.pt')
    pd.DataFrame(history).to_csv(OUT / 'training_history.csv', index=False)
    metric = rank.ExactMetric(valid)
    baseline = metric.evaluate(valid.pctr_exact.to_numpy())[1]
    scores = {'pctr': valid.pctr_exact.to_numpy(), 'bm25_only': valid.bm25.to_numpy(),
              'listnet_mlp': predict(model, prep.transform(valid))}
    rows = []
    per_query = pd.DataFrame({'search_id': metric.ids})
    predictions = valid[['search_id', 'item_id', 'target']].copy()
    for name, score in scores.items():
        report, values = metric.evaluate(score)
        rows.append(dict(model=name, **report, **rank.paired_ci(values, baseline),
                         fit_seconds=seconds if name == 'listnet_mlp' else 0.))
        per_query[name] = values
        predictions[name] = score
    pd.DataFrame(rows).to_csv(OUT / 'metrics.csv', index=False)
    per_query.to_csv(OUT / 'per_query_metrics.csv.gz', index=False, compression='gzip')
    predictions.to_csv(OUT / 'validation_predictions.csv.gz', index=False, compression='gzip')
    rank.dump_json(info, OUT / 'final_feature_manifest.json')
    rank.dump_json(dict(choice, features=info['features'], validation_day=4,
                        validation_ndcg=float(next(row['ndcg'] for row in rows if row['model'] == 'listnet_mlp'))),
                   OUT / 'validated_config.json')
    return pd.DataFrame(rows)


def load_final():
    # Load only your own locally generated checkpoint. weights_only=True excludes arbitrary objects.
    checkpoint = torch.load(OUT / 'model.pt', map_location=DEVICE, weights_only=True)
    prep = Preprocessor.from_state(checkpoint['prep'])
    params = checkpoint['params']
    model = RankingMLP(prep.numeric_width, prep.cardinalities, params['hidden'],
                       params['dropout'], params['embedding_dim']).to(DEVICE)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, prep


def ablate_final():
    """Prespecified refits with frozen Optuna settings, reported without selecting on day 4."""
    fit, valid, info = rank.load_data()
    choice = json.loads((OUT / 'best.json').read_text(encoding='utf-8'))
    model, prep = load_final()
    metric = rank.ExactMetric(valid)
    full = metric.evaluate(predict(model, prep.transform(valid)))[1]
    del model, prep
    variants = {'no_bm25': [f for f in info['features'] if f not in info['bm25_features']],
                'no_text': [f for f in info['features'] if f not in info['text_features']],
                'no_history': [f for f in info['features'] if not (f.startswith('user_') or
                                  'user_price' in f or f == 'price_vs_user_logcat_median_7d' or f == 'item_repeat')]}
    rows = []
    for name, features in variants.items():
        model, prep, _ = fit_model(fit, features, choice['params'])
        report, values = metric.evaluate(predict(model, prep.transform(valid)))
        rows.append(dict(variant=name, ndcg=report['ndcg'], comparison='full minus removal',
                         **rank.paired_ci(full, values)))
        del model, prep
        gc.collect()
    pd.DataFrame(rows).to_csv(OUT / 'ablations.csv', index=False)
    return pd.DataFrame(rows)


def explain_final(n_queries=8, background_rows=64, permutations=3):
    """Permutation SHAP in transformed numeric/missing/category input coordinates.

    The masker preserves observed integer categorical values. The background uses
    only fit rows; all candidates of selected validation groups are explained.
    These are marginal feature interventions, not a causal or conditional analysis.
    """
    import shap
    import matplotlib.pyplot as plt
    fit, valid, _ = rank.load_data()
    model, prep = load_final()
    rng = np.random.default_rng(rank.SEED)
    ids = valid.group_id.drop_duplicates().to_numpy()
    chosen = rng.choice(ids, min(n_queries, len(ids)), replace=False)
    sample = valid.loc[valid.group_id.isin(chosen)].copy()
    indices = rng.choice(len(fit), min(background_rows, len(fit)), replace=False)
    background = prep.transform(fit.iloc[indices])
    x = prep.transform(sample)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.PermutationExplainer(lambda a: predict(model, np.asarray(a, dtype=np.float32)),
                                        masker, feature_names=prep.names, seed=rank.SEED)
    explanation = explainer(x, max_evals=permutations * (2 * x.shape[1] + 1), batch_size=256)
    phi = np.asarray(explanation.values)
    pred = predict(model, x)
    residual = float(np.max(np.abs(phi.sum(axis=1) + explanation.base_values - pred)))
    assert np.allclose(phi.sum(axis=1) + explanation.base_values, pred, rtol=2e-4, atol=2e-4)
    centered = pd.DataFrame(phi).groupby(sample.group_id.to_numpy()).transform(lambda a: a - a.mean())
    table = pd.DataFrame({'feature': prep.names, 'mean_abs_shap': np.abs(phi).mean(0),
                          'mean_abs_query_centered_shap': centered.abs().mean(0).to_numpy()})
    table.to_csv(OUT / 'shap_importance.csv', index=False)
    np.savez_compressed(OUT / 'shap_values.npz', phi=phi, base=explanation.base_values,
                        group_id=sample.group_id.to_numpy())
    sample[['search_id', 'item_id']].to_csv(OUT / 'shap_sample.csv.gz', index=False, compression='gzip')
    rank.dump_json(dict(method='PermutationSHAP', max_additivity_error=residual,
                        permutations=permutations, sample_queries=len(chosen), sample_rows=len(sample),
                        background_rows=len(background)), OUT / 'shap_diagnostics.json')
    shap.plots.bar(explanation, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(OUT / 'shap_bar.png', dpi=140, bbox_inches='tight')
    plt.close('all')
    best = table.nlargest(20, 'mean_abs_query_centered_shap').sort_values('mean_abs_query_centered_shap')
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(best.feature, best.mean_abs_query_centered_shap)
    ax.set_xlabel('mean |SHAP − mean SHAP within search|')
    fig.tight_layout()
    fig.savefig(OUT / 'shap_within.png', dpi=140, bbox_inches='tight')
    plt.close(fig)
    return table


def compare_saved():
    """Use only already written outputs; this function never fits a competitor."""
    paths = [('neural', OUT / 'metrics.csv'),
             ('fixed_boosting', rank.OUT / 'metrics.csv'),
             ('optuna_boosting', OUT.parent / 'optuna_boosting' / 'metrics.csv'),
             ('lambdamart', OUT.parent / 'lambdamart' / 'metrics.csv')]
    tables = [pd.read_csv(path).assign(experiment=name) for name, path in paths if path.exists()]
    if not tables:
        raise FileNotFoundError('Run the explicit final fitting stages to obtain metrics first.')
    return pd.concat(tables, ignore_index=True)
