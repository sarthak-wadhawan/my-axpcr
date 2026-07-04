#PCR score is calculated from index-scaled values, higher values indicate better results

def warn(*args, **kwargs):
    pass
import warnings
warnings.warn = warn

import argparse
import os
import time
import pickle

import pandas as pd
import numpy as np
from seedpy import fixedseed

from sklearn.dummy import DummyRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, max_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import LinearSVR, SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GroupKFold
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer

from strep.index_and_rate import rate_database, load_database, index_to_value, calculate_single_compound_rating
from strep.util import load_meta, prop_dict_to_val

from data_lookup_info import LOOKUP
from data_loader import convert_tsf_to_dataframe as load_data
from data_loader import subsampled_to_orig, TIMEDELTA_MAP, FREQUENCY_MAP
from run_log_processing import RES_DIR

DS_SEL = 'hospital_dataset'
MOD_SEL = 'feedforward'
COL_SEL = 'MASE'

#FREQUENCY_MAP maps frequency codes (h,d) to their string form ("hourly", "daily", etc.)
# TIMEDELTA_MAP maps those frequency codes to datetime.timedelta objects (e.g., timedelta(hours=1))

FREQ_TO_SECS = {v: TIMEDELTA_MAP[k].total_seconds() 
                for k, v in FREQUENCY_MAP.items()}

class FreqTransformer(BaseEstimator, TransformerMixin):
    #sklearn pipeline
    def fit(self, X, y=None):
        return self
#converting frequency to seconds using  freqtosecs dictionary
    def transform(self, X, y=None):
        return X.applymap(lambda val: FREQ_TO_SECS[val])

SCORING = {
    'MAE': mean_absolute_error,
    'MaxE': max_error
}
CV_SCORER = 'test_MAE'

# Lists meta-features to encode
FEATURES_ENCODING = {
    'contain_missing_values':   'cat',
    'contain_equal_length':     'cat',
    'freq':                     'frq',
    'forecast_horizon':         'num',
    'num_ts':                   'num',
    'avg_ts_len':               'num',
    'avg_ts_mean':              'num',
    'avg_ts_min':               'num',
    'avg_ts_max':               'num'
}

#for model selection
REGRESSORS = {
    # 'Global Mean':              (DummyRegressor, {}),
    'Linear Regression':        (LinearRegression, {}),
    'Ridge A1':                 (Ridge, {'alpha': 1.0}),
    'Ridge A0.1':               (Ridge, {'alpha': 0.1}),
    'Ridge A00.1':              (Ridge, {'alpha': 0.01}),
    'Lasso A1':                 (Lasso, {'alpha': 1.0}),
    'Lasso A0.1':               (Lasso, {'alpha': 0.1}),
    'Lasso A0.01':              (Lasso, {'alpha': 0.01}),
    'ElasticNet A1':            (ElasticNet, {'alpha': 1.0}),
    'ElasticNet A0.1':          (ElasticNet, {'alpha': 0.1}),
    'ElasticNet A0.01':         (ElasticNet, {'alpha': 0.01}),
    'LinearSVR C1':             (LinearSVR, {}),
    'LinearSVR C10':            (LinearSVR, {'C': 10.0}),
    'LinearSVR C100':           (LinearSVR, {'C': 100.0}),
    'SVR rbf':                  (SVR, {}),
    'SVR poly':                 (SVR, {'kernel': 'poly'}),
    'SVR sigmoid':              (SVR, {'kernel': 'sigmoid'}),
    'DecisionTree':             (DecisionTreeRegressor, {'max_depth': 5}),
    'FriedmanTree':             (DecisionTreeRegressor, {'max_depth': 5, 'criterion': 'friedman_mse'})
    # 'PoissonTree':              (DecisionTreeRegressor, {'max_depth': 5, 'criterion': 'poisson'})
}

# helper fns
# core fn: cross-validation + training regressors + saving predictions
#trains a regression model using cross-validation, applies preprocessing, and evaluates prediction errors 
#handles categorical, numeric, and frequency data
def evaluate_regressor(regr, X, y, cv_splitted, seed, scale, output=None):
    results = pd.DataFrame(index=X.index, columns=['train_pred', 'test_pred', 'train_err', 'test_err'])
    
    # Picks the regressor and injects a random seed
    # Instantiates the model with clsf = model_cls(**params)
    # clsf is a pipeline with preprocessor and regressor,
    # we're selecting a regressor class and params here
    model_cls, params = REGRESSORS[regr]
    if model_cls not in [DummyRegressor, LinearRegression, SVR]:
        params['random_state'] = seed
    clsf = model_cls(**params) #model_cls(para1,2,3....)
    drop = 'first' if hasattr(clsf, 'fit_intercept') else None
    
    #preprocessor based on feature type
    preprocessor = ColumnTransformer(transformers=[
        ('cat', Pipeline(steps=[ ('onehot', OneHotEncoder(drop=drop)) ]), [k for k, v in FEATURES_ENCODING.items() if v=='cat']),
        ('num', Pipeline(steps=[ ('scaler', StandardScaler()) ]), [k for k, v in FEATURES_ENCODING.items() if v=='num']),
        ('frq', Pipeline(steps=[ ('freq_trans', FreqTransformer()), ('scaler', StandardScaler()) ]), ['freq'])
    ])
    # fit and predict for each split, train & Evaluate with Cross-Validation
    for split_idx, (train_idx, test_idx) in enumerate(cv_splitted):
        X_train, X_test, y_train, y_test = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
        #builds a pipeline here. preprocessor + regressor
        model = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', clsf)])
        model.fit(X_train, y_train)
       #stores predictions
        results.loc[X.iloc[train_idx].index,f'train_pred{split_idx}'] = model.predict(X_train)
        results.loc[X.iloc[test_idx].index,'test_pred'] = model.predict(X_test)
       
        #saves model if u specify a path file
        if output is not None:
            with open(output.format(split_idx), 'wb') as outfile:
                pickle.dump(model, outfile)

    #Averaging predictions across all CV splits for training.
    results['train_pred'] = results[[c_ for c_ in results.columns if 'train_pred' in c_]].mean(axis=1)

    # Removes the individual train_pred0, train_pred1, ... columns.
    results = results.drop([f'train_pred{split}' for split in range(len(cv_splitted))], axis=1)

    #converts index predictions back to real metric values so that they can be evaluated
    #denormalize: index to val does that
    if scale == 'index': 
        results['train_pred'] = index_to_value(results['train_pred'], y, higher_better=True)
        results['test_pred'] = index_to_value(results['test_pred'], y, higher_better=True)
  
  
    if scale == 'index': 
        #clips index predictions to [0,1]
        results['train_pred'] = results['train_pred'].clip(lower=0, upper=1)
        results['test_pred'] = results['test_pred'].clip(lower=0, upper=1)
    #computes errors
    results['train_err'], results['test_err'] = results['train_pred'] - y, results['test_pred'] - y
    return results

# Converts index predictions back to real metric values because many models operate on normalized scores, but you want to interpret results in original units like error %, MASE, etc.
# results (0-1), ref_vals (used for normalization: min, max, median)
def recalculate_original_values(results, ref_vals, value_db, col, col_meta):
    # determines if a higher score is better (like accuracy), or lower is better (like MASE).
    higher_better = 'maximize' in col_meta and col_meta['maximize']
    
    recalc_results = pd.DataFrame(index=results.index)
    
    #Converts normalized predictions back to original scale
    recalc_results['train_pred'] = index_to_value(results['train_pred'], ref_vals, higher_better)
    recalc_results['test_pred'] = index_to_value(results['test_pred'], ref_vals, higher_better)
    
    #Computes new errors in original scale:
    recalc_results['train_err'] = value_db.loc[results.index,col] - recalc_results['train_pred']
    recalc_results['test_err'] = value_db.loc[results.index,col] - recalc_results['test_pred']
    return recalc_results


#summary of errors
# for c in row.columns if... : Selects only error columns like 'mase_train_err', 'mase_test_err'.
def error_info_as_string(row, col):
    return ' - '.join([f'{c.replace(f"{col}_", "")}: {row[c].abs().mean():10.6f} +- {row[c].abs().std():10.2f}' for c in row.columns if 'err' in c])

#if not cached, computes meta-features from raw .tsf files
def load_meta_features(datasets, datadir):
    meta_database_path = "results/meta_features.csv"
    
    #exists
    if not os.path.isfile(meta_database_path):
        all_metafeatures, ds_index = [], []
        
        for ds in datasets:
            ds_name = subsampled_to_orig(ds)
            #removes _
            subsample_str = ds.replace(ds_name, '').replace('_', '')            
            #sets seed
            ds_seed = -1 if len(subsample_str) == 0 else int(subsample_str)
            
            #loads raw tsf data
            full_path = os.path.join(datadir, ds_name + '.tsf')
            hc = LOOKUP[ds_name][1] if len(LOOKUP[ds_name]) > 1 else None
            ts_data, freq, seasonality, fh, miss_values, equal_len = load_data(full_path, ds_sample_seed=ds_seed, ext_fc_horizon=hc)
            
            #extracts features, saves them to csv, loads if exists
            features = {
                'num_ts': ts_data.shape[0],
                'avg_ts_len': ts_data['series_value'].map(lambda ts: len(ts)).mean(),
                'std_ts_len': ts_data['series_value'].map(lambda ts: len(ts)).std(),
                'avg_ts_mean': ts_data['series_value'].map(lambda ts: np.mean(ts)).mean(),
                'min_ts_mean': ts_data['series_value'].map(lambda ts: np.mean(ts)).min(),
                'max_ts_mean': ts_data['series_value'].map(lambda ts: np.mean(ts)).max(),
                'avg_ts_min': ts_data['series_value'].map(lambda ts: np.min(ts)).mean(),
                'min_ts_min': ts_data['series_value'].map(lambda ts: np.min(ts)).min(),
                'avg_ts_max': ts_data['series_value'].map(lambda ts: np.max(ts)).mean(),
                'max_ts_max': ts_data['series_value'].map(lambda ts: np.max(ts)).max(),
                'seasonality': seasonality,
                'freq': freq,
                'forecast_horizon': fh,
                'contain_missing_values': miss_values,
                'contain_equal_length': equal_len
            }
            all_metafeatures.append( pd.Series(features) )
            ds_index.append(ds)
        pd.DataFrame(all_metafeatures, index=ds_index).to_csv(meta_database_path)
    return pd.read_csv(meta_database_path).set_index('Unnamed: 0').fillna(0)


if __name__ == '__main__':
    #parse cli args
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="Seed to use")
    parser.add_argument('--datadir', default='/data/d1/xpcr/data')
    parser.add_argument('--db', default='results/logs.pkl')
    args = parser.parse_args()

# Loads the ml or similar config via load_meta()
# Extracts weights for each column (metric) to be used later in ranking/aggregation


    meta = load_meta()
    weights = {col: val['weight'] for col, val in meta['properties'].items()}
    
    # Rate database - core indexing functionality
    database = load_database(args.db)
    database['dataset_orig'] = database['dataset'].map(subsampled_to_orig)
    numeric = database.select_dtypes('number')
    numeric[np.isinf(numeric)] = np.nan
   
#preprocess , 
# Finds all numeric columns
# Replaces infinite values with NaNs
# Applies KNN imputation to fill missing values using neighbors
# Asserts that all numeric fields are now valid 

    imputer = KNNImputer(n_neighbors=5, weights="uniform")
    database.loc[:,numeric.columns] = imputer.fit_transform(numeric)
    assert not np.any(np.isnan(database.select_dtypes('number')))

    # rng = np.random.RandomState(args.seed if hasattr(args, 'seed') else 42)
    # database['random_0_1'] = rng.randint(database.shape[0])

#rate db, rank, value(performance value)
    rated_db = rate_database(database, meta, indexmode='best')[0]
    # Split into index and value representations
    index_db, value_db = prop_dict_to_val(rated_db, 'index'), prop_dict_to_val(rated_db, 'value')
    
#   Loads precomputed meta-features for each dataset (like number of time series, mean values, seasonality, etc.)
#   meta_ft_cols stores the column names of these features
    meta_features = load_meta_features(pd.unique(index_db['dataset']), args.datadir)
    meta_ft_cols = list(meta_features.columns)

    best_regr = {}
   
    #Uses a context manager to fix randomness.
    with fixedseed(np, seed=args.seed):
        
        all_results = {'index': pd.DataFrame(index=database.index), 'value': pd.DataFrame(index=database.index), 'recalc_value': pd.DataFrame(index=database.index)}
        compound_direct = pd.DataFrame(index=database.index)
        
        #compund index calc
        # already collect reference values (only done once, for faster recalculation)
        for (d, t, e), sub_db in index_db.groupby(['dataset', 'task', 'environment']):
            for col in meta['properties'].keys():
                
                # For each dataset/task/env combo, store the reference value (max index = best performance).
                # Used for recalculating real scores from predicted rankings
                ref_idx = sub_db[col].idxmax() # Store reference value (best performer) for denormalization
                index_db.loc[(index_db['dataset'] == d) & (index_db['task'] == t) & (index_db['environment'] == e),f'{col}_ref_val'] = value_db.loc[ref_idx,col]
        split_index = {'index': np.zeros((index_db.shape[0], 1)), 'value': np.zeros((index_db.shape[0], 1))}
        #crating the dframe. grouping d,t,e


        for db, scale in zip([index_db, value_db], ['index', 'value']):
            # store meta feature in respective dataframe
            for ds, sub_db in db.groupby('dataset'):
                if ds in meta_features.index:
                    # add meta features to each subset
                    db.loc[sub_db.index,meta_features.columns] = meta_features[meta_features.index == ds].values
            
            # train meta-learners for each individual algorithm
            for algo, algo_db in db.groupby('model'):
                #For each:
                # scale (index, value)
                # algorithm
                # metric (e.g., accuracy, recall)
                # it prepares grouped cross-validation:

                group_info = LabelEncoder().fit_transform(algo_db['dataset_orig'])
                cv_splits = list(GroupKFold(n_splits=5).split(np.zeros((group_info.size, 1)), None, group_info))
                #Splits by original dataset to avoid leakage across folds.
                algo_split_index = np.zeros((algo_db.shape[0], 1))
                
                #Splits by original dataset to avoid leakage across folds
                for split_idx, (_, test_idx) in enumerate(cv_splits):
                    algo_split_index[test_idx] = split_idx
                split_index[scale][algo_db.index] = algo_split_index
                

                # first cv train split used for finding optimal model choice
                opt_find_db = algo_db.iloc[cv_splits[0][0]]
                #names as int
                opt_find_db_groups = LabelEncoder().fit_transform(opt_find_db['dataset_orig'])
                #cv splits
                opt_find_cv_splits = list(GroupKFold(n_splits=5).split(np.zeros((opt_find_db_groups.size, 1)), None, opt_find_db_groups))
                print(f'\n\n\n\n:::::::::::::::: META LEARN FOR {algo} with {scale}\n')
                
                for col, col_meta in meta['properties'].items():
                    # 1. find optimal model choice on subset of the data (first cv train split)
                    regr_results = {}
                    for regr in REGRESSORS.keys():
                        #trains and selects the regressor with the lowest error
                        # def evaluate_regressor(regr, X, y, cv_splitted, seed, scale, output=None):

                        res = evaluate_regressor(regr, opt_find_db[meta_ft_cols], opt_find_db[col], opt_find_cv_splits, args.seed, scale)
                        #train test pred + err at this point
                        if scale == 'index': # make the selection based on MAE of REAL measurements
                            # def recalculate_original_values(results, ref_vals, value_db, col, col_meta):
                            res = recalculate_original_values(res, opt_find_db[f'{col}_ref_val'], value_db, col, col_meta)
                        regr_results[regr] = res
                    
                    sorted_results = list(sorted([(res['test_err'].abs().mean(), regr) for regr, res in regr_results.items()]))
                    best_model = sorted_results[0][1]
                    if best_model not in best_regr:
                        best_regr[best_model] = 0
                    best_regr[best_model] += 1


                    # TODO also store sorted_models.index[0] (best model name?)
                    #
                    # 2. train and evaluate best model on full data!
#                     col here is the current meta-property being predicted (e.g., "RMSE" or "MAE").
# Prefixes each metric column with the property name so it’s clear which metric the evaluation belongs to.
# Example: If col = 'RMSE' and best_model_results has columns ['rmse', 'mae'], the result will have ['RMSE_rmse', 'RMSE_mae'].
                    
                    output = os.path.join(RES_DIR, f'{col}_models', 'model{}.pkl') if (algo == MOD_SEL) and (col == COL_SEL) and (scale=='index') else None #
                   
                    best_model_results = evaluate_regressor(best_model, algo_db[meta_ft_cols], algo_db[col], cv_splits, args.seed, scale, output)
                    best_results_renamed = best_model_results.rename(lambda c_ : f'{col}_{c_}', axis=1)
                    all_results[scale].loc[algo_db.index,best_results_renamed.columns] = best_results_renamed
                    
                    #recalc(back 2 real scorez)

                    if scale == 'index': # recalculate index predictions to real value predictions
                        recalc = recalculate_original_values(best_model_results, algo_db[f'{col}_ref_val'], value_db, col, col_meta).rename(lambda c_ : f'{col}_{c_}', axis=1)
                        all_results['recalc_value'].loc[algo_db.index,recalc.columns] = recalc
                   
                    err_data = recalc if scale == 'index' else best_results_renamed # if value was used, do this
                    print(f'{col:<18} - {str(algo_db[meta_ft_cols].shape):<10} - Best Model: {best_model:<17} - {error_info_as_string(err_data, col)}')

                # also directly try to estimate the compound index
                if scale == 'index':
                    # print("sarthak, comp index",opt_find_db['compound_index'].head()) 
                    # print("sarthak, shape opt_find-db",opt_find_db.shape)
                    # print("sarthak, shape algo_db",algo_db.shape())       
                    #               def evaluate_regressor(regr, X, y, cv_splitted, seed, scale, output=None):          
                    regr_results = {regr: evaluate_regressor(regr, opt_find_db[meta_ft_cols], opt_find_db['compound_index'], opt_find_cv_splits, args.seed, scale)}
                    sorted_results = list(sorted([(res['test_err'].abs().mean(), regr) for regr, res in regr_results.items()]))
                    best_model = sorted_results[0][1]
                    best_model_results = evaluate_regressor(best_model, algo_db[meta_ft_cols], algo_db[col], cv_splits, args.seed, scale).rename(lambda c_ : f'compound_index_direct_{c_}', axis=1)
                    compound_direct.loc[algo_db.index,best_model_results.columns] = best_model_results
        # recalculate the compound index score
        index_pred = pd.DataFrame(index=db.index)
        
        for split in ['_train_pred', '_test_pred']:
            # retrieve the index predictions for all property columns
            results = all_results['index'][[col for col in all_results['index'].columns if split in col]].rename(lambda c: c.replace(split, ''), axis=1)
            
            #Uses predicted values from all metrics to compute compound index.
            # Subtracts from real compound index to get error.
            index_pred[f'compound_index{split}'] = [calculate_single_compound_rating(vals, custom_weights=weights) for _, vals in results.iterrows()]
            index_pred[f'compound_index{split.replace("_pred", "_err")}'] = db['compound_index'] - index_pred[f'compound_index{split}'] # creates a new col err from pred
        print(f'{"compound":<18} - {str(db[meta_ft_cols].shape):<10} -                            - {error_info_as_string(index_pred, "compound_index")}')
        
        all_results['index'].loc[:,index_pred.columns] = index_pred
        all_results['index'].loc[:,compound_direct.columns] = compound_direct

        final_results = pd.concat(all_results.values(), keys=all_results.keys(), axis=1)
        final_results['split_index'] = split_index['index']
        final_results['split_index_value'] = split_index['value']
        final_results = pd.concat([final_results, database], axis=1)
        final_results.to_pickle(args.db.replace('.pkl', '_meta.pkl'))

    # print(best_regr)
    # print("added by sarthak value db:",value_db)
    # print("added by sarthak index db:",index_db)
    # print("added by sarthak index pred:",index_pred)
    # print("added by sarthak compound direct:",compound_direct)
    # print("added by sarthak final results:",final_results)
    # print("metric a:", )
    # print("added by sarthak index pred:",index_pred)
    # print("added by sarthak compound direct:",compound_direct)
    # print("added by sarthak final results:",final_results)
    
    
    




# 1. Parse command-line arguments
#      • --seed: random seed for reproducibility
#      • --datadir: where raw .tsf files live
#      • --db: path to pickled experiment logs

# 2. Load meta-configuration and weights
#      • meta = load_meta()        # metric properties & “higher is better” flags
#      • weights = { … }           # used for compound index aggregation

# 3. Load and clean experiment database
#      • database = load_database(args.db)
#      • map subsampled → original names
#      • replace infs with NaNs, impute via KNN

# 4. Rate each algorithm’s performance
#      • rated_db = rate_database(…, indexmode='best')
#      • index_db, value_db = prop_dict_to_val(…)

# 5. Compute (or load cached) dataset meta-features
#      • meta_features = load_meta_features(...)
#      • one row per dataset, summarizing ts length, mean, freq, seasonality, etc.

# 6. Initialize result holders
#      • all_results = { 'index': df, 'value': df, 'recalc_value': df }
#      • compound_direct = df
#      • best_regr = {}             # count of how often each regressor wins

# 7. Collect reference values for each (dataset, task, env)
#      • use highest index (==1.0) as “ref_val” for later back-conversion

# 8. For each scale in [index, value]:
#      8.1 Enrich index_db/value_db with meta_features
#      8.2 For each forecasting algorithm:
#         • build GroupKFold splits by dataset_orig
#         • store split_index for tracking
#         • use first fold’s train set to **select** best regressor:
#             – call evaluate_regressor() on each candidate
#             – if scale=='index', back-convert via recalculate_original_values()
#             – choose regressor with lowest mean |test_err|
#         • retrain that best regressor on **all** data (all splits):
#             – call evaluate_regressor(best, …, output=…) to save models
#             – rename columns to prefix with `<metric>_`
#             – store in all_results[scale]
#             – if scale=='index', also store real-value recalc into all_results['recalc_value']
#         • print mean±std error via error_info_as_string()

#      8.3 If scale=='index', also train a direct regressor for compound_index

# 9. Recalculate compound_index predictions
#      • aggregate all per-metric index_preds via calculate_single_compound_rating()
#      • compute compound_index_err

#10. Assemble and save final results
#      • final_results = concat(all_results['index','value','recalc_value'])
#      • add split indices + original database columns
#      • to_pickle as '<logs>_meta.pkl'

#11. Print summary of which regressors won most often:
#      • e.g. {'Ridge A0.1': 12, 'SVR rbf': 8, ...}


#ssh user@192.168.122.215
#create new folderw