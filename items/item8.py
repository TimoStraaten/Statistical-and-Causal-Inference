import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold

def fit_models(df):
    """Fit Models for """
    print("")
    print("FITTING 3 DIFFERENT MODELS")
    print("=" * 40)

    # Different Models to Fit
    models = {
        'Linear': 'Rings ~ Shell_Weight + Length + Diameter + Height + C(Sex)',
        'Quadratic': 'Rings ~ Shell_Weight + I(Shell_Weight**2) + Length + Diameter + Height + C(Sex)',
        'Interaction': 'Rings ~ Shell_Weight * C(Sex) + Length + Diameter + Height'
    }

    # Store partial Results already from the models
    results = {}
    for name, formula in models.items():
        model = smf.ols(formula, data=df).fit()
        results[name] = {
            'model': model,
            'r2': model.rsquared,
            'r2_adj': model.rsquared_adj,
            'aic': model.aic
        }
        print(f"{name} Model")
        print(formula)
        print(model.summary())
    return results


def cross_validation(results, df, n_folds=5):
    """Cross Validation for Performance"""
    print("")
    print("5-FOLD CROSS-VALIDATION")
    print("=" * 40)

    # Initialize the KFOLD CV and RMSE results dictionary
    kf = KFold(n_folds, shuffle=True, random_state=1)
    rmse_dict = {}

    # For models that we want to store results for
    for name, res in results.items():
        formula = res['model'].model.formula
        rmse_list = []

        # Make the KFOLD Train and Test Splits and calculate the models RMSE
        for train_idx, test_idx in kf.split(df):
            train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
            model = smf.ols(formula, data=train_df).fit()
            pred = model.predict(test_df)
            rmse = np.sqrt(np.mean((test_df['Rings'] - pred)**2))
            rmse_list.append(rmse)
        
        rmse_dict[name] = np.mean(rmse_list)
        print(f"{name}: Cross-Validation RMSE = {rmse_dict[name]} ± {np.std(rmse_list)}")
    return rmse_dict


def compare_models(results, rmse_dict):
    """Compare Different Models"""
    print("")
    print("MODEL COMPARISON TABLE")
    print("=" * 40)
    
    comparison = pd.DataFrame({
        'Model': list(results.keys()),
        'R²': [res['r2'] for res in results.values()],
        'Adj_R²': [res['r2_adj'] for res in results.values()],
        'AIC': [res['aic'] for res in results.values()],
        'CV_RMSE': [rmse_dict[name] for name in results.keys()],
        'Params': [res['model'].df_model for res in results.values()],
    })
    
    print(comparison.round(4).to_string(index=False))
    comparison.round(4).to_csv('outputs/item8/tables/item8_model_comparison.csv', index=False)
    print("Table saved: outputs/item8/tables/item8_model_comparison.csv")


def main(df):
    print("")
    print("ITEM 8: MODEL COMPARISON")
    print("=" * 40)

    results = fit_models(df)
    rmse_dict = cross_validation(results, df)
    compare_models(results, rmse_dict)

    print("")
    print("ITEM 8 COMPLETE")
    print("=" * 40)