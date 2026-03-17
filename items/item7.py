import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Gamma
from statsmodels.genmod.families.links import Log


def fit_glm_model(df):
    """Gamma GLM with log link"""
    print("")
    print("GAMMA GLM MODEL")
    print("=" * 40)

    formula = 'Whole_Weight ~ Length + Diameter + Height'
    glm_model = smf.glm(formula, data=df, family=Gamma(link=Log())).fit()

    print(f"Formula: {formula}")
    print(glm_model.summary())
    return glm_model


def fit_allometric_model(df):
    """
    Allometric Power-Law model Log-Linearized (See Report)
    """
    print("")
    print("ALLOMETRIC POWER-LAW MODEL (log-linearized)")
    print("=" * 40)

    formula = 'Log_Weight ~ Log_Length + Log_Diameter + Log_Height'
    allo_model = smf.ols(formula, data=df).fit()

    print(f"Formula: {formula}")
    print(allo_model.summary())
    return allo_model


def interpret_glm(glm_model):
    """GLM Interpretation"""
    print("")
    print("GLM INTERPRETATION")
    print("=" * 40)

    params = glm_model.params

    for var in ['Length', 'Diameter', 'Height']:
        coef = params[var]
        mult = np.exp(coef * 0.1)
        print(f"For every +0.1 increase in {var}, the Weight increases by a factor of {mult}.")
        print(f"A {(mult-1)*100}% Increase")
        print("")


def interpret_allometric(allo_model):
    """Allometric Interpretation"""
    print("")
    print("ALLOMETRIC INTERPRETATION")
    print("=" * 40)

    params = allo_model.params

    for var in ['Log_Length', 'Log_Diameter', 'Log_Height']:
        name = var.replace('Log_', '')
        beta = params[var]
        print(f"For every 1% increase in {name}, the Weight increases by {beta}%.")
        print("")


def visualize_agreement(glm_model, allo_model, df):
    """Agreement GLM and ALLOMETRIC."""
    print("")
    print("AGREEMENT PLOT")
    print("=" * 40)
    # Fit metrics
    glm_pred = glm_model.predict(df).values
    allo_pred_log = allo_model.predict(df).values
    allo_pred = np.exp(allo_pred_log)

    # Agreement Predictions
    corr = np.corrcoef(glm_pred, allo_pred)[0, 1]
    print(f"Correlation between predictions: r = {corr}")
    print("")

    # Agreement Plot
    plt.figure(figsize=(6, 5))
    plt.scatter(glm_pred, allo_pred, alpha=0.3, s=10)
    lims = [0, max(glm_pred.max(), allo_pred.max())]
    plt.plot(lims, lims, 'r--', label='y = x')
    plt.xlim(lims)
    plt.ylim(lims)
    plt.xlabel('GLM predicted Whole_Weight (g)')
    plt.ylabel('Allometric predicted Whole_Weight (g)')
    plt.title(f'Prediction agreement (r = {corr})')
    plt.legend()
    plt.tight_layout()
    plt.savefig('outputs/item7/figures/item7_agreement.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Figure saved: outputs/item7/figures/item7_agreement.png")


def compare_models(glm_model, allo_model, df):
    """Compare GLM and ALLOMETRIC model."""
    print("")
    print("MODEL COMPARISON TABLE")
    print("=" * 40)

    # Fit metrics
    y_obs = df['Whole_Weight'].values
    glm_pred = glm_model.predict(df).values
    allo_pred_log = allo_model.predict(df).values
    allo_pred = np.exp(allo_pred_log)

    # Calculate metrics
    ss_tot = np.sum((y_obs - y_obs.mean()) ** 2)
    glm_ss_res = np.sum((y_obs - glm_pred) ** 2)
    allo_ss_res = np.sum((y_obs - allo_pred) ** 2)

    comparison = pd.DataFrame({
        'Model': ['GLM (Gamma, log)', 'Allometric (Power-Law)'],
        'R²_log_scale': [None, allo_model.rsquared],
        'R²_original_scale': [1 - glm_ss_res / ss_tot, 1 - allo_ss_res / ss_tot],
        'AIC': [glm_model.aic, allo_model.aic],
        'RMSE_original_scale': [np.sqrt(np.mean((y_obs - glm_pred) ** 2)),
                          np.sqrt(np.mean((y_obs - allo_pred) ** 2))]
    })

    print(comparison.round(4).to_string(index=False))

    comparison.round(4).to_csv('outputs/item7/tables/item7_model_comparison.csv', index=False)
    print("Table saved: outputs/item7/tables/item7_model_comparison.csv")


def compare_params(glm_model, allo_model):
    """Compare GLM and ALLOMETRIC model."""
    print("")
    print("PARAMETER COMPARISON")
    print("=" * 40)

    # Parameter comparison table
    variables = ['Length', 'Diameter', 'Height']
    param_df = pd.DataFrame({
        'Parameter': variables,
        'GLM_beta': [glm_model.params[v] for v in variables],
        'GLM_se':   [glm_model.bse[v] for v in variables],
        'Allometric_beta': [allo_model.params[f'Log_{v}'] for v in variables],
        'Allometric_se':   [allo_model.bse[f'Log_{v}'] for v in variables]
    })
    print(param_df.round(4).to_string(index=False))

    param_df.round(4).to_csv('outputs/item7/tables/item7_parameter_comparison.csv', index=False)
    print("Table saved: outputs/item7/tables/item7_parameter_comparison.csv")


def main(df):
    print("")
    print("ITEM 7: TWO DIFFERENT MODELS")
    print("=" * 40)

    # GLM
    glm_model = fit_glm_model(df)
    interpret_glm(glm_model)

    # ALLOMETRIC LOG LINEAR
    allo_model = fit_allometric_model(df)
    interpret_allometric(allo_model)

    # Compare models
    compare_models(glm_model, allo_model, df)

    # Interaction visualization
    visualize_agreement(glm_model, allo_model, df)

    # Compare Params
    compare_params(glm_model, allo_model)

    print("")
    print("ITEM 7 COMPLETE")
    print("=" * 40)
