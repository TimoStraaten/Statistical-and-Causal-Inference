import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


def fit_baseline_model(df):
    """Baseline model without transformation and interaction."""
    print("")
    print("Baseline model")
    print("=" * 40)

    formula = 'Rings ~ Shell_Weight + Length + Diameter + Height + C(Sex)'
    model = smf.ols(formula, data=df).fit()

    print(f"Formula: {formula}")
    print(model.summary())
    return model


def fit_final_model(df):
    """Final model with log transformation and interaction."""
    print("")
    print("Final model (Log + Interaction)")
    print("=" * 40)

    formula = 'Log_Rings ~ Shell_Weight * C(Sex) + Length + Diameter + Height'
    model = smf.ols(formula, data=df).fit()

    print(f"Formula: {formula}")
    print(model.summary())
    return model


def visualize_interaction(model, df):
    """Interaction Sex and Shell_Weight on Log Scale."""
    print("")
    print("INTERACTION PLOT")
    print("=" * 40)

    # Range for Graph
    shell_weight_range = np.linspace(df['Shell_Weight'].min(),
                                     df['Shell_Weight'].max(), 100)

    # Keep other values steady
    mean_length = df['Length'].mean()
    mean_diameter = df['Diameter'].mean()
    mean_height = df['Height'].mean()

    # Colors and Labels for Graph
    colors = {'M': 'blue', 'F': 'red', 'I': 'green'}
    labels = {'M': 'Male', 'F': 'Female', 'I': 'Infant'}
    fig, ax = plt.subplots(figsize=(7, 5))

    # For each Sex category
    for sex in ['M', 'F', 'I']:
        # Prediction Data, Predict, Plot
        pred_data = pd.DataFrame({
            'Shell_Weight': shell_weight_range,
            'Sex': sex,
            'Length': mean_length,
            'Diameter': mean_diameter,
            'Height': mean_height
        })
        predictions = model.predict(pred_data)
        ax.plot(shell_weight_range, predictions,
                color=colors[sex], linewidth=2, label=labels[sex])

    # Set the Labels, Titles, and Legend
    ax.set_xlabel('Shell_Weight (grams)')
    ax.set_ylabel('Predicted Age (Rings)')
    ax.set_title('Sex * Shell_Weight interaction (log scale)')
    ax.legend(title='Sex')
    ax.grid(True, alpha=0.3)

    # Save the Figure
    plt.tight_layout()
    plt.savefig('outputs/item6/figures/item6_interaction_log.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure saved: outputs/item6/figures/item6_interaction_log.png")


def final_params(model):
    """Save parameter coefficient table for final model."""
    print("")
    print("Final Coefficients")
    print("=" * 40)

    summary_df = pd.DataFrame({
        'Coefficient': model.params,
        'Std. Error': model.bse,
        't-value': model.tvalues,
        'p-value': model.pvalues,
        'CI Lower': model.conf_int()[0],
        'CI Upper': model.conf_int()[1]
    })

    summary_df.round(4).to_csv('outputs/item6/tables/item6_final_model_parameters.csv')
    print("Table saved: outputs/item6/tables/item6_final_model_parameters.csv")


def compare_models(baseline, final):
    """Compare baseline and final model."""
    print("")
    print("MODEL COMPARISON")
    print("=" * 40)

    comparison = pd.DataFrame({
        'Model': ['Baseline', 'Final Model'],
        'R²': [baseline.rsquared, final.rsquared],
        'Adj. R²': [baseline.rsquared_adj, final.rsquared_adj],
        'AIC': [baseline.aic, final.aic],
        'RMSE': [np.sqrt(baseline.mse_resid),
                 np.sqrt(final.mse_resid)]
    })

    print(comparison.round(4).to_string(index=False))
    comparison.round(4).to_csv('outputs/item6/tables/item6_model_comparison.csv', index=False)
    print("Table saved: outputs/item6/tables/item6_model_comparison.csv")


def main(df):
    """Item 6: Regression analysis with transformation and interaction."""
    print("")
    print("Item 6 : Regression Analysis")
    print("=" * 40)

    # Fit models
    baseline_model = fit_baseline_model(df)
    final_model = fit_final_model(df)

    # Compare models
    compare_models(baseline_model, final_model)

    # Interaction visualization
    visualize_interaction(final_model, df)

    # Save coefficient table
    final_params(final_model)


    print("")
    print("ITEM 6 COMPLETE")
    print("=" * 40)
