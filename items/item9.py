import networkx as nx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


def draw_dag():
    """THIS CREATES THE DAG AND SAVES IT AS AN IMAGE."""
    print("")
    print("CREATING DAG")
    print("=" * 40)

    # Create directed graph
    G = nx.DiGraph()

    # Add nodes
    nodes = ['Sex', 'Length', 'Diameter', 'Height',
             'Shell_Weight', 'Rings']
    G.add_nodes_from(nodes)

    # Add causal edges
    edges = [
        # Sex
        ('Sex', 'Length'),
        ('Sex', 'Diameter'),
        ('Sex', 'Height'),
        ('Sex', 'Rings'),

        # Dimensions
        ('Length', 'Shell_Weight'),
        ('Diameter', 'Shell_Weight'),
        ('Height', 'Shell_Weight'),

        # Rings
        ('Rings', 'Length'),
        ('Rings', 'Diameter'),
        ('Rings', 'Height'),

        # Treatment → Outcome
        ('Rings', 'Shell_Weight')
    ]
    G.add_edges_from(edges)

    # These I made to make the graph more readable
    pos = {
        'Sex': (2, 2.5),
        'Length': (2.5, 2),
        'Diameter': (2.5, 1.5),
        'Height': (2.5, 1),
        'Shell_Weight': (3, 2),  # Outcome
        'Rings': (1.5, 1.5)  # Treatment
    }

    plt.figure(figsize=(10, 6))

    # Different Colors for Role in DAG
    color_map = {
        'Rings': 'red',  # Treatment
        'Shell_Weight': 'blue',  # Outcome
        'Sex': 'green',  # Confounder
        'Length': 'brown',  # Mediator
        'Diameter': 'brown',  # Mediator
        'Height': 'brown'  # Mediator
    }

    nx.draw(G, pos, with_labels=True, node_color=[color_map[node] for node in G.nodes()],
            node_size=4000, font_size=12, font_weight='bold',
            arrows=True, arrowsize=25, edge_color='black')

    plt.title("Causal DAG: Rings → Shell_Weight (Sex = Confounder)",
              fontsize=14, fontweight='bold', pad=20)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('outputs/item9/figures/item9_clear_dag.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Figure saved: outputs/item9/figures/item9_clear_dag.png")


def fit_naive_model(df):
    """Naive Model not adjusted for Confounder Sex."""
    print("")
    print("NAIVE MODEL")
    print("=" * 40)

    formula = 'Shell_Weight ~ Rings'
    model = smf.ols(formula, data=df).fit()

    print(f"Formula: {formula}")
    print(model.summary())
    return model


def fit_adjusted_model(df):
    """Model Adjusted for Confounder Sex."""
    print("")
    print("ADJUSTED MODEL")
    print("=" * 40)

    formula = 'Shell_Weight ~ Rings + C(Sex)'
    model = smf.ols(formula, data=df).fit()

    print(f"Formula: {formula}")
    print(model.summary())
    return model



def compare_models(naive, adjusted):
    """Compare naive and adjusted model."""
    print("")
    print("MODEL COMPARISON")
    print("=" * 40)

    comparison = pd.DataFrame({
        'Model': ['Naive', 'Adjusted'],
        'Coef': [naive.params['Rings'], adjusted.params['Rings']],
        'SE': [naive.bse['Rings'], adjusted.bse['Rings']],
        'P-value': [naive.pvalues['Rings'], adjusted.pvalues['Rings']],
        'CI_lower': [naive.conf_int().loc['Rings'][0], adjusted.conf_int().loc['Rings'][0]],
        'CI_upper': [naive.conf_int().loc['Rings'][1], adjusted.conf_int().loc['Rings'][1]]
    })

    print(comparison.round(4).to_string(index=False))
    comparison.round(4).to_csv('outputs/item9/tables/item9_comparison.csv', index=False)
    print("Table saved: outputs/item9/tables/item9_comparison.csv")

    bias = naive.params['Rings'] - adjusted.params['Rings']
    return bias


def comparison_graph(naive, adjusted):
    """Naive vs Adjusted Plot."""
    print("")
    print("Naive vs Adjusted PLOT")
    print("=" * 40)

    # The error bar is shown to highlight 95% confidence interval
    plt.figure(figsize=(8, 5))
    plt.errorbar(['Naive', 'Adjusted'],
                 [naive.params['Rings'], adjusted.params['Rings']],
                 yerr=1.96 * np.array([naive.bse['Rings'], adjusted.bse['Rings']]),
                 capsize=5, marker='o', linewidth=3)
    # Line at 0 -> If there was 0 bias
    plt.axhline(0, color='k', linestyle='--', alpha=0.5)
    plt.ylabel('Effect of Rings on Shell Weight')
    plt.title('Naive vs Adjusted')
    plt.tight_layout()
    plt.savefig('outputs/item9/figures/item9_estimates.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Figure saved: outputs/item9/figures/item9_fig.png")


def main(df):
    print("")
    print("ITEM 9: CAUSAL INFERENCE")
    print("=" * 40)

    draw_dag()
    naive = fit_naive_model(df)
    adjusted = fit_adjusted_model(df)
    bias = compare_models(naive, adjusted)
    comparison_graph(naive, adjusted)

    print("")
    print(f"ITEM 9 COMPLETE - BIAS : {bias}")
    print("=" * 40)
