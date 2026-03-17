from scipy import stats
from items import item6, item7, item8, item9
import pandas as pd
import numpy as np
import os

# Create output directories
os.makedirs('outputs/item6/figures', exist_ok=True)
os.makedirs('outputs/item6/tables', exist_ok=True)
os.makedirs('outputs/item7/figures', exist_ok=True)
os.makedirs('outputs/item7/tables', exist_ok=True)
os.makedirs('outputs/item8/tables', exist_ok=True)
os.makedirs('outputs/item9/figures', exist_ok=True)
os.makedirs('outputs/item9/tables', exist_ok=True)


def load_data():
    """Load and prepare the abalone dataset."""
    df = pd.read_csv('abalone.csv')

    print(f"There are {len(df[df['Height'] <= 0])} bad samples in the dataset.")

    # Cleaning (Found Online)
    df = df[df['Height'] > 0].copy()

    # No None Values in the Dataset - We know from documentation that they are removed
    # df.isna().sum()

    #  Log Transformed Variables- Used in some items
    df['Log_Length'] = np.log(df['Length'])
    df['Log_Diameter'] = np.log(df['Diameter'])
    df['Log_Height'] = np.log(df['Height'])
    df['Log_Weight'] = np.log(df['Whole_Weight'])
    df['Log_Shell_Weight'] = np.log(df['Shell_Weight'])
    df['Log_Rings'] = np.log(df['Rings'])
    return df


def data_analysis(df):
    """Analysis of the Dataset"""
    print("")
    print("Data Analysis")
    print("=" * 40)

    # Basic statistics
    print(f"Shape: {df.shape}")
    print("Statistics:")
    print(df.describe().round(3))

    print("Distribution of Sex")
    print(df['Sex'].value_counts())

    # Check for skewness in Rings
    print(f"Rings Skewness: {stats.skew(df['Rings'])}")
    print(f"Log Rings Skewness: {stats.skew(df['Log_Rings'])}")

    print("Correlation with Rings:")
    correlations = df.corr(numeric_only=True)['Rings'].sort_values(ascending=False)
    print(correlations)


def main():
    print("Loading data...")
    df = load_data()
    print("Dataset Loaded for all the Items!")
    data_analysis(df)
    item6.main(df)
    item7.main(df)
    item8.main(df)
    item9.main(df)


if __name__ == '__main__':
    main()