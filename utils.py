
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_eda(df, target="Response", n_cat=20, bins=30):
    """
    Plot:
    - Numerical columns: distributions by target class.
    - Categorical columns with <= n_cat categories:
      grouped counts by target (and printed text breakdown).
    """

    numerical_cols = []
    categorical_cols = []

    for col in df.columns:

        if col == target or col.lower() == "id":
            continue

        if pd.api.types.is_numeric_dtype(df[col]):

            # Small number of unique values → treat as categorical
            if df[col].nunique() <= n_cat:
                categorical_cols.append(col)
            else:
                numerical_cols.append(col)

        else:
            if df[col].nunique() <= n_cat:
                categorical_cols.append(col)

    # -------------------------
    # Numerical variables
    # -------------------------
    for col in numerical_cols:

        plt.figure(figsize=(8, 4))

        plt.hist(
            df.loc[df[target] == 0, col].dropna(),
            bins=bins,
            alpha=0.5,
            density=True,
            label=f"{target}=0"
        )

        plt.hist(
            df.loc[df[target] == 1, col].dropna(),
            bins=bins,
            alpha=0.5,
            density=True,
            label=f"{target}=1"
        )

        plt.title(col)
        plt.xlabel(col)
        plt.ylabel("Density")
        plt.legend()
        plt.tight_layout()
        plt.show()

    # -------------------------
    # Categorical variables
    # -------------------------
    for col in categorical_cols:

        counts = (
            df.groupby([col, target])
              .size()
              .unstack(fill_value=0)
        )

        # Print the totals breakdown to the console
        print(f"\n--- Category Breakdown for: {col} ---")
        print(counts)
        print("-" * (32 + len(col)))

        counts.plot(
            kind="bar",
            figsize=(8, 4)
        )

        plt.title(col)
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.legend(title=target)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()