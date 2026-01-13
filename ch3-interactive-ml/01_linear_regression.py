import marimo

__generated_with = "0.19.2"
app = marimo.App(width="full")


@app.cell
def imports():
    import marimo as mo
    import polars as pl
    import numpy as np
    import altair as alt
    from sklearn.datasets import fetch_california_housing
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, r2_score
    return (
        LinearRegression,
        alt,
        fetch_california_housing,
        mean_squared_error,
        mo,
        np,
        pl,
        r2_score,
        train_test_split,
    )


@app.cell
def title(mo):
    mo.md(r"""
    # Linear Regression: Understanding the Relationship Between Variables

    Linear regression is one of the most fundamental algorithms in machine learning. It models the relationship between a **dependent variable** (target) and one or more **independent variables** (features) by fitting a linear equation to the observed data.

    ## Learning Objectives

    By the end of this notebook, you will:

    1. Understand how linear regression finds the best-fit line
    2. Interpret model coefficients and their meaning
    3. Evaluate model performance using MSE, RMSE, and R²
    4. Visualize predictions and residuals interactively
    """)
    return


@app.cell
def load_data(fetch_california_housing, pl):
    housing = fetch_california_housing()
    feature_names = housing.feature_names

    df = pl.DataFrame(housing.data, schema=feature_names)
    df = df.with_columns(pl.Series("MedHouseVal", housing.target))

    df
    return df, feature_names


@app.cell
def data_description(mo):
    mo.md(r"""
    ## The California Housing Dataset

    This dataset contains information about housing in California districts. Each row represents a census block group (the smallest geographical unit for which the U.S. Census Bureau publishes sample data).

    **Features:**
    - `MedInc`: Median income in block group
    - `HouseAge`: Median house age in block group
    - `AveRooms`: Average number of rooms per household
    - `AveBedrms`: Average number of bedrooms per household
    - `Population`: Block group population
    - `AveOccup`: Average number of household members
    - `Latitude`: Block group latitude
    - `Longitude`: Block group longitude

    **Target:**
    - `MedHouseVal`: Median house value (in $100,000s)
    """)
    return


@app.cell
def math_explanation(mo):
    mo.md(r"""
    ## The Mathematics of Linear Regression

    Linear regression assumes a linear relationship between the input features $X$ and the target $y$:

    $$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_n x_n$$

    Where:
    - $\hat{y}$ is the predicted value
    - $\beta_0$ is the **intercept** (the value of $y$ when all features are 0)
    - $\beta_1, \beta_2, \ldots, \beta_n$ are the **coefficients** (slopes) for each feature
    - $x_1, x_2, \ldots, x_n$ are the feature values

    The model finds the coefficients that minimize the **sum of squared residuals**:

    $$\min_{\beta} \sum_{i=1}^{m} (y_i - \hat{y}_i)^2$$
    """)
    return


@app.cell
def feature_selector_ui(feature_names, mo):
    feature_dropdown = mo.ui.dropdown(
        options=feature_names,
        value="MedInc",
        label="Select a feature to visualize its relationship with house value:",
    )
    feature_dropdown
    return (feature_dropdown,)


@app.cell
def scatter_single_feature(alt, df, feature_dropdown, mo):
    _selected_feature = feature_dropdown.value

    _df_sample = df.sample(n=5000, seed=42)

    _chart = (
        alt.Chart(_df_sample.to_pandas())
        .mark_circle(size=20, opacity=0.5)
        .encode(
            x=alt.X(f"{_selected_feature}:Q", title=_selected_feature),
            y=alt.Y("MedHouseVal:Q", title="Median House Value ($100k)"),
            tooltip=[_selected_feature, "MedHouseVal"],
        )
        .properties(
            width=600,
            height=400,
            title=f"Relationship: {_selected_feature} vs. Median House Value",
        )
        .interactive()
    )

    mo.vstack([
        mo.md(f"### Exploring: **{_selected_feature}** *(showing 5,000 of {len(df):,} samples)*"),
        _chart,
    ])
    return


@app.cell
def train_model(LinearRegression, df, feature_names, train_test_split):
    X = df.select(feature_names).to_numpy()
    y = df.select("MedHouseVal").to_numpy().flatten()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    residuals = y_test - y_pred_test
    return model, y_pred_test, y_test


@app.cell
def coefficients_explanation(mo):
    mo.md(r"""
    ## Understanding the Coefficients

    Each coefficient tells us how much the predicted house value changes when that feature increases by one unit, **holding all other features constant**.

    - A **positive coefficient** means the feature is positively correlated with house value
    - A **negative coefficient** means the feature is negatively correlated with house value
    - The **magnitude** tells us the strength of the relationship
    """)
    return


@app.cell
def display_coefficients(feature_names, mo, model, pl):
    _coef_df = pl.DataFrame({
        "Feature": feature_names,
        "Coefficient": model.coef_,
    }).sort("Coefficient", descending=True)

    mo.vstack([
        mo.md(f"**Intercept:** {model.intercept_:.4f}"),
        mo.md("**Feature Coefficients:**"),
        _coef_df,
    ])
    return


@app.cell
def prediction_slider_ui(mo, y_test):
    sample_slider = mo.ui.slider(
        start=0,
        stop=len(y_test) - 1,
        value=0,
        step=1,
        label="Select a test sample to inspect:",
        full_width=True,
    )
    sample_slider
    return (sample_slider,)


@app.cell
def true_vs_predicted_plot(
    alt,
    mo,
    np,
    pl,
    sample_slider,
    y_pred_test,
    y_test,
):
    _selected_idx = sample_slider.value

    _results_df = pl.DataFrame({
        "True Value": y_test,
        "Predicted Value": y_pred_test,
        "Index": np.arange(len(y_test)),
    })

    _selected_point = _results_df.filter(pl.col("Index") == _selected_idx)

    _min_val = min(y_test.min(), y_pred_test.min())
    _max_val = max(y_test.max(), y_pred_test.max())

    _diagonal_df = pl.DataFrame({
        "x": [_min_val, _max_val],
        "y": [_min_val, _max_val],
    })

    _scatter = (
        alt.Chart(_results_df.to_pandas())
        .mark_circle(size=30, opacity=0.3)
        .encode(
            x=alt.X("True Value:Q", title="True Value ($100k)"),
            y=alt.Y("Predicted Value:Q", title="Predicted Value ($100k)"),
            tooltip=["True Value", "Predicted Value"],
        )
    )

    _diagonal = (
        alt.Chart(_diagonal_df.to_pandas())
        .mark_line(color="red", strokeDash=[5, 5])
        .encode(x="x:Q", y="y:Q")
    )

    _highlight = (
        alt.Chart(_selected_point.to_pandas())
        .mark_circle(size=200, color="red", stroke="black", strokeWidth=2)
        .encode(
            x="True Value:Q",
            y="Predicted Value:Q",
            tooltip=["True Value", "Predicted Value"],
        )
    )

    _chart = (
        (_scatter + _diagonal + _highlight)
        .properties(width=500, height=400, title="True vs. Predicted Values")
        .interactive()
    )

    _true_val = _selected_point["True Value"][0]
    _pred_val = _selected_point["Predicted Value"][0]
    _error = _true_val - _pred_val

    mo.vstack([
        mo.md("### True vs. Predicted Values"),
        mo.md(f"**Sample {_selected_idx}:** True = ${_true_val * 100000:,.0f}, Predicted = ${_pred_val * 100000:,.0f}, Error = ${_error * 100000:,.0f}"),
        _chart,
        mo.md("*The red dashed line represents perfect predictions. Points on this line have zero error.*"),
    ])
    return


@app.cell
def residual_plot(alt, mo, np, pl, sample_slider, y_pred_test, y_test):
    _selected_idx = sample_slider.value
    _residuals_array = y_test - y_pred_test

    _residual_df = pl.DataFrame({
        "Predicted Value": y_pred_test,
        "Residual": _residuals_array,
        "Index": np.arange(len(y_test)),
    })

    _selected_residual = _residual_df.filter(pl.col("Index") == _selected_idx)

    _zero_line_df = pl.DataFrame({
        "x": [y_pred_test.min(), y_pred_test.max()],
        "y": [0, 0],
    })

    _scatter = (
        alt.Chart(_residual_df.to_pandas())
        .mark_circle(size=30, opacity=0.3)
        .encode(
            x=alt.X("Predicted Value:Q", title="Predicted Value ($100k)"),
            y=alt.Y("Residual:Q", title="Residual (True - Predicted)"),
            tooltip=["Predicted Value", "Residual"],
        )
    )

    _zero_line = (
        alt.Chart(_zero_line_df.to_pandas())
        .mark_line(color="red", strokeDash=[5, 5])
        .encode(x="x:Q", y="y:Q")
    )

    _highlight = (
        alt.Chart(_selected_residual.to_pandas())
        .mark_circle(size=200, color="red", stroke="black", strokeWidth=2)
        .encode(x="Predicted Value:Q", y="Residual:Q", tooltip=["Predicted Value", "Residual"])
    )

    _chart = (
        (_scatter + _zero_line + _highlight)
        .properties(width=500, height=400, title="Residual Plot")
        .interactive()
    )

    mo.vstack([
        mo.md("### Residual Analysis"),
        _chart,
        mo.md("*Residuals should be randomly scattered around zero. Patterns may indicate the model is missing something.*"),
    ])
    return


@app.cell
def metrics_explanation(mo):
    mo.md(r"""
    ## Evaluation Metrics

    We evaluate regression models using these key metrics:

    ### Mean Squared Error (MSE)
    $$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$
    The average of squared differences between true and predicted values. Lower is better.

    ### Root Mean Squared Error (RMSE)
    $$RMSE = \sqrt{MSE}$$
    The square root of MSE, in the same units as the target variable. Easier to interpret.

    ### R² (Coefficient of Determination)
    $$R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$
    The proportion of variance in the target explained by the model. Ranges from 0 to 1 (higher is better).
    """)
    return


@app.cell
def display_metrics(mean_squared_error, mo, np, r2_score, y_pred_test, y_test):
    _mse = mean_squared_error(y_test, y_pred_test)
    _rmse = np.sqrt(_mse)
    _r2 = r2_score(y_test, y_pred_test)

    mo.vstack([
        mo.md("### Model Performance on Test Set"),
        mo.hstack([
            mo.stat(value=f"{_mse:.4f}", label="MSE", bordered=True),
            mo.stat(value=f"{_rmse:.4f}", label="RMSE ($100k)", bordered=True),
            mo.stat(value=f"{_r2:.4f}", label="R²", bordered=True),
        ], justify="center"),
        mo.md(f"""
        **Interpretation:**
        - The model explains **{_r2*100:.1f}%** of the variance in house values
        - On average, predictions are off by **${_rmse * 100000:,.0f}**
        """),
    ])
    return


@app.cell
def conclusion(mo):
    mo.md(r"""
    ## Key Takeaways

    1. **Linear regression** models the relationship between features and target as a weighted sum
    2. **Coefficients** tell us the direction and magnitude of each feature's influence
    3. **Residuals** help diagnose model fit — random scatter is good, patterns are bad
    4. **R²** tells us how much variance our model explains

    ## When to Use Linear Regression

    - When you expect a **linear relationship** between features and target
    - When you need **interpretable** coefficients
    - As a **baseline** before trying more complex models

    ## Assumptions

    - Linear relationship between features and target
    - Independence of residuals
    - Homoscedasticity (constant variance of residuals)
    - Normally distributed residuals (for inference)

    ---

    *Try selecting different features in the dropdown above to explore which ones have the strongest relationship with house value!*
    """)
    return


if __name__ == "__main__":
    app.run()
