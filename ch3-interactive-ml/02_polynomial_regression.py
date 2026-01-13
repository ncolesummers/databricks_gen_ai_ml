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
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, r2_score
    return (
        LinearRegression,
        PolynomialFeatures,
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
    # Polynomial Regression: Balancing Complexity and Generalization

    While linear regression assumes a straight-line relationship, real-world data often exhibits **non-linear patterns**. Polynomial regression extends linear regression by adding polynomial terms (e.g., $x^2$, $x^3$) to capture curves and bends in the data.

    However, with great power comes great responsibility: too simple a model **underfits**, too complex a model **overfits**.

    ## Learning Objectives

    By the end of this notebook, you will:

    1. Understand how polynomial features transform linear regression
    2. Recognize **underfitting** (high bias) and **overfitting** (high variance)
    3. Use learning curves to diagnose model complexity
    4. Find the sweet spot: the right polynomial degree for your data
    """)
    return


@app.cell
def load_data(fetch_california_housing, pl):
    _housing = fetch_california_housing()
    _feature_names = _housing.feature_names

    df = pl.DataFrame(_housing.data, schema=_feature_names)
    df = df.with_columns(pl.Series("MedHouseVal", _housing.target))

    feature_names = _feature_names
    df
    return df, feature_names


@app.cell
def concept_explanation(mo):
    mo.md(r"""
    ## Polynomial Regression: The Math

    Instead of fitting:
    $$y = \beta_0 + \beta_1 x$$

    We fit:
    $$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3 + \cdots + \beta_d x^d$$

    Where $d$ is the **degree** of the polynomial.

    - **Degree 1:** Linear (a straight line)
    - **Degree 2:** Quadratic (one curve)
    - **Degree 3:** Cubic (can have two curves)
    - **Higher degrees:** More flexible, can fit complex patterns (but risk overfitting!)

    ### The Bias-Variance Tradeoff

    - **Underfitting (High Bias):** Model is too simple, misses important patterns. High training error, high test error.
    - **Overfitting (High Variance):** Model is too complex, memorizes noise. Low training error, high test error.
    - **Just Right:** Model captures signal without noise. Low training error, low test error.
    """)
    return


@app.cell
def feature_selector_ui(feature_names, mo):
    feature_dropdown = mo.ui.dropdown(
        options=feature_names,
        value="MedInc",
        label="Select a feature to model:",
    )
    feature_dropdown
    return (feature_dropdown,)


@app.cell
def degree_slider_ui(mo):
    degree_slider = mo.ui.slider(
        start=1,
        stop=15,
        value=2,
        step=1,
        label="Polynomial Degree:",
        full_width=True,
    )
    degree_slider
    return (degree_slider,)


@app.cell
def prepare_data(df, feature_dropdown, train_test_split):
    _selected_feature = feature_dropdown.value

    _X = df.select(_selected_feature).to_numpy()
    _y = df.select("MedHouseVal").to_numpy().flatten()

    X_train, X_test, y_train, y_test = train_test_split(
        _X, _y, test_size=0.2, random_state=42
    )

    selected_feature = _selected_feature
    return X_test, X_train, selected_feature, y_test, y_train


@app.cell
def train_polynomial_model(
    LinearRegression,
    PolynomialFeatures,
    X_test,
    X_train,
    degree_slider,
    y_train,
):
    _degree = degree_slider.value

    _poly = PolynomialFeatures(degree=_degree)
    _X_train_poly = _poly.fit_transform(X_train)
    _X_test_poly = _poly.transform(X_test)

    _model = LinearRegression()
    _model.fit(_X_train_poly, y_train)

    y_pred_train = _model.predict(_X_train_poly)
    y_pred_test = _model.predict(_X_test_poly)

    poly_features = _poly
    model = _model
    degree = _degree
    return degree, model, poly_features, y_pred_test, y_pred_train


@app.cell
def polynomial_fit_visualization(
    X_test,
    X_train,
    alt,
    degree,
    mean_squared_error,
    mo,
    model,
    np,
    pl,
    poly_features,
    r2_score,
    selected_feature,
    y_pred_test,
    y_pred_train,
    y_test,
    y_train,
):
    _X_train_sample = X_train[::8]
    _y_train_sample = y_train[::8]
    _X_test_sample = X_test[::2]
    _y_test_sample = y_test[::2]

    _X_line = np.linspace(X_train.min(), X_train.max(), 300).reshape(-1, 1)
    _X_line_poly = poly_features.transform(_X_line)
    _y_line = model.predict(_X_line_poly)

    _train_df = pl.DataFrame({
        selected_feature: _X_train_sample.flatten(),
        "MedHouseVal": _y_train_sample,
        "Split": ["Train"] * len(_X_train_sample),
    })

    _test_df = pl.DataFrame({
        selected_feature: _X_test_sample.flatten(),
        "MedHouseVal": _y_test_sample,
        "Split": ["Test"] * len(_X_test_sample),
    })

    _combined_df = pl.concat([_train_df, _test_df])

    _line_df = pl.DataFrame({
        selected_feature: _X_line.flatten(),
        "Predicted": _y_line,
    })

    _scatter = (
        alt.Chart(_combined_df.to_pandas())
        .mark_circle(size=20, opacity=0.3)
        .encode(
            x=alt.X(f"{selected_feature}:Q", title=selected_feature),
            y=alt.Y("MedHouseVal:Q", title="Median House Value ($100k)"),
            color=alt.Color("Split:N", scale=alt.Scale(domain=["Train", "Test"], range=["#1f77b4", "#ff7f0e"])),
            tooltip=[selected_feature, "MedHouseVal", "Split"],
        )
    )

    _poly_line = (
        alt.Chart(_line_df.to_pandas())
        .mark_line(color="red", size=3)
        .encode(
            x=f"{selected_feature}:Q",
            y="Predicted:Q",
        )
    )

    _chart = (
        (_scatter + _poly_line)
        .properties(
            width=700,
            height=400,
            title=f"Polynomial Fit (Degree {degree}): {selected_feature} vs. House Value",
        )
        .interactive()
    )

    _train_mse = mean_squared_error(y_train, y_pred_train)
    _test_mse = mean_squared_error(y_test, y_pred_test)
    _train_r2 = r2_score(y_train, y_pred_train)
    _test_r2 = r2_score(y_test, y_pred_test)

    mo.vstack([
        mo.md(f"### Polynomial Fit (Degree {degree})"),
        _chart,
        mo.hstack([
            mo.vstack([
                mo.md("**Training Set**"),
                mo.stat(value=f"{_train_mse:.4f}", label="MSE", bordered=True),
                mo.stat(value=f"{_train_r2:.4f}", label="R²", bordered=True),
            ]),
            mo.vstack([
                mo.md("**Test Set**"),
                mo.stat(value=f"{_test_mse:.4f}", label="MSE", bordered=True),
                mo.stat(value=f"{_test_r2:.4f}", label="R²", bordered=True),
            ]),
        ], justify="center", gap=4),
    ])
    return


@app.cell
def learning_curve_explanation(mo):
    mo.md(r"""
    ## Learning Curves: Diagnosing Overfitting and Underfitting

    The chart below shows how training and test error change as we increase polynomial degree.

    **What to look for:**

    - **Underfitting (Low Degree):** Both training and test error are high. The model is too simple.
    - **Good Fit (Sweet Spot):** Training error is low, test error is also low and close to training error.
    - **Overfitting (High Degree):** Training error is very low, but test error is high. The model memorizes training data.

    The **gap** between training and test error indicates overfitting.
    """)
    return


@app.cell
def compute_learning_curve(
    LinearRegression,
    PolynomialFeatures,
    X_test,
    X_train,
    mean_squared_error,
    y_test,
    y_train,
):
    _degrees = range(1, 16)
    _train_errors = []
    _test_errors = []

    for _d in _degrees:
        _poly = PolynomialFeatures(degree=_d)
        _X_train_poly = _poly.fit_transform(X_train)
        _X_test_poly = _poly.transform(X_test)

        _model = LinearRegression()
        _model.fit(_X_train_poly, y_train)

        _y_pred_train = _model.predict(_X_train_poly)
        _y_pred_test = _model.predict(_X_test_poly)

        _train_errors.append(mean_squared_error(y_train, _y_pred_train))
        _test_errors.append(mean_squared_error(y_test, _y_pred_test))

    degrees_list = list(_degrees)
    train_errors = _train_errors
    test_errors = _test_errors
    return degrees_list, test_errors, train_errors


@app.cell
def plot_learning_curve(alt, degrees_list, mo, pl, test_errors, train_errors):
    _curve_df = pl.DataFrame({
        "Degree": degrees_list + degrees_list,
        "MSE": train_errors + test_errors,
        "Set": ["Training"] * len(degrees_list) + ["Test"] * len(degrees_list),
    })

    _learning_curve = (
        alt.Chart(_curve_df.to_pandas())
        .mark_line(point=True, size=3)
        .encode(
            x=alt.X("Degree:Q", title="Polynomial Degree", scale=alt.Scale(domain=[1, 15])),
            y=alt.Y("MSE:Q", title="Mean Squared Error"),
            color=alt.Color("Set:N", scale=alt.Scale(domain=["Training", "Test"], range=["#1f77b4", "#ff7f0e"])),
            tooltip=["Degree", "MSE", "Set"],
        )
        .properties(
            width=700,
            height=400,
            title="Learning Curve: Training vs. Test Error",
        )
        .interactive()
    )

    mo.vstack([
        mo.md("### Learning Curve"),
        _learning_curve,
    ])
    return


@app.cell
def interpretation_guide(mo):
    mo.md(r"""
    ## How to Use This Notebook

    1. **Select a feature** from the dropdown to explore its relationship with house value.
    2. **Adjust the polynomial degree** slider to see how model complexity affects fit.
    3. **Watch the learning curve** to see when overfitting begins.

    ### Key Insights

    - **Linear (Degree 1):** Often underfits unless the relationship is truly linear.
    - **Degrees 2-4:** Usually capture important non-linear patterns without overfitting.
    - **Degrees 5+:** Training error drops but test error may increase (overfitting).
    - **Degrees 10+:** Extreme overfitting — the model fits training noise.

    ### Real-World Advice

    - Start simple (low degree), then increase complexity only if justified by test performance.
    - Use **cross-validation** (not shown here) to select the best degree.
    - Regularization (Ridge, Lasso) can help prevent overfitting with high-degree polynomials.
    """)
    return


@app.cell
def conclusion(mo):
    mo.md(r"""
    ## Key Takeaways

    1. **Polynomial regression** adds flexibility by including $x^2, x^3, \ldots, x^d$ terms.
    2. **Degree controls complexity:** Higher degree = more flexible but higher risk of overfitting.
    3. **Training error always decreases** with complexity, but **test error may increase** (overfitting).
    4. **Learning curves** reveal the bias-variance tradeoff visually.
    5. The goal is to find the **simplest model** that generalizes well to unseen data.

    ---

    *Experiment with different features and degrees to develop intuition for the bias-variance tradeoff!*
    """)
    return


if __name__ == "__main__":
    app.run()
