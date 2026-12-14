"""Seven regressors using Table S1 settings that remain available in sklearn."""
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

MODEL_ORDER = ("linear", "decision_tree", "random_forest", "svr", "knn", "lasso", "bagging")


def make_model(name, seed=2025, n_jobs=-1):
    models = {
        "linear": lambda: LinearRegression(),
        "decision_tree": lambda: DecisionTreeRegressor(random_state=seed),
        "random_forest": lambda: RandomForestRegressor(n_estimators=100, max_features=1.0,
                                                      random_state=seed, n_jobs=n_jobs),
        "svr": lambda: SVR(C=1., epsilon=.1, gamma="scale", kernel="rbf"),
        "knn": lambda: KNeighborsRegressor(n_neighbors=5),
        "lasso": lambda: Lasso(alpha=1., max_iter=1000, tol=.0001),
        "bagging": lambda: BaggingRegressor(n_estimators=10, random_state=seed, n_jobs=n_jobs),
    }
    if name not in models:
        raise KeyError(name)
    return models[name]()
