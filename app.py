import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__, static_folder="static", static_url_path="")


@app.get("/")
def home():
    return app.send_static_file("index.html")


def to_original_units(w, mu, sigma):
    """Convert weights learned on standardized features back to raw age/storage units."""
    slopes = w[1:] / sigma
    intercept = w[0] - np.sum(w[1:] * mu / sigma)
    return np.r_[intercept, slopes]


def normal_equation(X, y):
    # Method 1: exact, closed-form solution  w = (XtX)^-1 Xt y
    return np.linalg.solve(X.T @ X, X.T @ y)


def gradient_descent(X, y, lr=0.05, steps=3000):
    # Method 2: start at zero and repeatedly step downhill on the squared error
    w = np.zeros(X.shape[1])
    n = len(y)
    losses = []
    for i in range(steps):
        err = X @ w - y
        w -= lr * (2 / n) * X.T @ err
        if i % 20 == 0:
            losses.append(float(np.mean(err ** 2)))
    return w, losses


@app.post("/api/estimate")
def estimate():
    data = request.get_json()
    try:
        rows = np.array([[r["age"], r["storage"], r["launch"], r["price"]] for r in data["rows"]], dtype=float)
        new = np.array([float(data["age"]), float(data["storage"]), float(data["launch"])])
    except (KeyError, ValueError, TypeError):
        return jsonify(error="Check the data: every row needs age, storage and price as numbers."), 400

    if len(rows) < 5:
        return jsonify(error="Add at least 5 example phones."), 400
    feats, y = rows[:, :3], rows[:, 3]
    mu, sigma = feats.mean(axis=0), feats.std(axis=0)
    if np.any(sigma == 0):
        return jsonify(error="Age, storage and launch price must each vary across the examples."), 400

    X = np.c_[np.ones(len(feats)), (feats - mu) / sigma]  # scaled + intercept column
    w_ne = normal_equation(X, y)
    w_gd, losses = gradient_descent(X, y)

    raw_ne, raw_gd = to_original_units(w_ne, mu, sigma), to_original_units(w_gd, mu, sigma)
    new_x = np.r_[1, new]
    rmse = lambda w: float(np.sqrt(np.mean((np.c_[np.ones(len(feats)), feats] @ w - y) ** 2)))

    return jsonify(
        normal={"weights": raw_ne.tolist(), "prediction": float(new_x @ raw_ne), "rmse": rmse(raw_ne)},
        gradient={"weights": raw_gd.tolist(), "prediction": float(new_x @ raw_gd), "rmse": rmse(raw_gd)},
        max_weight_diff=float(np.abs(raw_ne - raw_gd).max()),
        losses=losses,
    )


if __name__ == "__main__":
    app.run(debug=True)
