from collections import Counter
import numpy as np
from scipy.special import expit
def export_model(rows, columns):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    labels = [row["localMotion"] for row in rows]
    counts = Counter((row["localMotion"], row["animal"]) for row in rows)
    animals = Counter(label for label, animal in counts)
    weights = np.array([1 / (animals[label] * counts[label, row["animal"]])
                        for label, row in zip(labels, rows)])
    weights *= len(weights) / sum(weights)
    x = np.array([[row[col] for col in columns] for row in rows])
    y = np.array([label == "有" for label in labels])
    scaler = StandardScaler().fit(x, sample_weight=weights)
    fit = LogisticRegression(C=1, solver="lbfgs", max_iter=2000)
    fit.fit(scaler.transform(x), y, sample_weight=weights)
    return dict(features=list(columns), mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(), coefficient=fit.coef_[0].tolist(),
                intercept=float(fit.intercept_[0]))

def predict(model, rows):
    x = np.array([[r[k] for k in model["features"]] for r in rows])
    z = (x - model["mean"]) / model["scale"]
    return expit(z @ model["coefficient"] + model["intercept"])
