import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from .core import F

S = np.array([2,3,4,5,7,9,10,13,16,18,20,25,27,28,32,35,36,38,39,40,43,47,48])-1
A = np.array([2,5,9,13,25,27,32,35,38,40,48])-1
P = np.setdiff1d(np.arange(49), S)

def design(frame):
    numeric = frame[F].copy()
    codes = numeric.pop("f49").fillna(-1).to_numpy()
    return np.column_stack([numeric, codes[:, None] == np.arange(-1, 7)])

class Ridge:
    def fit(self, x, y):
        self.prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        self.z = np.clip(self.prep.fit_transform(x), -6, 6)
        self.cat = x[:, 49:]
        matrix = self.kernel(self.z, self.cat)
        matrix[np.diag_indices(len(y))] += 2
        self.dual = solve(matrix, 2*y-1, assume_a="pos")
        return self

    def kernel(self, z, cat):
        da, ds, dp = [cdist(z[:, k], self.z[:, k], "sqeuclidean")/len(k) for k in (A,S,P)]
        return (1 + z @ self.z.T / z.shape[1] + .6*np.exp(-ds)
                + .2*np.exp(-.6*da)*(1 + cat @ self.cat.T) + .25*np.exp(-dp))

    def transform(self, x):
        return np.clip(self.prep.transform(x), -6, 6)

    def margin(self, x):
        return self.kernel(self.transform(x), x[:, 49:]) @ self.dual + .04

def interests(z, cat):
    select = [1,4,8,12,24,31,37,47]
    context = (cat[:, :, None]*z[:, None, select]).reshape(len(z), -1)
    return np.column_stack([z[:, S], .65*context, np.ones(len(z))])

class BoundaryModel:
    def fit(self, frame, y):
        x = design(frame)
        y = np.asarray(y)
        inner = np.empty(len(y))
        for tr, va in StratifiedKFold(4, shuffle=True, random_state=20263).split(x,y):
            inner[va] = Ridge().fit(x[tr], y[tr]).margin(x[va])
        self.base = Ridge().fit(x, y)
        h = interests(self.base.z, self.base.cat)
        weights = .15 + np.exp(-.5*(inner/.6)**2)
        def objective(beta):
            score = 3*inner + h @ beta
            loss = weights @ (np.logaddexp(0., score)-y*score) + 6*(beta @ beta)
            grad = h.T @ (weights*(expit(score)-y)) + 12*beta
            return loss, grad
        result = minimize(objective, np.zeros(h.shape[1]), jac=True, method="L-BFGS-B")
        if not result.success:
            raise RuntimeError(result.message)
        self.beta = result.x
        return self

    def predict_proba(self, frame):
        x = design(frame)
        prior = self.base.margin(x)
        correction = interests(self.base.transform(x), x[:,49:]) @ self.beta / 3
        margin = prior + .4*np.exp(-.5*(prior/.6)**2)*correction
        p = expit(3*margin)
        return np.column_stack([1-p,p])
