"""
Các mô hình cơ bản TỰ VIẾT (from scratch) cho Phần 4: chỉ dùng numpy và pandas, KHÔNG import sklearn.
Gồm: Baseline Mean/Median, Linear Regression, Ridge, Lasso, Decision Tree, Random Forest,
Gradient Boosting (dạng histogram), tìm tham số ngẫu nhiên (random search), các thước đo
MSE/MAE/RMSE/R2 và chia fold time-series theo tuần.
"""
from __future__ import annotations
import itertools
import numpy as np
from joblib import Parallel, delayed  # joblib dùng để chạy song song, không phải sklearn


# ---------------- Thước đo ----------------
def mse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((y - p) ** 2))


def mae(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss_tot)


# ---------------- Chia fold theo thời gian ----------------
def expanding_window_splits(n_items, n_splits):
    """Chia chỉ số 0..n_items-1 theo kiểu expanding window.
    Cho kết quả giống hệt TimeSeriesSplit(n_splits) của sklearn (không có gap, không giới hạn max_train)."""
    test_size = n_items // (n_splits + 1)
    if test_size < 1:
        raise ValueError("Không đủ tuần để chia fold")
    starts = range(n_items - n_splits * test_size, n_items, test_size)
    return [(np.arange(0, s), np.arange(s, s + test_size)) for s in starts]


# ---------------- Tiền xử lý ----------------
class Preprocessor:
    """Điền giá trị thiếu bằng median (của train), tùy chọn chuẩn hóa. Thay SimpleImputer + StandardScaler."""

    def __init__(self, scale=False):
        self.scale = scale

    def fit(self, X):
        X = np.asarray(X, float)
        self.median_ = np.nanmedian(X, axis=0)
        # cột toàn NaN: sklearn bỏ cột này, ở đây điền 0 để giữ nguyên số cột
        self.median_ = np.where(np.isnan(self.median_), 0.0, self.median_)
        Xf = np.where(np.isnan(X), self.median_, X)
        self.mean_ = Xf.mean(axis=0)
        std = Xf.std(axis=0)
        self.std_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        Xf = np.where(np.isnan(X), self.median_, X)
        return (Xf - self.mean_) / self.std_ if self.scale else Xf


# ---------------- Mô hình ----------------
class BaselineMean:
    def fit(self, X, y):
        self.value_ = float(np.mean(y)); return self

    def predict(self, X):
        return np.full(len(X), self.value_)


class BaselineMedian:
    def fit(self, X, y):
        self.value_ = float(np.median(y)); return self

    def predict(self, X):
        return np.full(len(X), self.value_)


class LinearRegressionScratch:
    """Hồi quy tuyến tính bình phương tối thiểu, giải bằng lstsq trên ma trận có cột hằng số."""

    def fit(self, X, y):
        A = np.hstack([np.ones((len(X), 1)), X])
        w, *_ = np.linalg.lstsq(A, np.asarray(y, float), rcond=None)
        self.intercept_, self.coef_ = w[0], w[1:]
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


class RidgeScratch:
    """Ridge: giảm tổng bình phương sai số + alpha * ||w||^2 (nghiệm đóng, không phạt hệ số chặn)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        y = np.asarray(y, float)
        xm, ym = X.mean(axis=0), y.mean()
        Xc, yc = X - xm, y - ym
        w = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(X.shape[1]), Xc.T @ yc)
        self.coef_, self.intercept_ = w, ym - xm @ w
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


class LassoScratch:
    """Lasso giải bằng coordinate descent. Hàm mục tiêu: (1/2n)||y - Xw||^2 + alpha*||w||_1."""

    def __init__(self, alpha=1.0, max_iter=5000, tol=1e-6):
        self.alpha, self.max_iter, self.tol = alpha, max_iter, tol

    def fit(self, X, y):
        y = np.asarray(y, float)
        n, d = X.shape
        xm, ym = X.mean(axis=0), y.mean()
        Xc, yc = X - xm, y - ym
        col = (Xc ** 2).sum(axis=0) / n
        w = np.zeros(d)
        resid = yc.copy()
        for it in range(self.max_iter):
            biggest = 0.0
            for j in range(d):
                if col[j] == 0:
                    continue
                old = w[j]
                rho = (Xc[:, j] @ resid) / n + col[j] * old
                new = np.sign(rho) * max(abs(rho) - self.alpha, 0.0) / col[j]
                if new != old:
                    resid -= Xc[:, j] * (new - old)
                    w[j] = new
                    biggest = max(biggest, abs(new - old))
            if biggest < self.tol:
                break
        self.n_iter_ = it + 1
        self.coef_, self.intercept_ = w, ym - xm @ w
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


# ---------------- Cây quyết định (lõi dùng chung) ----------------
def make_bins(X, n_bins=128):
    """Chia mỗi feature thành tối đa n_bins khoảng theo phân vị (histogram). n_bins <= 255."""
    X = np.asarray(X, float)
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
    Xb = np.empty(X.shape, dtype=np.uint8)
    for j in range(X.shape[1]):
        # bin = vị trí cạnh đầu tiên >= x, nên "x <= edges[b]" tương đương "bin <= b"
        Xb[:, j] = np.searchsorted(edges[j], X[:, j], side="left")
    return Xb, edges


class TreeScratch:
    """Cây hồi quy (tiêu chí MSE) dùng histogram.
    - Có max_leaf_nodes: mọc theo kiểu best-first (chia lá có độ giảm sai số lớn nhất trước).
    - Không có: mọc theo chiều sâu tới max_depth.
    - l2: hệ số phạt L2 cho giá trị lá (dùng trong Gradient Boosting).
    - max_features: tỉ lệ feature được thử ở mỗi lần chia (dùng trong Random Forest).
    """

    def __init__(self, max_depth=None, max_leaf_nodes=None, min_samples_split=2,
                 min_samples_leaf=1, l2=0.0, max_features=None, random_state=None, n_bins=128):
        self.max_depth, self.max_leaf_nodes = max_depth, max_leaf_nodes
        self.min_samples_split, self.min_samples_leaf = min_samples_split, min_samples_leaf
        self.l2, self.max_features, self.random_state, self.n_bins = l2, max_features, random_state, n_bins

    def fit(self, X, y):
        Xb, edges = make_bins(X, self.n_bins)
        return self.fit_binned(Xb, edges, np.asarray(y, float))

    def fit_binned(self, Xb, edges, y, idx=None):
        self.edges_, self.d_ = edges, Xb.shape[1]
        self._B = max(len(e) for e in edges) + 1
        self._offs = np.arange(self.d_) * self._B
        self._valid = np.arange(self._B - 1)[None, :] < np.array([len(e) for e in edges])[:, None]
        self._rng = np.random.default_rng(self.random_state)
        self._Xb, self._y = Xb, y
        idx = np.arange(len(y)) if idx is None else idx
        self.tree_ = self._grow_best_first(idx) if self.max_leaf_nodes else self._grow_depth_first(idx, 0)
        self._Xb = self._y = self._rng = self._valid = self._offs = None
        return self

    def _value(self, idx):
        return float(self._y[idx].sum() / (len(idx) + self.l2))

    def _best_split(self, idx):
        """Tìm (feature, bin, gain) tốt nhất: đếm histogram của mọi feature cùng một lần (vectorized)."""
        yn = self._y[idx]
        n, total = len(yn), yn.sum()
        base = total ** 2 / (n + self.l2)
        sub, valid, feats = self._Xb[idx], self._valid, None
        if self.max_features is not None and self.max_features < 1.0:
            k = max(1, int(round(self.max_features * self.d_)))
            feats = self._rng.choice(self.d_, size=k, replace=False)
            sub, valid = sub[:, feats], valid[feats]
        d, B = sub.shape[1], self._B
        flat = (sub.astype(np.intp) + self._offs[:d]).ravel()
        cnt = np.bincount(flat, minlength=d * B).reshape(d, B)[:, : B - 1].cumsum(axis=1)
        sm = np.bincount(flat, weights=np.repeat(yn, d), minlength=d * B).reshape(d, B)[:, : B - 1].cumsum(axis=1)
        n_r = n - cnt
        ok = valid & (cnt >= self.min_samples_leaf) & (n_r >= self.min_samples_leaf)
        if not ok.any():
            return (None, None, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = sm ** 2 / (cnt + self.l2) + (total - sm) ** 2 / (n_r + self.l2) - base
        gain = np.where(ok, gain, -np.inf)
        pos = int(np.argmax(gain))
        r, k = divmod(pos, B - 1)
        if gain[r, k] <= 1e-12:
            return (None, None, 0.0)
        return (int(feats[r]) if feats is not None else r, k, float(gain[r, k]))

    def _can_split(self, idx, depth):
        if self.max_depth is not None and depth >= self.max_depth:
            return False
        return len(idx) >= self.min_samples_split and len(idx) >= 2 * self.min_samples_leaf

    def _split_node(self, node, idx, j, k):
        left = self._Xb[idx, j] <= k
        node.update(feature=int(j), bin=int(k), threshold=float(self.edges_[j][k]))
        return idx[left], idx[~left]

    def _grow_depth_first(self, idx, depth):
        node = {"value": self._value(idx)}
        if not self._can_split(idx, depth):
            return node
        j, k, _ = self._best_split(idx)
        if j is None:
            return node
        li, ri = self._split_node(node, idx, j, k)
        node["left"] = self._grow_depth_first(li, depth + 1)
        node["right"] = self._grow_depth_first(ri, depth + 1)
        return node

    def _grow_best_first(self, idx):
        root = {"value": self._value(idx)}
        frontier = []

        def consider(node, ids, depth):
            if self._can_split(ids, depth):
                j, k, g = self._best_split(ids)
                if j is not None:
                    frontier.append((g, node, ids, depth, j, k))

        consider(root, idx, 0)
        leaves = 1
        while frontier and leaves < self.max_leaf_nodes:
            pos = max(range(len(frontier)), key=lambda i: frontier[i][0])
            _, node, ids, depth, j, k = frontier.pop(pos)
            li, ri = self._split_node(node, ids, j, k)
            node["left"], node["right"] = {"value": self._value(li)}, {"value": self._value(ri)}
            consider(node["left"], li, depth + 1)
            consider(node["right"], ri, depth + 1)
            leaves += 1
        return root

    def _walk(self, node, A, idx, out, key):
        if "feature" not in node:
            out[idx] = node["value"]
            return
        go_left = A[idx, node["feature"]] <= node[key]
        self._walk(node["left"], A, idx[go_left], out, key)
        self._walk(node["right"], A, idx[~go_left], out, key)

    def predict(self, X):
        X = np.asarray(X, float)
        out = np.empty(len(X))
        self._walk(self.tree_, X, np.arange(len(X)), out, "threshold")
        return out

    def predict_binned(self, Xb):
        out = np.empty(len(Xb))
        self._walk(self.tree_, Xb, np.arange(len(Xb)), out, "bin")
        return out


class DecisionTreeScratch(TreeScratch):
    """Decision Tree dùng cho Phần 4."""

    def __init__(self, max_depth=12, min_samples_split=10, min_samples_leaf=5, n_bins=128):
        super().__init__(max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf, n_bins=n_bins)


# ---------------- Random Forest ----------------
class RandomForestScratch:
    """Nhiều cây, mỗi cây học trên một mẫu bootstrap (lấy mẫu có hoàn lại), dự đoán = trung bình các cây."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1, min_samples_split=2,
                 max_features=1.0, bootstrap=True, n_bins=128, random_state=42, n_jobs=-1):
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.min_samples_leaf, self.min_samples_split = min_samples_leaf, min_samples_split
        self.max_features, self.bootstrap, self.n_bins = max_features, bootstrap, n_bins
        self.random_state, self.n_jobs = random_state, n_jobs

    def fit(self, X, y):
        y = np.asarray(y, float)
        Xb, edges = make_bins(X, self.n_bins)
        n = len(y)
        seeds = np.random.SeedSequence(self.random_state).spawn(self.n_estimators)
        kw = dict(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                  min_samples_leaf=self.min_samples_leaf, max_features=self.max_features)

        def one(seed):
            idx = np.random.default_rng(seed).integers(0, n, n) if self.bootstrap else np.arange(n)
            return TreeScratch(random_state=seed, **kw).fit_binned(Xb, edges, y, idx)

        self.trees_ = Parallel(n_jobs=self.n_jobs)(delayed(one)(s) for s in seeds)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return np.mean([t.predict(X) for t in self.trees_], axis=0)


# ---------------- Gradient Boosting (histogram) ----------------
class GradientBoostingScratch:
    """Bắt đầu từ giá trị trung bình, mỗi vòng thêm một cây nhỏ học phần sai số còn lại (residual),
    cộng vào dự đoán với tốc độ learning_rate. Mỗi cây giới hạn max_leaf_nodes lá, phạt L2 cho giá trị lá."""

    def __init__(self, max_iter=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
                 l2_regularization=0.0, n_bins=255, random_state=42):
        self.max_iter, self.learning_rate, self.max_leaf_nodes = max_iter, learning_rate, max_leaf_nodes
        self.min_samples_leaf, self.l2_regularization = min_samples_leaf, l2_regularization
        self.n_bins, self.random_state = n_bins, random_state

    def fit(self, X, y):
        y = np.asarray(y, float)
        Xb, edges = make_bins(X, self.n_bins)
        self.init_ = float(y.mean())
        pred = np.full(len(y), self.init_)
        self.trees_ = []
        for _ in range(self.max_iter):
            tree = TreeScratch(max_leaf_nodes=self.max_leaf_nodes, min_samples_leaf=self.min_samples_leaf,
                               l2=self.l2_regularization, n_bins=self.n_bins).fit_binned(Xb, edges, y - pred)
            pred += self.learning_rate * tree.predict_binned(Xb)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        out = np.full(len(X), self.init_)
        for t in self.trees_:
            out += self.learning_rate * t.predict(X)
        return out


# ---------------- Gói tiền xử lý + mô hình ----------------
class ModelPipeline:
    """Điền giá trị thiếu (và chuẩn hóa nếu scale=True) rồi gọi mô hình. Lưu chung thành một file.
    Có named_steps để code cũ (evaluate_final, predict.py) vẫn truy cập được."""

    def __init__(self, model, scale=False):
        self.model, self.scale = model, scale

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.imputer_ = Preprocessor(self.scale).fit(X)
        self.model.fit(self.imputer_.transform(X), np.asarray(y, float))
        return self

    def predict(self, X):
        return self.model.predict(self.imputer_.transform(np.asarray(X, float)))

    @property
    def named_steps(self):
        return {"imputer": self.imputer_, "model": self.model}


# ---------------- Tìm tham số ngẫu nhiên ----------------
def random_search(factory, grid, folds, X, y, n_iter=2, random_state=42, verbose=True):
    """Thử n_iter bộ tham số lấy ngẫu nhiên từ grid, chọn bộ có RMSE trung bình qua các fold thấp nhất,
    rồi học lại bộ đó trên toàn bộ dữ liệu. Trả về (mô hình, tham số tốt nhất, CV RMSE)."""
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    rng = np.random.default_rng(random_state)
    picks = rng.choice(len(combos), size=min(n_iter, len(combos)), replace=False)
    best_params, best_score = None, np.inf
    for i in picks:
        params = combos[int(i)]
        scores = [float(np.sqrt(mse(y[va], factory(**params).fit(X[tr], y[tr]).predict(X[va]))))
                  for tr, va in folds]
        score = float(np.mean(scores))
        if verbose:
            print(f"  thử {params}: CV RMSE={score:.3f}", flush=True)
        if score < best_score:
            best_params, best_score = params, score
    return factory(**best_params).fit(X, y), best_params, best_score
