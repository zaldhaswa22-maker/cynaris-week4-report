import matplotlib.pyplot as plt, numpy as np, pandas as pd
rng = np.random.default_rng(42)
X = rng.normal(size=(1000, 20))
y = (rng.random(1000) < 1 / (1 + np.exp(-X @ rng.normal(size=20)))).astype(int)
X_tr, X_te, y_tr, y_te = X[:800], X[800:], y[:800], y[800:]
w = np.zeros(20)
for _ in range(800): w -= 0.1 * (X_tr.T @ (1 / (1 + np.exp(-X_tr @ w)) - y_tr)) / len(y_tr)
p_lr = 1 / (1 + np.exp(-X_te @ w))
y_lr = (p_lr >= 0.5).astype(int)
m = lambda yp: (np.mean(yp == y_te), np.sum((yp==1)&(y_te==1))/max(1,np.sum(yp==1)), np.sum((yp==1)&(y_te==1))/max(1,np.sum(y_te==1)))
cm = np.array([[np.sum((y_lr==0)&(y_te==0)), np.sum((y_lr==1)&(y_te==0))], [np.sum((y_lr==0)&(y_te==1)), np.sum((y_lr==1)&(y_te==1))]])
plt.imshow(cm, cmap="Blues"); plt.savefig("lr_eval.png")
st = [((X_te[:, f] > np.median(X_tr[i][:, f], 0)).mean(1) >= 0.5).astype(int) for i in [rng.choice(800,800) for _ in range(30)] for f in [rng.choice(20,5,replace=False)]]
print(pd.DataFrame([{"m":"LR", **dict(zip(["acc","prec","rec"], m(y_lr)))}, {"m":"RF-fb", **dict(zip(["acc","prec","rec"], m((np.mean(st,0)>=0.5).astype(int))))}]).round(3).to_string(index=False))