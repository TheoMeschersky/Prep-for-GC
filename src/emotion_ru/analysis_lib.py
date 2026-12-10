"""Общий код анализа для всех запусков (пайплайн v3, раздел 3).

Перенесено без изменений математики из Colab-версии `MyDrive/emotion_ru/analysis_lib.py`
(копия: docs/colab/analysis_lib_colab.py). Изменены только пути: ROOT — корень репозитория,
RM — оценки Рассела–Мехрабиана из клона emotion_probes (external/).
"""
import torch, numpy as np, pandas as pd, matplotlib.pyplot as plt, json
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.stats import pearsonr, spearmanr
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial import procrustes
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RM = ROOT / 'external/emotion_probes/data/ratings/russell_mehrabian_1977.csv'
# якоря знаков (fig57), пересечённые с вашими 131
POS = ['happy','joyful','blissful','delighted','cheerful','optimistic','loving']
NEG = ['afraid','sad','angry','miserable','panicked']
HI  = ['enraged','panicked','furious','hysterical','thrilled']
LO  = ['calm','serene','sleepy','relaxed','listless','peaceful','droopy','at ease']

def load_vectors(path, layer):
    d = torch.load(path, map_location='cpu', weights_only=False)
    return [e.strip() for e in d['emotions']], d['vectors'][:, layer].float().numpy()

def subset(E, V, keep):
    idx = [E.index(e) for e in keep if e in E]
    return [E[i] for i in idx], V[idx]

def cos(V):
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True); return Vn @ Vn.T

def pca_fit(E, V, n=10):
    X = V - V.mean(0); p = PCA(n).fit(X); Z = p.transform(X)
    ix = lambda L: [E.index(e) for e in L if e in E]
    if Z[ix(POS), 0].mean() < Z[ix(NEG), 0].mean(): Z[:, 0] *= -1
    if Z[ix(HI), 1].mean() < Z[ix(LO), 1].mean():  Z[:, 1] *= -1
    return p, Z

def rm_corr(E, Z):
    rm = pd.read_csv(RM); rm['t'] = rm.Term.str.lower().str.strip(); rm = rm[rm.t.isin(E)]
    i = [E.index(t) for t in rm.t]
    return len(i), pearsonr(Z[i, 0], rm['Pleasure Mean'])[0], pearsonr(Z[i, 1], rm['Arousal Mean'])[0]

def self_ari(V, seeds=20):   # как noise_floor.py: среднее ARI по всем парам сидов 0..19
    L = [KMeans(10, n_init=10, random_state=s).fit_predict(V) for s in range(seeds)]
    return np.mean([adjusted_rand_score(L[a], L[b]) for a in range(seeds) for b in range(a + 1, seeds)])

def pca_summary(E, V):
    p, Z = pca_fit(E, V); n, rv, ra = rm_corr(E, Z)
    return dict(n=len(E), pc_var=np.round(p.explained_variance_ratio_[:3]*100, 2).tolist(),
                n_RM=n, valence_r=round(rv, 3), arousal_r=round(ra, 3), self_ARI=round(self_ari(V), 3))

def figures(E, V, title, out, labels=None):
    lab = [labels.get(e, e) for e in E] if labels else E
    C = cos(V); order = leaves_list(linkage(V, 'average', metric='cosine'))
    fig, ax = plt.subplots(figsize=(16, 16)); im = ax.imshow(C[np.ix_(order, order)], cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(E))); ax.set_xticklabels([lab[i] for i in order], rotation=90, fontsize=5)
    ax.set_yticks(range(len(E))); ax.set_yticklabels([lab[i] for i in order], fontsize=5)
    plt.colorbar(im); ax.set_title(title + ': cosine'); plt.savefig(f'{out}_cosine.png', dpi=200, bbox_inches='tight'); plt.close()
    p, Z = pca_fit(E, V); km = KMeans(10, n_init=10, random_state=0).fit_predict(V)
    fig, ax = plt.subplots(figsize=(12, 10)); ax.scatter(Z[:, 0], Z[:, 1], c=km, cmap='tab10', s=15)
    for i, t in enumerate(lab): ax.annotate(t, Z[i, :2], fontsize=6)
    ax.axhline(0, c='grey', lw=.5); ax.axvline(0, c='grey', lw=.5)
    ax.set_xlabel(f'PC1 (valence) {p.explained_variance_ratio_[0]:.1%}'); ax.set_ylabel(f'PC2 (arousal) {p.explained_variance_ratio_[1]:.1%}')
    ax.set_title(title + ': PCA'); plt.savefig(f'{out}_pca.png', dpi=200, bbox_inches='tight'); plt.close()
    import umap
    U = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42).fit_transform(V)
    fig, ax = plt.subplots(figsize=(12, 10)); ax.scatter(U[:, 0], U[:, 1], c=km, cmap='tab10', s=15)
    for i, t in enumerate(lab): ax.annotate(t, U[i], fontsize=6)
    # (строки ниже дописаны в Colab: в PDF пайплайна они были обрезаны)
    ax.set_title(title + ': UMAP'); plt.savefig(f'{out}_umap.png', dpi=200, bbox_inches='tight'); plt.close()
    rm = pd.read_csv(RM); rm['t'] = rm.Term.str.lower().str.strip(); rm = rm[rm.t.isin(E)]
    i = [E.index(t) for t in rm.t]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].scatter(rm['Pleasure Mean'], Z[i, 0], s=15); axs[0].set_xlabel('Pleasure (R-M)'); axs[0].set_ylabel('PC1')
    axs[1].scatter(rm['Arousal Mean'], Z[i, 1], s=15); axs[1].set_xlabel('Arousal (R-M)'); axs[1].set_ylabel('PC2')
    plt.savefig(f'{out}_rm.png', dpi=200, bbox_inches='tight'); plt.close()

def compare(Ea, Va, Eb, Vb, k=5):
    common = [e for e in Ea if e in Eb]; A = subset(Ea, Va, common)[1]; B = subset(Eb, Vb, common)[1]
    Ca, Cb = cos(A), cos(B); iu = np.triu_indices(len(common), 1)
    rsa = spearmanr(Ca[iu], Cb[iu])[0]
    _, Za = pca_fit(common, A); _, Zb = pca_fit(common, B); disp = procrustes(Za[:, :3], Zb[:, :3])[2]
    ari = adjusted_rand_score(KMeans(10, n_init=10, random_state=0).fit_predict(A), KMeans(10, n_init=10, random_state=0).fit_predict(B))
    rows = []
    for i, e in enumerate(common):
        a, b = np.delete(Ca[i], i), np.delete(Cb[i], i)
        na = set(np.argsort(-a)[:k]); nb = set(np.argsort(-b)[:k])
        rows.append(dict(emotion=e, row_rho=spearmanr(a, b)[0], nn_overlap=len(na & nb) / k,
                         pc1_a=Za[i, 0], pc1_b=Zb[i, 0], pc2_a=Za[i, 1], pc2_b=Zb[i, 1]))
    return dict(n=len(common), RSA=round(rsa, 3), procrustes_disparity=round(disp, 3), cross_ARI=round(ari, 3)), \
           pd.DataFrame(rows).sort_values('row_rho')
