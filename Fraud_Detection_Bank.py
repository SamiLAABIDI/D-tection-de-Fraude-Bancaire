# ============================================================
# DÉTECTION D'ANOMALIES - TRANSACTIONS BANCAIRES
# Modèles : Isolation Forest | Local Outlier Factor | DBSCAN
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# ── 1. CHARGEMENT ET PRÉPARATION DES DONNÉES ──────────────────
df = pd.read_csv("C:\\Users\\msi\\Desktop\\projet power bi\\fomation imen 25032026\\transactions.csv", sep=";")
print("Shape:", df.shape)
print(df.head())

# Nettoyage des colonnes
df.columns = df.columns.str.strip()

# Parsing de la date
df['TransactionDate'] = pd.to_datetime(df['TransactionDate'], dayfirst=True, errors='coerce')
df['Hour']   = df['TransactionDate'].dt.hour
df['Month']  = df['TransactionDate'].dt.month
df['DayOfWeek'] = df['TransactionDate'].dt.dayofweek

# Encodage des variables catégorielles
cat_cols = ['TransactionType', 'Location', 'Channel', 'CustomerOccupation']
le = LabelEncoder()
for col in cat_cols:
    if col in df.columns:
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))

# Features numériques
feature_cols = ['TransactionAmount', 'CustomerAge', 'Hour', 'Month', 'DayOfWeek'] + \
               [c + '_enc' for c in cat_cols if c + '_enc' in df.columns]

X_raw = df[feature_cols].fillna(0)

# Normalisation
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

print(f"\n✅ {X.shape[0]} transactions | {X.shape[1]} features utilisées")


# ── 2. MODÈLE 1 : ISOLATION FOREST ────────────────────────────
print("\n🌲 Entraînement Isolation Forest...")
iso = IsolationForest(
    n_estimators=200,
    contamination=0.05,   # hypothèse : 5% d'anomalies
    random_state=42,
    n_jobs=-1
)
df['IF_score']  = iso.fit_predict(X)           # -1 = anomalie, 1 = normal
df['IF_raw']    = iso.decision_function(X)     # score brut (plus bas = plus anormal)
df['IF_anomaly'] = (df['IF_score'] == -1).astype(int)

n_if = df['IF_anomaly'].sum()
print(f"   Anomalies détectées : {n_if} ({n_if/len(df)*100:.2f}%)")


# ── 3. MODÈLE 2 : LOCAL OUTLIER FACTOR ────────────────────────
print("\n🔍 Entraînement Local Outlier Factor...")
lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.05,
    n_jobs=-1
)
df['LOF_score']   = lof.fit_predict(X)         # -1 = anomalie
df['LOF_raw']     = lof.negative_outlier_factor_
df['LOF_anomaly'] = (df['LOF_score'] == -1).astype(int)

n_lof = df['LOF_anomaly'].sum()
print(f"   Anomalies détectées : {n_lof} ({n_lof/len(df)*100:.2f}%)")


# ── 4. MODÈLE 3 : DBSCAN ──────────────────────────────────────
print("\n📍 Entraînement DBSCAN...")

# Sur grand dataset, on réduit d'abord avec PCA
pca = PCA(n_components=5, random_state=42)
X_pca = pca.fit_transform(X)
print(f"   Variance expliquée (5 composantes) : {pca.explained_variance_ratio_.sum()*100:.1f}%")

# Sous-échantillonnage si > 50k lignes pour DBSCAN (coût O(n²))
N_MAX = 50_000
if len(X_pca) > N_MAX:
    idx_sample = np.random.choice(len(X_pca), N_MAX, replace=False)
    X_dbscan   = X_pca[idx_sample]
    print(f"   Sous-échantillonnage : {N_MAX} lignes utilisées")
else:
    idx_sample = np.arange(len(X_pca))
    X_dbscan   = X_pca

dbscan = DBSCAN(eps=1.5, min_samples=10, n_jobs=-1)
labels = dbscan.fit_predict(X_dbscan)

# -1 dans DBSCAN = bruit = anomalie
df['DBSCAN_label']   = -2  # valeur par défaut (non échantillonné)
df.loc[df.index[idx_sample], 'DBSCAN_label'] = labels
df['DBSCAN_anomaly'] = (df['DBSCAN_label'] == -1).astype(int)

n_dbscan = (labels == -1).sum()
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
print(f"   Clusters trouvés   : {n_clusters}")
print(f"   Anomalies (bruit)  : {n_dbscan} ({n_dbscan/len(X_dbscan)*100:.2f}%)")


# ── 5. CONSENSUS : VOTES ──────────────────────────────────────
df['votes'] = df['IF_anomaly'] + df['LOF_anomaly'] + df['DBSCAN_anomaly']
df['consensus_anomaly'] = (df['votes'] >= 2).astype(int)  # ≥ 2 modèles d'accord

n_consensus = df['consensus_anomaly'].sum()
print(f"\n🗳️  Anomalies consensus (≥2 modèles) : {n_consensus} ({n_consensus/len(df)*100:.2f}%)")


# ── 6. VISUALISATIONS ─────────────────────────────────────────
fig = plt.figure(figsize=(20, 18))
fig.patch.set_facecolor('#ffffff')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

COLORS = {
    'normal':  '#3fb950',
    'anomaly': '#f85149',
    'bg':      '#161b22',
    'text':    '#000F89',
    'accent':  '#58a6ff',
    'IF':      '#79c0ff',
    'LOF':     '#ffa657',
    'DBSCAN':  '#d2a8ff',
    'consensus':'#f85149',
}

def style_ax(ax, title):
    ax.set_facecolor(COLORS['bg'])
    ax.set_title(title, color=COLORS['text'], fontsize=11, fontweight='bold', pad=10)
    ax.tick_params(colors=COLORS['text'], labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')

# ── PCA 2D pour scatter
pca2 = PCA(n_components=2, random_state=42)
X2   = pca2.fit_transform(X[:N_MAX] if len(X) > N_MAX else X)
idx2 = idx_sample if len(X) > N_MAX else np.arange(len(X))

def scatter_model(ax, anomaly_flags, title, color):
    mask = anomaly_flags.values[idx2].astype(bool)
    ax.scatter(X2[~mask, 0], X2[~mask, 1], c=COLORS['normal'],  s=2, alpha=0.3, label='Normal')
    ax.scatter(X2[mask,  0], X2[mask,  1], c=color,             s=8, alpha=0.8, label='Anomalie')
    style_ax(ax, title)
    ax.legend(fontsize=7, facecolor='#ffffff', labelcolor=COLORS['text'], markerscale=3)

# Scatter IF
ax1 = fig.add_subplot(gs[0, 0])
scatter_model(ax1, df['IF_anomaly'], '🌲 Isolation Forest — PCA 2D', COLORS['IF'])

# Scatter LOF
ax2 = fig.add_subplot(gs[0, 1])
scatter_model(ax2, df['LOF_anomaly'], '🔍 Local Outlier Factor — PCA 2D ', COLORS['LOF'])

# Scatter DBSCAN
ax3 = fig.add_subplot(gs[0, 2])
scatter_model(ax3, df['DBSCAN_anomaly'], '📍 DBSCAN — PCA 2D', COLORS['DBSCAN'])

# ── Distribution des montants
ax4 = fig.add_subplot(gs[1, 0])
ax4.hist(df.loc[df['IF_anomaly']==0, 'TransactionAmount'], bins=60,
         color=COLORS['normal'], alpha=0.6, label='Normal', density=True)
ax4.hist(df.loc[df['IF_anomaly']==1, 'TransactionAmount'], bins=60,
         color=COLORS['IF'], alpha=0.8, label='Anomalie', density=True)
style_ax(ax4, '🌲 IF — Distribution Montants')
ax4.set_xlabel('Montant', color=COLORS['text'], fontsize=8)
ax4.legend(fontsize=7, facecolor='#ffffff', labelcolor=COLORS['text'])

ax5 = fig.add_subplot(gs[1, 1])
ax5.hist(df.loc[df['LOF_anomaly']==0, 'TransactionAmount'], bins=60,
         color=COLORS['normal'], alpha=0.6, label='Normal', density=True)
ax5.hist(df.loc[df['LOF_anomaly']==1, 'TransactionAmount'], bins=60,
         color=COLORS['LOF'], alpha=0.8, label='Anomalie', density=True)
style_ax(ax5, '🔍 LOF — Distribution Montants')
ax5.set_xlabel('Montant', color=COLORS['text'], fontsize=8)
ax5.legend(fontsize=7, facecolor='#ffffff', labelcolor=COLORS['text'])

ax6 = fig.add_subplot(gs[1, 2])
ax6.hist(df.loc[df['DBSCAN_anomaly']==0, 'TransactionAmount'], bins=60,
         color=COLORS['normal'], alpha=0.6, label='Normal', density=True)
ax6.hist(df.loc[df['DBSCAN_anomaly']==1, 'TransactionAmount'], bins=60,
         color=COLORS['DBSCAN'], alpha=0.8, label='Anomalie', density=True)
style_ax(ax6, '📍 DBSCAN — Distribution Montants')
ax6.set_xlabel('Montant', color=COLORS['text'], fontsize=8)
ax6.legend(fontsize=7, facecolor='#ffffff', labelcolor=COLORS['text'])

# ── Anomalies par heure
ax7 = fig.add_subplot(gs[2, 0])
for model, col, c in [('IF', 'IF_anomaly', COLORS['IF']),
                       ('LOF', 'LOF_anomaly', COLORS['LOF']),
                       ('DBSCAN', 'DBSCAN_anomaly', COLORS['DBSCAN'])]:
    hourly = df.groupby('Hour')[col].mean() * 100
    ax7.plot(hourly.index, hourly.values, color=c, label=model, linewidth=2, marker='o', markersize=3)
style_ax(ax7, '⏰ % Anomalies par Heure')
ax7.set_xlabel('Heure', color=COLORS['text'], fontsize=8)
ax7.set_ylabel('%', color=COLORS['text'], fontsize=8)
ax7.legend(fontsize=7, facecolor='#ffffff', labelcolor=COLORS['text'])

# ── Votes consensus
ax8 = fig.add_subplot(gs[2, 1])
vote_counts = df['votes'].value_counts().sort_index()
bars = ax8.bar(vote_counts.index, vote_counts.values,
               color=[COLORS['normal'], COLORS['accent'], COLORS['LOF'], COLORS['anomaly']][:len(vote_counts)],
               edgecolor='#30363d', linewidth=0.5)
for bar, val in zip(bars, vote_counts.values):
    ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
             f'{val:,}', ha='center', va='bottom', color=COLORS['text'], fontsize=8)
style_ax(ax8, '🗳️ Votes Consensus (0–3 modèles)')
ax8.set_xlabel('Nombre de modèles détectant une anomalie', color=COLORS['text'], fontsize=8)
ax8.set_ylabel('Transactions', color=COLORS['text'], fontsize=8)
ax8.set_xticks([0,1,2,3])
ax8.set_xticklabels(['0\n(normal)', '1 modèle', '2 modèles', '3 modèles'], color=COLORS['text'], fontsize=8)

# ── Résumé
ax9 = fig.add_subplot(gs[2, 2])
ax9.set_facecolor(COLORS['bg'])
ax9.axis('off')
style_ax(ax9, '📊 Résumé Comparatif')

summary_data = {
    'Modèle':       ['Isolation Forest', 'LOF', 'DBSCAN', 'Consensus (≥2)'],
    'Anomalies':    [df['IF_anomaly'].sum(), df['LOF_anomaly'].sum(),
                     df['DBSCAN_anomaly'].sum(), df['consensus_anomaly'].sum()],
    'couleur':      [COLORS['IF'], COLORS['LOF'], COLORS['DBSCAN'], COLORS['consensus']]
}

y_pos = 0.85
for model, n, c in zip(summary_data['Modèle'], summary_data['Anomalies'], summary_data['couleur']):
    pct = n / len(df) * 100
    ax9.text(0.05, y_pos, f'● {model}', color=c, fontsize=10, fontweight='bold',
             transform=ax9.transAxes)
    ax9.text(0.65, y_pos, f'{n:,}  ({pct:.2f}%)', color=COLORS['text'], fontsize=9,
             transform=ax9.transAxes)
    y_pos -= 0.18

ax9.text(0.05, 0.12, f'Total transactions : {len(df):,}', color='#2A2F23', fontsize=9,
         transform=ax9.transAxes)

# Titre global
fig.suptitle('DÉTECTION D\'ANOMALIES — TRANSACTIONS BANCAIRES',
             color=COLORS['text'], fontsize=16, fontweight='bold', y=0.98,
             fontfamily='monospace')

plt.savefig('anomaly_detection_results.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.show()
print("\n✅ Figure sauvegardée : anomaly_detection_results.png")


# ── 7. EXPORT DES RÉSULTATS ───────────────────────────────────
output_cols = ['TransactionID', 'AccountID', 'TransactionAmount', 'TransactionDate',
               'TransactionType', 'Location', 'Channel',
               'IF_anomaly', 'LOF_anomaly', 'DBSCAN_anomaly', 'votes', 'consensus_anomaly']
output_cols = [c for c in output_cols if c in df.columns]

df_anomalies = df[df['consensus_anomaly'] == 1][output_cols]
df_anomalies.to_csv("anomalies_consensus.csv", index=False)
print(f"\n📁 Fichier exporté : anomalies_consensus.csv ({len(df_anomalies)} lignes)")

# Aperçu des anomalies consensus
print("\n🔎 Aperçu des anomalies (consensus ≥ 2 modèles) :")
print(df_anomalies.head(10).to_string(index=False))