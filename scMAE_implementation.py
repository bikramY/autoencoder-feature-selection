"""
  scMAE: Masked Autoencoder for Single-cell RNA-seq Clustering
  Implementation from scratch based on:
    Fang et al. (2024) "scMAE: a masked autoencoder for single-cell
    RNA-seq clustering" Bioinformatics, 40(1):btae020
    DOI: 10.1093/bioinformatics/btae020

  Official source: https://zenodo.org/records/10465991
  Paper (PMC):     https://pmc.ncbi.nlm.nih.gov/articles/PMC10832357/

  DATASET — "Baron Human" (pancreatic single-cell RNA-seq)
  
"""

# ── stdlib ──────────────────────────────────────────────────────────────────
import os, sys, warnings, logging, urllib.request
from pathlib import Path

# ── third-party ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    homogeneity_score,
)

try:
    import scanpy as sc
    import anndata as ad
    SCANPY = True
except ImportError:
    SCANPY = False
    warnings.warn("scanpy/anndata not found — UMAP visualisation disabled.")

try:
    import umap as umap_lib
    UMAP_OK = True
except ImportError:
    UMAP_OK = False
    warnings.warn("umap-learn not found — falling back to PCA for 2-D plot.")

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


#  0.  CONFIGURATION  

class Config:
    # ── I/O
    OUT_DIR      = Path("./scMAE_outputs")
    DATA_DIR     = Path("./scMAE_data")
    MODEL_PATH   = Path("./scMAE_outputs/scMAE_model.pt")

    # ── Pre-processing
    N_TOP_GENES  = 2000        # highly-variable genes to keep
    BATCH_SIZE   = 128

    # ── Architecture (Table 1 in paper)
    ENCODER_DIMS = [256, 64]   # hidden → latent
    LATENT_DIM   = 64
    MASK_RATIO   = 0.15        # fraction of genes masked per cell

    # ── Training
    EPOCHS       = 100
    LR           = 1e-3
    WEIGHT_DECAY = 1e-5
    LAMBDA_MASK  = 0.5         # weight for mask-prediction loss

    # ── Clustering
    N_CLUSTERS   = None        # None → inferred from data 

    # ── Reproducibility
    SEED         = 42

CFG = Config()
CFG.OUT_DIR.mkdir(parents=True, exist_ok=True)
CFG.DATA_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(CFG.SEED)
np.random.seed(CFG.SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Using device: {DEVICE}")



#  1.  DATA DOWNLOAD & PRE-PROCESSING


# -- Baron Human pancreatic scRNA-seq dataset (open access) --
BARON_URL = (
    "https://figshare.com/ndownloader/files/14857713"   # baron_human.h5ad (~20 MB)
)
BARON_PATH = CFG.DATA_DIR / "baron_human.h5ad"

# Fallback CSV URLs (Haber et al. small intestine, ~2 MB, much smaller)
HABER_COUNTS_URL = (
    "https://raw.githubusercontent.com/theislab/scanpy_usage/"
    "master/170505_seurat/data/pbmc3k_raw.h5ad"
)


def download_file(url: str, dest: Path) -> bool:
    """Download url → dest; return True on success."""
    log.info(f"Downloading {dest.name} …")
    try:
        urllib.request.urlretrieve(url, dest)
        log.info(f"  Saved to {dest}")
        return True
    except Exception as e:
        log.warning(f"  Download failed: {e}")
        return False


def load_baron_h5ad() -> "ad.AnnData":
    """Load Baron Human dataset; download if absent."""
    if not BARON_PATH.exists():
        ok = download_file(BARON_URL, BARON_PATH)
        if not ok:
            raise RuntimeError(
                "Could not download Baron Human dataset.\n"
                "Manual download: https://figshare.com/articles/dataset/"
                "ScRNA-seq_benchmark_datasets/13397966\n"
                "Place baron_human.h5ad in ./scMAE_data/"
            )
    adata = sc.read_h5ad(BARON_PATH)
    log.info(f"Loaded AnnData: {adata.shape[0]} cells × {adata.shape[1]} genes")
    return adata


def make_synthetic_data(n_cells: int = 2000, n_genes: int = 3000,
                        n_types: int = 8) -> "ad.AnnData":
    """
    Generate a synthetic scRNA-seq-like dataset when no real data is available.
    Each 'cell type' has a distinct set of highly expressed genes.
    """
    log.info("Generating synthetic scRNA-seq data …")
    rng = np.random.default_rng(CFG.SEED)
    labels = rng.integers(0, n_types, size=n_cells)

    # Base expression: negative-binomial-like counts
    X = rng.negative_binomial(1, 0.5, size=(n_cells, n_genes)).astype(np.float32)

    # Add cell-type-specific signal
    genes_per_type = n_genes // n_types
    for t in range(n_types):
        mask = labels == t
        start = t * genes_per_type
        end   = start + genes_per_type
        X[np.ix_(mask, range(start, end))] += rng.integers(5, 20,
                                                size=(mask.sum(), genes_per_type))

    gene_names = [f"Gene_{i:04d}" for i in range(n_genes)]
    cell_names = [f"Cell_{i:05d}" for i in range(n_cells)]
    cell_types = [f"CellType_{t}" for t in labels]

    if SCANPY:
        adata = ad.AnnData(
            X=X,
            obs=pd.DataFrame({"cell_type": cell_types}, index=cell_names),
            var=pd.DataFrame(index=gene_names),
        )
    else:
        # Return a simple namespace
        from types import SimpleNamespace
        adata = SimpleNamespace(X=X, obs=pd.DataFrame({"cell_type": cell_types}),
                                var=pd.DataFrame(index=gene_names),
                                shape=X.shape)
    log.info(f"Synthetic data: {n_cells} cells × {n_genes} genes, "
             f"{n_types} cell types")
    return adata


def preprocess(adata) -> tuple:
    """
    Standard scRNA-seq preprocessing pipeline:
      1. Filter cells / genes with very low counts
      2. Normalise to 10 000 counts per cell
      3. Log1p transform
      4. Select highly variable genes
      5. Scale to zero mean / unit variance
    Returns (X_tensor, gene_names, labels_array).
    """
    if not SCANPY:
        # Minimal preprocessing without scanpy
        X = adata.X.astype(np.float32)
        X = np.log1p(X / (X.sum(1, keepdims=True) + 1e-6) * 1e4)
        labels = adata.obs["cell_type"].values if "cell_type" in adata.obs else None
        gene_names = list(adata.var.index)
        return torch.tensor(X, dtype=torch.float32), gene_names, labels

    log.info("Pre-processing …")
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)

    # Normalise
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Highly variable genes
    n_hvg = min(CFG.N_TOP_GENES, adata.shape[1])
    sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor="seurat_v3",
                                 span=1.0)
    # Some AnnData versions mark fewer than n_hvg — keep all if needed
    if adata.var["highly_variable"].sum() < 100:
        log.warning("Too few HVGs detected; keeping all genes.")
        adata.var["highly_variable"] = True

    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata, max_value=10)

    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = X.astype(np.float32)

    gene_names = list(adata.var_names)
    labels = adata.obs["cell_type"].values if "cell_type" in adata.obs.columns else None

    log.info(f"After preprocessing: {X.shape[0]} cells × {X.shape[1]} genes")
    return torch.tensor(X, dtype=torch.float32), gene_names, labels



#  2.  MODEL ARCHITECTURE


class MaskedAutoencoder(nn.Module):
    """
    scMAE architecture (Figure 1 in Fang et al. 2024):

      Input X  ──mask──►  X̃  (corrupted)
                              │
                          Encoder  (FC layers + BN + ReLU)
                              │
                          Embedding E  (latent_dim)
                         /         \\
                    Decoder          MaskPredictor
                       │                  │
                  X̂ (recon)       m̂ ∈ {0,1}^d (was gene masked?)

    Loss = MSE(X, X̂) + λ·BCE(m, m̂)
    """

    def __init__(self, input_dim: int):
        super().__init__()
        dims = [input_dim] + CFG.ENCODER_DIMS

        # ── Encoder
        enc_layers = []
        for i in range(len(dims) - 1):
            enc_layers += [
                nn.Linear(dims[i], dims[i + 1]),
                nn.BatchNorm1d(dims[i + 1]),
                nn.ReLU(),
                nn.Dropout(0.1),
            ]
        self.encoder = nn.Sequential(*enc_layers)

        # ── Decoder (mirrors encoder)
        dec_dims = list(reversed(dims))
        dec_layers = []
        for i in range(len(dec_dims) - 1):
            dec_layers.append(nn.Linear(dec_dims[i], dec_dims[i + 1]))
            if i < len(dec_dims) - 2:
                dec_layers += [nn.BatchNorm1d(dec_dims[i + 1]), nn.ReLU()]
        self.decoder = nn.Sequential(*dec_layers)

        # ── Mask Predictor  (predicts which genes were masked)
        self.mask_predictor = nn.Sequential(
            nn.Linear(CFG.LATENT_DIM, CFG.LATENT_DIM),
            nn.ReLU(),
            nn.Linear(CFG.LATENT_DIM, input_dim),
            nn.Sigmoid(),
        )

 
    def mask_input(self, x: torch.Tensor):
        """
        Randomly replace MASK_RATIO fraction of gene values with the
        column mean (a learnable "MASK" token approximation for tabular data).
        Returns (x_masked, mask) where mask=1 means the gene was replaced.
        """
        mask = (torch.rand_like(x) < CFG.MASK_RATIO).float()
        col_means = x.mean(dim=0, keepdim=True).expand_as(x)
        x_masked = x * (1 - mask) + col_means * mask
        return x_masked, mask

    # 
    def forward(self, x: torch.Tensor):
        x_masked, mask = self.mask_input(x)

        # Encode corrupted input
        z = self.encoder(x_masked)                  # (B, latent_dim)

        # Reconstruct original expression
        x_hat = self.decoder(z)                     # (B, input_dim)

        # Predict which genes were masked
        mask_pred = self.mask_predictor(z)          # (B, input_dim) ∈ (0,1)

        return x_hat, mask_pred, mask, z

   
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Inference-time encoding (no masking)."""
        with torch.no_grad():
            return self.encoder(x)



#  3.  TRAINING LOOP


def scmae_loss(x, x_hat, mask_pred, mask, lam=CFG.LAMBDA_MASK):
    """
    ℒ = ||X − X̂||² + λ · BCE(m, m̂)
    Only the masked positions contribute to the reconstruction loss,
    following the MAE paradigm.
    """
    # Reconstruction loss on masked positions only
    recon_loss = F.mse_loss(x_hat * mask, x * mask, reduction="sum")
    recon_loss = recon_loss / (mask.sum() + 1e-8)

    # Mask-prediction (binary cross entropy)
    mask_loss = F.binary_cross_entropy(mask_pred, mask, reduction="mean")

    return recon_loss + lam * mask_loss, recon_loss.item(), mask_loss.item()


def train(model: nn.Module, loader: DataLoader) -> list:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=CFG.LR,
                           weight_decay=CFG.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG.EPOCHS)
    history = []

    for epoch in range(1, CFG.EPOCHS + 1):
        epoch_loss = 0.0
        for (x_batch,) in loader:
            x_batch = x_batch.to(DEVICE)
            opt.zero_grad()
            x_hat, mask_pred, mask, _ = model(x_batch)
            loss, r, m = scmae_loss(x_batch, x_hat, mask_pred, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg = epoch_loss / len(loader)
        history.append(avg)

        if epoch % 10 == 0 or epoch == 1:
            log.info(f"Epoch {epoch:3d}/{CFG.EPOCHS}  loss={avg:.4f}  "
                     f"lr={scheduler.get_last_lr()[0]:.2e}")

    return history



#  4.  CLUSTERING


def get_embeddings(model: nn.Module, X_tensor: torch.Tensor) -> np.ndarray:
    model.eval()
    all_z = []
    loader = DataLoader(TensorDataset(X_tensor), batch_size=512, shuffle=False)
    with torch.no_grad():
        for (x,) in loader:
            z = model.encode(x.to(DEVICE))
            all_z.append(z.cpu().numpy())
    return np.vstack(all_z)


def cluster_cells(embeddings: np.ndarray, n_clusters: int) -> np.ndarray:
    log.info(f"K-Means clustering  k={n_clusters} …")
    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=CFG.SEED)
    labels = km.fit_predict(embeddings)
    return labels


def evaluate_clustering(pred: np.ndarray, true_labels) -> dict:
    if true_labels is None:
        return {}
    le = LabelEncoder()
    true_enc = le.fit_transform(true_labels)
    nmi = normalized_mutual_info_score(true_enc, pred)
    ari = adjusted_rand_score(true_enc, pred)
    hom = homogeneity_score(true_enc, pred)
    metrics = {"NMI": round(nmi, 4), "ARI": round(ari, 4),
               "Homogeneity": round(hom, 4)}
    log.info("Clustering metrics: " +
             "  ".join(f"{k}={v}" for k, v in metrics.items()))
    return metrics



#  5.  FEATURE IMPORTANCE


def compute_feature_importance(model: nn.Module,
                                X_tensor: torch.Tensor,
                                gene_names: list) -> pd.DataFrame:
    """
    Importance of gene i  =  ∂ℒ/∂x_i   (reconstruction sensitivity)
    As described in the paper's feature selection mechanism.

    We average |gradient| over all cells to get a stable ranking.
    """
    log.info("Computing feature importances via reconstruction sensitivity …")
    model.eval()
    X_tensor = X_tensor.to(DEVICE).requires_grad_(True)

    # Forward pass (no masking for importance — use clean reconstruction)
    z = model.encoder(X_tensor)
    x_hat = model.decoder(z)
    loss = F.mse_loss(x_hat, X_tensor.detach(), reduction="mean")
    loss.backward()

    importance = X_tensor.grad.abs().mean(dim=0).cpu().detach().numpy()

    df = pd.DataFrame({
        "gene": gene_names,
        "importance": importance,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df



#  6.  VISUALISATION


def plot_training_loss(history: list):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history, lw=2, color="#2196F3")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("scMAE Training Loss")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(CFG.OUT_DIR / "training_loss.png", dpi=150)
    plt.close()
    log.info("Saved training_loss.png")


def make_2d_embedding(embeddings: np.ndarray) -> np.ndarray:
    if UMAP_OK:
        log.info("Computing UMAP 2-D projection …")
        reducer = umap_lib.UMAP(n_components=2, random_state=CFG.SEED,
                                n_neighbors=30, min_dist=0.3)
        return reducer.fit_transform(embeddings)
    else:
        log.info("Computing PCA 2-D projection (umap-learn not installed) …")
        from sklearn.decomposition import PCA
        return PCA(n_components=2, random_state=CFG.SEED).fit_transform(embeddings)


def plot_umap(coords_2d: np.ndarray, labels: np.ndarray, title: str,
              fname: str, palette: str = "tab20"):
    unique = np.unique(labels)
    cmap = plt.get_cmap(palette, len(unique))
    color_map = {lab: cmap(i) for i, lab in enumerate(unique)}
    colors = [color_map[l] for l in labels]

    fig, ax = plt.subplots(figsize=(8, 6))
    for lab in unique:
        idx = labels == lab
        ax.scatter(coords_2d[idx, 0], coords_2d[idx, 1],
                   c=[color_map[lab]], s=6, alpha=0.7, label=str(lab))
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("UMAP-1" if UMAP_OK else "PC-1")
    ax.set_ylabel("UMAP-2" if UMAP_OK else "PC-2")
    ax.legend(markerscale=2.5, bbox_to_anchor=(1.01, 1), loc="upper left",
              fontsize=7, ncol=1 + len(unique) // 20)
    plt.tight_layout()
    fig.savefig(CFG.OUT_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved {fname}")


def plot_feature_importance(df: pd.DataFrame, top_n: int = 30):
    top = df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top["gene"][::-1], top["importance"][::-1],
                   color=sns.color_palette("Blues_r", top_n))
    ax.set_xlabel("Reconstruction Sensitivity (mean |∂ℒ/∂x|)")
    ax.set_title(f"scMAE Feature Importance — Top {top_n} Genes")
    plt.tight_layout()
    fig.savefig(CFG.OUT_DIR / "feature_importance.png", dpi=150)
    plt.close()
    log.info("Saved feature_importance.png")



#  7.  MAIN PIPELINE


def main():
    log.info("=" * 65)
    log.info("  scMAE — Single-cell Masked Autoencoder")
    log.info("=" * 65)

    # ── 7a. Load data
    adata = None
    if SCANPY:
        try:
            adata = load_baron_h5ad()
        except Exception as e:
            log.warning(f"Could not load real dataset ({e}). "
                        "Using synthetic data instead.")
    if adata is None:
        adata = make_synthetic_data()

    X_tensor, gene_names, true_labels = preprocess(adata)
    input_dim = X_tensor.shape[1]
    n_cells = X_tensor.shape[0]

    log.info(f"Final input matrix: {n_cells} × {input_dim}")

    # Infer number of clusters
    if CFG.N_CLUSTERS is None:
        if true_labels is not None:
            n_clusters = len(np.unique(true_labels))
        else:
            n_clusters = 8   # sensible default
    else:
        n_clusters = CFG.N_CLUSTERS
    log.info(f"Number of clusters: {n_clusters}")

    # ── 7b. DataLoader
    dataset = TensorDataset(X_tensor)
    loader  = DataLoader(dataset, batch_size=CFG.BATCH_SIZE, shuffle=True,
                         drop_last=False)

    # ── 7c. Build & train model
    model = MaskedAutoencoder(input_dim=input_dim).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model: {n_params:,} trainable parameters")

    history = train(model, loader)
    torch.save(model.state_dict(), CFG.MODEL_PATH)
    log.info(f"Model saved to {CFG.MODEL_PATH}")

    # ── 7d. Get cell embeddings 
    embeddings = get_embeddings(model, X_tensor)       # (n_cells, latent_dim)
    np.save(CFG.OUT_DIR / "latent_embeddings.npy", embeddings)
    log.info(f"Latent embeddings shape: {embeddings.shape}")

    # ── 7e. Cluster 
    pred_labels = cluster_cells(embeddings, n_clusters)
    metrics = evaluate_clustering(pred_labels, true_labels)

    # ── 7f. 2-D projection for plots 
    coords_2d = make_2d_embedding(embeddings)

    plot_umap(coords_2d, pred_labels,
              "scMAE — Predicted Clusters",
              "umap_clustering.png")

    if true_labels is not None:
        plot_umap(coords_2d, true_labels,
                  "scMAE — Ground-truth Cell Types",
                  "umap_true_labels.png")

    # ── 7g. Feature importance 
    importance_df = compute_feature_importance(model, X_tensor.clone(), gene_names)
    importance_df.to_csv(CFG.OUT_DIR / "feature_importance.csv", index=False)
    plot_feature_importance(importance_df)

    # ── 7h. Training curve 
    plot_training_loss(history)

    # ── 7i. Summary 
    log.info("=" * 65)
    log.info("  DONE — outputs written to: " + str(CFG.OUT_DIR))
    log.info("=" * 65)
    log.info("  Files:")
    for f in sorted(CFG.OUT_DIR.iterdir()):
        log.info(f"    {f.name}")
    if metrics:
        log.info("  Clustering evaluation:")
        for k, v in metrics.items():
            log.info(f"    {k}: {v}")

    # 7j. Top-10 important genes
    log.info("  Top-10 most important genes:")
    for _, row in importance_df.head(10).iterrows():
        log.info(f"    #{int(row['rank']):4d}  {row['gene']:<20s}  "
                 f"importance={row['importance']:.4f}")




if __name__ == "__main__":
    main()
