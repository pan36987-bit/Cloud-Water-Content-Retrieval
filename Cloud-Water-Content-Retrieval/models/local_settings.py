"""Defaults transcribed from audited ggggg.py, separate from data paths."""

SEED = 42
N_FOLDS_STACK = 3
META_RIDGE_ALPHA = 1.0
RF_STRONG_PARAMS = dict(
    n_estimators=300,
    max_depth=18,
    min_samples_leaf=2,
    min_samples_split=4,
    max_features="sqrt",
    n_jobs=1,
    max_samples=0.6,
    random_state=42,
)
ET_STRONG_PARAMS = dict(RF_STRONG_PARAMS, bootstrap=True)
RF_SMALL_PARAMS = dict(
    n_estimators=120,
    max_depth=10,
    min_samples_leaf=6,
    min_samples_split=10,
    max_features="sqrt",
    n_jobs=1,
    random_state=42,
)
HGB_PARAMS = dict(
    loss="squared_error",
    learning_rate=0.06,
    max_depth=6,
    max_leaf_nodes=64,
    min_samples_leaf=30,
    l2_regularization=0.001,
    max_bins=255,
    early_stopping=True,
    validation_fraction=0.12,
    n_iter_no_change=20,
    random_state=42,
)
VCR_EPOCHS = 18
VCR_BATCH = 24
VCR_LR = 0.002
VCR_CHANNELS = 64
VCR_DROPOUT = 0.1
VCR_SMOOTH_LAMBDA = 0.12
VCR_HUBER_BETA = 0.03
VCR_GRAD_CLIP = 2.0
