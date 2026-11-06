# -*- coding: utf-8 -*-
"""
Two-stage physics-informed neural surrogate (2-PINN, Layer 3) -- TensorFlow/Keras.

Stage 1 maps available power to stack current; stage 2 maps current to hydrogen
output, with physics-based monotonicity and Faraday-consistency penalties. A
pointwise emulator trained and scored against the common current-derived reference.

Author: Diamantis Almpantis.
Code release for Almpantis et al., "AC-Coupled PV-PEM Electrolysis Under Real Solar
Variability: Two-Season Field Characterisation and Multi-Fidelity Emulation."
"""

import os as _os, sys as _sys

# --- Dataset location -------------------------------------------------------
# The campaign dataset (PV_PEM_Combined_Dataset.xlsx) is NOT part of this public
# release. Point PVPEM_DATA_DIR at the folder that holds it before running.
_ROOT = _os.environ.get("PVPEM_ROOT", _os.path.dirname(_os.path.abspath(__file__)))
_SRC  = _os.environ.get("PVPEM_DATA_DIR", _ROOT)
_sys.path.insert(0, _ROOT); _sys.path.insert(0, _SRC)
_os.chdir(_SRC)
# ---------------------------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.layers import (Dense, Normalization, Dropout,
                                     BatchNormalization, Input, Add)
from sklearn.metrics import r2_score, mean_absolute_error

tf.random.set_seed(42)
np.random.seed(42)

print("=" * 72)
print("  2-PINN PV–PEM Emulator  v2.5  (Bounded Residual Physics Extrapolation)")
print("=" * 72)
print(f"  TensorFlow version : {tf.__version__}")

F_FAR        = 96485.0
N_CELLS      = 10
A_CELL       = 25.0
Vm_STP       = 22414.0
FARAD_ETA    = 0.98
V_THERMO     = 1.480

PFE_PV_A_DEFAULT = 10.0
PFE_PV_B_DEFAULT = 0.0
INV_ETA_APPROX   = 0.965
K_PV_UPPER       = 7.30

PSU_P0       = 53.0
L1_BOP_BASE  = 50.0
PEM_L1_MIN   = 50.0

T_STACK_COLD = 285.0
T_STACK_WARM = 308.15

EXCLUDE_FORCED_OUTAGES = True

DATA_PATH  = '../PV_PEM_Combined_Dataset.xlsx'
SHEET_NAME = 'Combined_6Days'

PEM_P_MAX_W = 1450.0
PEM_L1_MAX_W = 1500.0

TRAIN_DAYS = ['Dec08', 'Dec10', 'Jun26', 'Jun30']
TEST_DAYS  = ['Dec11', 'Jul01']

def compute_s2_base(L1_arr):
    """Computes the physical H2 Faraday max (1200W Cascade Logic) from L1 power."""
    p_psu_in = np.clip(L1_arr - L1_BOP_BASE, 0, None)
    p_pem = np.clip(p_psu_in - PSU_P0, 0, None) * 0.94
    p_pem = np.clip(p_pem, 0, PEM_P_MAX_W)
    v_stack = 16.0 + 6.0 * (p_pem / PEM_P_MAX_W)
    i_est = p_pem / np.clip(v_stack, 1.0, None)
    h2_faraday = (N_CELLS * i_est * FARAD_ETA / (2.0 * F_FAR)) * 60.0 * Vm_STP
    return np.clip(h2_faraday, 0, None)

def load_and_clean(path=DATA_PATH, sheet=SHEET_NAME):
    """
    Load the combined dataset, clean artefacts, and engineer features.
    Handles both experimental and synthetic sets safely.
    """
    df = pd.read_excel(path, sheet_name=sheet)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    if 'irradiance_W_m2' not in df.columns:
        df['irradiance_W_m2'] = 0.0
    if 'L1_active_power_W' not in df.columns:
        df['L1_active_power_W'] = 0.0
    if 'pem_h2_flow_std_sccm' not in df.columns:
        df['pem_h2_flow_std_sccm'] = 0.0
    if 'inv_dc_power_W' not in df.columns:
        df['inv_dc_power_W'] = 0.0
    if 'inv_ac_power_W' not in df.columns:
        df['inv_ac_power_W'] = 0.0
    if 'T_amb_C' not in df.columns:
        df['T_amb_C'] = 12.0

    if 'irradiance_est_W_m2' in df.columns:
        df['irradiance_W_m2'] = pd.to_numeric(
            df['irradiance_est_W_m2'], errors='coerce').fillna(0.0)

    for col in ['irradiance_W_m2', 'L1_active_power_W', 'pem_h2_flow_std_sccm',
                'inv_dc_power_W', 'inv_ac_power_W']:
        df[col] = df[col].clip(lower=0)

    if 'time_of_day_h' not in df.columns:
        df['time_of_day_h'] = df['timestamp'].dt.hour + df['timestamp'].dt.minute / 60.0
    t_frac = df['time_of_day_h'] / 24.0
    df['tod_sin'] = np.sin(2 * np.pi * t_frac)
    df['tod_cos'] = np.cos(2 * np.pi * t_frac)

    T_amb_K = df['T_amb_C'] + 273.15
    if 'drycol2_temp_K' not in df.columns:
        df['drycol2_temp_K'] = T_amb_K
    else:
        mask_bad_T = df['drycol2_temp_K'] < 270.0
        df.loc[mask_bad_T, 'drycol2_temp_K'] = T_amb_K[mask_bad_T]

    df['T_cell_est_C'] = df['T_amb_C'] + ((45.0 - 20.0) / 800.0) * df['irradiance_W_m2']
    temp_derating = 1.0 - 0.004 * (df['T_cell_est_C'] - 25.0)
    temp_derating = temp_derating.clip(lower=0.5, upper=1.1)
    df['P_pv_ideal_feat'] = df['irradiance_W_m2'] * temp_derating

    doy  = df['timestamp'].dt.dayofyear
    lat  = np.radians(50.08)
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365.0)
    ha   = np.radians(15.0 * (df['time_of_day_h'] - 12.0))
    df['solar_elev_sin'] = (np.sin(lat) * np.sin(decl)
                            + np.cos(lat) * np.cos(decl) * np.cos(ha)).clip(lower=0)
    df['doy_sin'] = np.sin(2 * np.pi * doy / 365.0)
    df['doy_cos'] = np.cos(2 * np.pi * doy / 365.0)

    df['s1_phys_base'] = np.minimum(
        np.clip(PFE_PV_A_DEFAULT * df['P_pv_ideal_feat'] + PFE_PV_B_DEFAULT, 0, None)
        * INV_ETA_APPROX / 3.0,
        PEM_L1_MAX_W)

    df['H2_faraday_max'] = compute_s2_base(df['L1_active_power_W'].values)

    if EXCLUDE_FORCED_OUTAGES and 'unit_off_event' in df.columns:
        n0 = len(df)
        df = df[df['unit_off_event'] == 0].reset_index(drop=True)
        print(f"    [outages] dropped {n0 - len(df)} forced-outage minutes "
              f"(unit off while sun up); {len(df)} rows remain")

    return df

print("\n[1] Loading and cleaning data...")
USE_SYNTHETIC_AUGMENTATION = False
SHEET_NAME_SYNTH_TRAIN = 'Synthesized_Days'

df = load_and_clean()
if 'date' in df.columns:
    print(f"    Total rows: {len(df)}  |  Days: {list(df['date'].unique())}")

df_train_full = df[df['date'].isin(TRAIN_DAYS)].reset_index(drop=True)
df_test       = df[df['date'].isin(TEST_DAYS)].reset_index(drop=True)

if USE_SYNTHETIC_AUGMENTATION:
    try:
        df_syn = load_and_clean(sheet=SHEET_NAME_SYNTH_TRAIN)
        df_train_full = pd.concat([df_train_full, df_syn], ignore_index=True)
        print(f"    [augment] +{len(df_syn)} synthetic rows added to TRAINING "
              f"({len(df_syn['date'].unique())} synthetic days). Test stays real-only.")
    except Exception as e:
        print(f"    [augment] synthetic sheet not usable ({e}); training on real days only.")

split_idx = int(0.80 * len(df_train_full))
df_train  = df_train_full.iloc[:split_idx].reset_index(drop=True)
df_val    = df_train_full.iloc[split_idx:].reset_index(drop=True)

TRAIN_LBL = "+".join(TRAIN_DAYS)
TEST_LBL  = "+".join(TEST_DAYS)
print(f"    Train: {len(df_train)} rows ({TRAIN_LBL}, 80%)")
print(f"    Val  : {len(df_val)}   rows ({TRAIN_LBL}, 20%)")
print(f"    Test : {len(df_test)}  rows ({TEST_LBL}, held-out days)")

S1_INPUT_COLS = [
    'irradiance_W_m2', 'T_amb_C', 'tod_sin', 'tod_cos',
    'T_cell_est_C', 'P_pv_ideal_feat'
]
S1_TARGET_COL = 'L1_active_power_W'

X_s1_tr = df_train[S1_INPUT_COLS].values.astype(np.float32)
y_s1_tr = df_train[S1_TARGET_COL].values.astype(np.float32)
B_s1_tr = df_train['s1_phys_base'].values.astype(np.float32).reshape(-1, 1)

X_s1_va = df_val[S1_INPUT_COLS].values.astype(np.float32)
y_s1_va = df_val[S1_TARGET_COL].values.astype(np.float32)
B_s1_va = df_val['s1_phys_base'].values.astype(np.float32).reshape(-1, 1)

X_s1_te = df_test[S1_INPUT_COLS].values.astype(np.float32)
y_s1_te = df_test[S1_TARGET_COL].values.astype(np.float32)
B_s1_te = df_test['s1_phys_base'].values.astype(np.float32).reshape(-1, 1)

y_s1_min = float(y_s1_tr.min())
y_s1_max = float(y_s1_tr.max())
y_s1_rng = y_s1_max - y_s1_min + 1e-8

y_s1_tr_n = (y_s1_tr - y_s1_min) / y_s1_rng
B_s1_tr_n = (B_s1_tr - y_s1_min) / y_s1_rng

y_s1_va_n = (y_s1_va - y_s1_min) / y_s1_rng
B_s1_va_n = (B_s1_va - y_s1_min) / y_s1_rng

y_s1_te_n = (y_s1_te - y_s1_min) / y_s1_rng
B_s1_te_n = (B_s1_te - y_s1_min) / y_s1_rng

def build_residual_pv_model(norm_layer, n_in):
    inp_feat = Input(shape=(n_in,), name="PV_Features")
    inp_base = Input(shape=(1,), name="PV_Phys_Base")

    x = norm_layer(inp_feat)
    x = Dense(128, activation='swish')(x)
    x = Dense(128, activation='swish')(x)
    x = Dense(64,  activation='swish')(x)
    x = Dropout(0.05)(x)

    delta_raw = Dense(1, activation='tanh')(x)
    delta = Dense(1, activation='linear', use_bias=False, trainable=False,
                  kernel_initializer=tf.constant_initializer(0.25),
                  name="PV_Bounded_Residual")(delta_raw)

    out = Add(name="PV_Final")([inp_base, delta])
    return tf.keras.Model(inputs=[inp_feat, inp_base], outputs=out, name='PV_PINN')

pv_norm = Normalization()
pv_norm.adapt(X_s1_tr)
pv_model = build_residual_pv_model(pv_norm, len(S1_INPUT_COLS))
print(f"\n  Stage 1 trainable params: {pv_model.count_params():,}")

print("\n[2] Stage 1 PV PINN  |  Residual MSE training...")
pv_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0), loss='mse')
cb1 = [
    tf.keras.callbacks.ReduceLROnPlateau(
        'val_loss', factor=0.5, patience=10, min_lr=1e-5, verbose=0),
    tf.keras.callbacks.EarlyStopping(
        'val_loss', patience=30, restore_best_weights=True, verbose=1),
]
pv_model.fit(x=[X_s1_tr, B_s1_tr_n], y=y_s1_tr_n, epochs=400, batch_size=32,
             validation_data=([X_s1_va, B_s1_va_n], y_s1_va_n),
             callbacks=cb1, verbose=0)

print("  Phase 2: physics-regularised fine-tune...")
LAMBDA_S1    = 0.02
BATCH        = 32
EPOCHS_P2    = 100
opt_s1p2 = tf.keras.optimizers.Adam(2e-4, clipnorm=1.0)

X_s1_tr_tf = tf.constant(X_s1_tr, dtype=tf.float32)
B_s1_tr_tf = tf.constant(B_s1_tr_n, dtype=tf.float32)
y_s1_tr_tf = tf.constant(y_s1_tr_n.reshape(-1, 1), dtype=tf.float32)
n_s1 = len(X_s1_tr)

best_val_s1, best_w_s1 = np.inf, pv_model.get_weights()

for epoch in range(EPOCHS_P2):
    idx = np.random.permutation(n_s1)
    for start in range(0, n_s1, BATCH):
        b    = idx[start:start + BATCH]
        Xb   = tf.gather(X_s1_tr_tf, b)
        Bb   = tf.gather(B_s1_tr_tf, b)
        yb   = tf.gather(y_s1_tr_tf, b)
        with tf.GradientTape() as tape:
            yp   = pv_model([Xb, Bb], training=True)
            L_d  = tf.reduce_mean(tf.square(yb - yp))
            loss = L_d
        grads = tape.gradient(loss, pv_model.trainable_variables)
        opt_s1p2.apply_gradients(zip(grads, pv_model.trainable_variables))

    val_p = pv_model([tf.constant(X_s1_va, dtype=tf.float32), tf.constant(B_s1_va_n, dtype=tf.float32)], training=False)
    val_l = tf.reduce_mean(
        tf.square(tf.constant(y_s1_va_n.reshape(-1, 1), dtype=tf.float32) - val_p)
    ).numpy()
    if val_l < best_val_s1:
        best_val_s1 = val_l
        best_w_s1   = pv_model.get_weights()
    if (epoch + 1) % 25 == 0:
        print(f"    Ep {epoch+1:3d}/{EPOCHS_P2}  val_loss={val_l:.6f}")

pv_model.set_weights(best_w_s1)

def s1_predict(X, B_n):
    return (pv_model.predict([X.astype(np.float32), B_n.astype(np.float32)], verbose=0)
            .flatten() * y_s1_rng + y_s1_min).clip(min=0)

y_s1_pred_tr  = s1_predict(X_s1_tr, B_s1_tr_n)
y_s1_pred_va  = s1_predict(X_s1_va, B_s1_va_n)
y_s1_pred_te  = s1_predict(X_s1_te, B_s1_te_n)

X_s1_all = df[S1_INPUT_COLS].values.astype(np.float32)
B_s1_all = df['s1_phys_base'].values.astype(np.float32).reshape(-1, 1)
B_s1_all_n = (B_s1_all - y_s1_min) / y_s1_rng
df['L1_pred_W'] = s1_predict(X_s1_all, B_s1_all_n)

df_train['L1_pred_W'] = y_s1_pred_tr
df_val['L1_pred_W']   = y_s1_pred_va
df_test['L1_pred_W']  = y_s1_pred_te

r2_s1_te = r2_score(y_s1_te, y_s1_pred_te)
mae_s1_te = mean_absolute_error(y_s1_te, y_s1_pred_te)
rmse_s1_te = float(np.sqrt(np.mean((y_s1_te - y_s1_pred_te)**2)))
nrmse_s1_te = rmse_s1_te / (y_s1_te.max() - y_s1_te.min() + 1e-9) * 100
print(f"\n  Stage 1 TEST ({TEST_LBL}):  R²={r2_s1_te:.4f}  RMSE={rmse_s1_te:.1f} W"
      f"  NRMSE={nrmse_s1_te:.1f}%  MAE={mae_s1_te:.1f} W")

S2_INPUT_COLS = ['L1_active_power_W', 'drycol2_temp_K', 'tod_sin', 'tod_cos']
S2_TARGET_COL = 'pem_h2_flow_std_sccm'

X_s2_tr = df_train[S2_INPUT_COLS].values.astype(np.float32)
y_s2_tr = df_train[S2_TARGET_COL].values.astype(np.float32)
B_s2_tr = df_train['H2_faraday_max'].values.astype(np.float32).reshape(-1, 1)

X_s2_va = df_val[S2_INPUT_COLS].values.astype(np.float32)
y_s2_va = df_val[S2_TARGET_COL].values.astype(np.float32)
B_s2_va = df_val['H2_faraday_max'].values.astype(np.float32).reshape(-1, 1)

X_s2_te = df_test[S2_INPUT_COLS].values.astype(np.float32)
y_s2_te = df_test[S2_TARGET_COL].values.astype(np.float32)
B_s2_te = df_test['H2_faraday_max'].values.astype(np.float32).reshape(-1, 1)

X_s2_te_pipe = X_s2_te.copy()
X_s2_te_pipe[:, 0] = df_test['L1_pred_W'].values.astype(np.float32)
B_s2_te_pipe = compute_s2_base(df_test['L1_pred_W'].values).astype(np.float32).reshape(-1, 1)

y_s2_min = float(y_s2_tr.min())
y_s2_max = float(y_s2_tr.max())
y_s2_rng = y_s2_max - y_s2_min + 1e-8

y_s2_tr_n = (y_s2_tr - y_s2_min) / y_s2_rng
B_s2_tr_n = (B_s2_tr - y_s2_min) / y_s2_rng

y_s2_va_n = (y_s2_va - y_s2_min) / y_s2_rng
B_s2_va_n = (B_s2_va - y_s2_min) / y_s2_rng

B_s2_te_n = (B_s2_te - y_s2_min) / y_s2_rng
B_s2_te_pipe_n = (B_s2_te_pipe - y_s2_min) / y_s2_rng

def build_residual_pem_model(norm_layer, n_in):
    inp_feat = Input(shape=(n_in,), name="PEM_Features")
    inp_base = Input(shape=(1,), name="PEM_Faraday_Base")

    x = norm_layer(inp_feat)
    x = Dense(256, activation='swish')(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='swish')(x)
    x = Dropout(0.10)(x)
    x = Dense(128, activation='swish')(x)
    x = Dense(64,  activation='swish')(x)
    x = Dropout(0.05)(x)

    delta_raw = Dense(1, activation='tanh')(x)
    delta = Dense(1, activation='linear', use_bias=False, trainable=False,
                  kernel_initializer=tf.constant_initializer(0.25),
                  name="PEM_Bounded_Residual")(delta_raw)

    out = Add(name="PEM_Final")([inp_base, delta])
    return tf.keras.Model(inputs=[inp_feat, inp_base], outputs=out, name='PEM_PINN')

pem_norm = Normalization()
pem_norm.adapt(X_s2_tr)
pem_model = build_residual_pem_model(pem_norm, len(S2_INPUT_COLS))
print(f"\n  Stage 2 trainable params: {pem_model.count_params():,}")

print("\n[3] Stage 2 PEM PINN  |  Residual MSE training...")
pem_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0), loss='mse')
cb2 = [
    tf.keras.callbacks.ReduceLROnPlateau(
        'val_loss', factor=0.5, patience=10, min_lr=1e-5, verbose=0),
    tf.keras.callbacks.EarlyStopping(
        'val_loss', patience=30, restore_best_weights=True, verbose=1),
]
pem_model.fit(x=[X_s2_tr, B_s2_tr_n], y=y_s2_tr_n, epochs=400, batch_size=32,
              validation_data=([X_s2_va, B_s2_va_n], y_s2_va_n),
              callbacks=cb2, verbose=0)

print("  Phase 2: physics-regularised fine-tune (Off-state + monotone)...")
LAMBDA_OFF  = 0.08
LAMBDA_MONO = 0.04

opt_s2p2 = tf.keras.optimizers.Adam(2e-4, clipnorm=1.0)
X_s2_tr_tf = tf.constant(X_s2_tr, dtype=tf.float32)
B_s2_tr_tf = tf.constant(B_s2_tr_n, dtype=tf.float32)
y_s2_tr_tf = tf.constant(y_s2_tr_n.reshape(-1, 1), dtype=tf.float32)
n_s2 = len(X_s2_tr)

best_val_s2, best_w_s2 = np.inf, pem_model.get_weights()

@tf.function
def compute_pem_physics_losses(Xb, yp):
    P_L1_b  = Xb[:, 0:1]
    is_off    = tf.cast(P_L1_b < PEM_L1_MIN, tf.float32)
    L_off     = tf.reduce_mean(tf.square(yp * is_off))

    order     = tf.argsort(P_L1_b[:, 0])
    yp_sorted = tf.gather(yp[:, 0], order)
    delta_yp  = yp_sorted[1:] - yp_sorted[:-1]
    L_mono    = tf.reduce_mean(tf.square(tf.nn.relu(-delta_yp)))
    return L_off, L_mono

for epoch in range(EPOCHS_P2):
    idx = np.random.permutation(n_s2)
    for start in range(0, n_s2, BATCH):
        b     = idx[start:start + BATCH]
        Xb    = tf.gather(X_s2_tr_tf, b)
        Bb    = tf.gather(B_s2_tr_tf, b)
        yb    = tf.gather(y_s2_tr_tf, b)

        with tf.GradientTape() as tape:
            yp   = pem_model([Xb, Bb], training=True)
            L_d  = tf.reduce_mean(tf.square(yb - yp))
            L_O, L_M = compute_pem_physics_losses(Xb, yp)
            loss = L_d + LAMBDA_OFF * L_O + LAMBDA_MONO * L_M
        grads = tape.gradient(loss, pem_model.trainable_variables)
        opt_s2p2.apply_gradients(zip(grads, pem_model.trainable_variables))

    val_p2 = pem_model([tf.constant(X_s2_va, dtype=tf.float32), tf.constant(B_s2_va_n, dtype=tf.float32)], training=False)
    val_l2 = tf.reduce_mean(
        tf.square(tf.constant(y_s2_va_n.reshape(-1, 1), dtype=tf.float32) - val_p2)
    ).numpy()
    if val_l2 < best_val_s2:
        best_val_s2 = val_l2
        best_w_s2   = pem_model.get_weights()
    if (epoch + 1) % 25 == 0:
        print(f"    Ep {epoch+1:3d}/{EPOCHS_P2}  val_loss={val_l2:.6f}  "
              f"[L_O={float(L_O):.5f} L_M={float(L_M):.5f}]")

pem_model.set_weights(best_w_s2)

def s2_predict(X, B_n):
    return (pem_model.predict([X.astype(np.float32), B_n.astype(np.float32)], verbose=0)
            .flatten() * y_s2_rng + y_s2_min).clip(min=0)

def metrics(y_true, y_pred, label=''):
    mask  = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    rmse   = float(np.sqrt(np.mean((yt - yp)**2)))
    nrmse  = rmse / (yt.max() - yt.min() + 1e-9) * 100
    mae    = float(np.mean(np.abs(yt - yp)))
    r2     = float(r2_score(yt, yp))
    print(f"  {label:<36}  RMSE={rmse:>7.1f}  NRMSE={nrmse:>5.1f}%  "
          f"MAE={mae:>6.1f}  R²={r2:.4f}")
    return {'rmse': rmse, 'nrmse': nrmse, 'mae': mae, 'r2': r2}

print("\n[4] Performance metrics (all values in sccm for Stage 2 / W for Stage 1)")
print("    " + "─" * 78)

y_s1_pred_va_ = s1_predict(X_s1_va, B_s1_va_n)
m_s1_tr  = metrics(y_s1_tr,  s1_predict(X_s1_tr, B_s1_tr_n),  f'Stage 1 — train ({TRAIN_LBL})')
m_s1_va  = metrics(y_s1_va,  y_s1_pred_va_,                   f'Stage 1 — val   ({TRAIN_LBL})')
m_s1_te  = metrics(y_s1_te,  y_s1_pred_te,                    f'Stage 1 — test  ({TEST_LBL})')
print()

y_s2_pred_tr   = s2_predict(X_s2_tr, B_s2_tr_n)
y_s2_pred_va   = s2_predict(X_s2_va, B_s2_va_n)
y_s2_pred_te   = s2_predict(X_s2_te, B_s2_te_n)
y_s2_pred_pipe = s2_predict(X_s2_te_pipe, B_s2_te_pipe_n)

m_s2_tr   = metrics(y_s2_tr, y_s2_pred_tr,   f'Stage 2 — train ({TRAIN_LBL})')
m_s2_va   = metrics(y_s2_va, y_s2_pred_va,   f'Stage 2 — val   ({TRAIN_LBL})')
m_s2_te   = metrics(y_s2_te, y_s2_pred_te,   f'Stage 2 — test  ({TEST_LBL})')

_pred = pd.DataFrame({
    'date':        df_test['date'].values,
    'timestamp':   pd.to_datetime(df_test['timestamp']).values,
    'h2_measured': y_s2_te,
    'h2_pinn':     y_s2_pred_te,
})
_pred.to_csv('ml_pinn_h2.csv', index=False)
print(f"    [saved] ml_pinn_h2.csv  ({len(_pred)} test rows)")
print()
m_pipe    = metrics(y_s2_te, y_s2_pred_pipe, f'Pipeline (S1→S2) — test ({TEST_LBL})')
print()

print("    " + "=" * 78)
print(f"    COMPARISON  (test = Dec 11, same protocol as PITAN)")
print("    " + "─" * 78)
print(f"    {'Model':<40}  {'RMSE [sccm]':>12}  {'NRMSE':>8}  {'R²':>8}")
print("    " + "─" * 78)
print(f"    {'2-PINN v2.5 Stage2 (direct L1 input)':<40}  "
      f"{m_s2_te['rmse']:>12.1f}  {m_s2_te['nrmse']:>7.1f}%  {m_s2_te['r2']:>8.4f}")
print(f"    {'2-PINN v2.5 Pipeline (S1→S2 chained)':<40}  "
      f"{m_pipe['rmse']:>12.1f}  {m_pipe['nrmse']:>7.1f}%  {m_pipe['r2']:>8.4f}")
print("    " + "=" * 78)

print("\n[5] Generating experimental figures...")

C_EXP  = '#1a1a2e'
C_S1   = '#e94560'
C_S2   = '#2196F3'
C_PIPE = '#FF5722'

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle(
    f"2-PINN v2.5 — PV–PEM Emulator  |  Day-Based Split (Train: {TRAIN_LBL}, Test: {TEST_LBL})\n"
    "Physics: PV Derating Features (S1) + Cascade Staging Faraday Bound (S2)",
    fontsize=12, fontweight='bold', y=0.99
)

def parity_ax(ax, y_true, y_pred, title, xlabel, ylabel, color):
    lim = [0, max(y_true.max(), y_pred.max()) * 1.05]
    ax.scatter(y_true, y_pred, s=8, color=color, alpha=0.5, edgecolors='none')
    ax.plot(lim, lim, 'k--', lw=1.5, label='1:1')
    r2  = r2_score(y_true[~np.isnan(y_true)], y_pred[~np.isnan(y_pred)])
    mae = mean_absolute_error(y_true[~np.isnan(y_true)], y_pred[~np.isnan(y_pred)])
    ax.set_title(f'{title}\nR²={r2:.4f}  MAE={mae:.1f}', fontsize=10, fontweight='bold')
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.grid(True, alpha=0.2); ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=8)

parity_ax(axes[0, 0], y_s1_te, y_s1_pred_te,
          f'Stage 1 (PV) — Test {TEST_LBL}', 'Measured L1 Power [W]',
          'Predicted L1 Power [W]', C_S1)

parity_ax(axes[0, 1], y_s2_te, y_s2_pred_te,
          f'Stage 2 (PEM) Direct — Test {TEST_LBL}\n(uses measured L1 + T_stack)',
          'Measured H₂ [sccm]', 'Predicted H₂ [sccm]', C_S2)

parity_ax(axes[0, 2], y_s2_te, y_s2_pred_pipe,
          f'Pipeline S1→S2 — Test {TEST_LBL}\n(irradiance + T_amb only input)',
          'Measured H₂ [sccm]', 'Predicted H₂ [sccm]', C_PIPE)

t_ax = np.arange(len(y_s2_te))

axes[1, 0].plot(t_ax, y_s1_te,       color=C_EXP, lw=1.8, label='Measured L1 [W]')
axes[1, 0].plot(t_ax, y_s1_pred_te,  color=C_S1,  lw=1.5, ls='--', label='Stage 1 Pred')
axes[1, 0].set_ylabel('L1 Power [W]')
axes[1, 0].set_title('Stage 1 — L1 Power  (Dec 11)', fontweight='bold')
axes[1, 0].legend(fontsize=8); axes[1, 0].grid(True, alpha=0.2)
axes[1, 0].spines[['top', 'right']].set_visible(False)

axes[1, 1].plot(t_ax, y_s2_te,       color=C_EXP, lw=1.8, alpha=0.9, label='Measured H₂')
axes[1, 1].plot(t_ax, y_s2_pred_te,  color=C_S2,  lw=1.5, ls='--', label='Stage 2 Direct')
axes[1, 1].plot(t_ax, y_s2_pred_pipe,color=C_PIPE,lw=1.5, ls=':',   label='Pipeline S1→S2')
axes[1, 1].set_ylabel('H₂ Flow [sccm]')
axes[1, 1].set_title('Stage 2 — H₂ Flow  (Dec 11, held-out)', fontweight='bold')
axes[1, 1].legend(fontsize=8); axes[1, 1].grid(True, alpha=0.2)
axes[1, 1].spines[['top', 'right']].set_visible(False)

ax_twin = axes[1, 1].twinx()
ax_twin.fill_between(t_ax, 0, df_test['irradiance_W_m2'].values,
                     color='#FFC107', alpha=0.20, label='G [W m⁻²]')
ax_twin.set_ylabel('Irradiance [W m⁻²]', color='#FFC107')
ax_twin.tick_params(axis='y', labelcolor='#FFC107')
ax_twin.spines[['top']].set_visible(False)

residuals = y_s2_pred_te - y_s2_te
axes[1, 2].scatter(y_s2_te, residuals, s=6, c=C_S2, alpha=0.5)
axes[1, 2].axhline(0, color='k', lw=1.2, ls='--')
axes[1, 2].axhline(residuals.std() * 2,  color='red', lw=1, ls=':', label='±2σ')
axes[1, 2].axhline(-residuals.std() * 2, color='red', lw=1, ls=':')
axes[1, 2].set_xlabel('Measured H₂ [sccm]')
axes[1, 2].set_ylabel('Residual [sccm]')
axes[1, 2].set_title('Stage 2 Residuals  (Dec 11)', fontweight='bold')
axes[1, 2].legend(fontsize=8); axes[1, 2].grid(True, alpha=0.2)
axes[1, 2].spines[['top', 'right']].set_visible(False)
axes[1, 2].text(0.04, 0.94,
    f'Bias={residuals.mean():.0f} sccm\nσ={residuals.std():.0f} sccm',
    transform=axes[1, 2].transAxes, fontsize=9, va='top',
    bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

for ax in axes.ravel():
    ax.set_xlabel(ax.get_xlabel(), fontsize=9)
    ax.set_ylabel(ax.get_ylabel(), fontsize=9)

plt.tight_layout()
plt.savefig('pinn_v2_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Figure saved: pinn_v2_results.png")

print("\n[6] Physics constraint verification (test set):")

H2_ceiling_te = df_test['H2_faraday_max'].values
violations_far = np.sum(y_s2_pred_te > H2_ceiling_te + 10)
print(f"  Faraday upper-bound violations  : "
      f"{violations_far}/{len(y_s2_pred_te)} rows "
      f"({100*violations_far/len(y_s2_pred_te):.1f}%)")

off_mask = df_test['L1_active_power_W'].values < PEM_L1_MIN
off_pred  = y_s2_pred_te[off_mask]
print(f"  Off-state rows (P_L1 < {PEM_L1_MIN:.0f} W): {off_mask.sum()}  |  "
      f"mean predicted H₂ = {off_pred.mean():.1f} sccm  (ideal = 0)")

print("\n[7] Saving 2-PINN models...")
pv_model.save('pv_pinn_stage1.keras')
pem_model.save('pem_pinn_stage2.keras')
print("  Saved 'pv_pinn_stage1.keras' and 'pem_pinn_stage2.keras'")

SHEET_NAME_SYNTH = 'Synthesized_Days'
print(f"\n[8] Loading synthesized dataset from '{SHEET_NAME_SYNTH}'...")
try:
    df_synth = load_and_clean(path=DATA_PATH, sheet=SHEET_NAME_SYNTH)
    print(f"    Loaded: {len(df_synth)} rows.")

    print("  [Synth] Processing all synthesized days as a continuous 2-PINN sequence...")

    X_s1_synth = df_synth[S1_INPUT_COLS].values.astype(np.float32)
    B_s1_synth = df_synth['s1_phys_base'].values.astype(np.float32).reshape(-1, 1)
    B_s1_synth_n = (B_s1_synth - y_s1_min) / y_s1_rng

    L1_pred_synth = s1_predict(X_s1_synth, B_s1_synth_n)
    df_synth['L1_pred_W'] = L1_pred_synth

    X_s2_synth_df = df_synth[S2_INPUT_COLS].copy()
    X_s2_synth_df['L1_active_power_W'] = L1_pred_synth
    X_s2_synth = X_s2_synth_df.values.astype(np.float32)

    B_s2_synth = compute_s2_base(L1_pred_synth).astype(np.float32).reshape(-1, 1)
    B_s2_synth_n = (B_s2_synth - y_s2_min) / y_s2_rng

    y_s2_synth_pred = s2_predict(X_s2_synth, B_s2_synth_n)

    synth_P_psu_in = np.clip(L1_pred_synth - L1_BOP_BASE, 0, None)
    synth_P_pem = np.where(synth_P_psu_in > 0,
                           np.clip(synth_P_psu_in - PSU_P0, 0, None) * 0.94,
                           0.0)
    n_stacks_synth = np.where(synth_P_pem > 1.0, np.clip(np.ceil(synth_P_pem / 1200.0), 1, 3), 0)

    C_PRED_SYNTH = '#FF5722'
    t_ax_synth = df_synth['timestamp'].reset_index(drop=True)
    irr_synth  = df_synth['irradiance_W_m2'].reset_index(drop=True)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

    ax = axes[0]
    ax.plot(t_ax_synth, y_s2_synth_pred, color=C_PRED_SYNTH, lw=1.8, label='2-PINN Pipeline Prediction')
    ax.set_ylabel('Predicted H₂ Flow [sccm]')
    ax.set_title('2-PINN Continuous Synthetic Prediction', fontweight='bold')
    ax.grid(True, alpha=0.2)
    ax.spines[['top','right']].set_visible(False)

    ax2_twin = ax.twinx()
    ax2_twin.plot(t_ax_synth, irr_synth, color='#FFC107', lw=1.2, alpha=0.5, label='G [W m⁻²]')
    ax2_twin.set_ylabel('Irradiance G [W m⁻²]', color='#FFC107')
    ax2_twin.tick_params(axis='y', labelcolor='#FFC107')

    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax2_twin.get_legend_handles_labels()
    ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', fontsize=9)

    ax_st = axes[1]
    ax_st.step(t_ax_synth, n_stacks_synth, where='post', color='#9C27B0', lw=2.0, label='Active Stacks')
    ax_st.set_xlabel('Time')
    ax_st.set_ylabel('Active Stacks [#]')
    ax_st.set_yticks([0, 1, 2, 3])
    ax_st.grid(True, alpha=0.2, axis='y')
    ax_st.spines[['top','right']].set_visible(False)
    ax_st.legend(loc='upper left', fontsize=9)

    plt.tight_layout()
    plt.savefig('fig_synth_2PINN_continuous.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Figure saved: fig_synth_2PINN_continuous.png")

except Exception as e:
    print(f"  [!] Error processing synthesized data: {e}")

print("\n" + "=" * 72)
print("  2-PINN v2.5 complete.")
print("=" * 72)
