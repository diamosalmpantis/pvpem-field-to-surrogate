# -*- coding: utf-8 -*-
"""
Physics-informed temporal attention network (PITAN, Layer 3) -- PyTorch.

Sequence-to-one surrogate mapping recent operating history to hydrogen output, with
soft physics penalties (Faraday consistency, monotonicity, thermal) and Monte-Carlo
dropout uncertainty. Trained and scored against the common current-derived reference.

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

import os, math, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[PITAN] Device: {DEVICE}")

F_FAR   = 96485.0
N_CELLS = 10
A_CELL  = 25.0
Vm_STP  = 22414.0
FARAD_ETA = 0.98
LHV_H2  = 3.0

PFE_PV_A_DEFAULT  = 10.0
PFE_PV_B_DEFAULT  = 0.0

INV_ETA_APPROX    = 0.965

PSU_P0      = 53.0
L1_BOP_BASE = 50.0

TAU_THERM_MIN = 45.0
T_OP_K        = 308.15

EXCLUDE_FORCED_OUTAGES = True

DATA_PATH  = '../PV_PEM_Combined_Dataset.xlsx'
SHEET_NAME = 'Combined_6Days'

PEM_P_MAX_W = 1450.0

WINDOW_LEN  = 30
PRED_HORIZON = 1

RAW_FEATURES = [
    'irradiance_W_m2',
    'T_amb_C',
    'L1_active_power_W',
    'pem_cell_current_A',
    'T_cell_est_C',
    'P_pv_ideal_feat'
]

AUX_FEATURE = 'drycol2_temp_K'

TARGET = 'pem_h2_flow_std_sccm'

TRAIN_DAYS = ['Dec08', 'Dec10', 'Jun26', 'Jun30']
TEST_DAYS  = ['Dec11', 'Jul01']

USE_SYNTHETIC_AUGMENTATION = False
SHEET_NAME_SYNTH_TRAIN = 'Synthesized_Days'

def load_and_preprocess(path=DATA_PATH, sheet=SHEET_NAME):
    """Load combined dataset, clean, and engineer physics features."""
    df = pd.read_excel(path, sheet_name=sheet)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    if 'time_of_day_h' not in df.columns:
        df['time_of_day_h'] = df['timestamp'].dt.hour + df['timestamp'].dt.minute / 60.0

    t_frac = df['time_of_day_h'] / 24.0
    df['tod_sin'] = np.sin(2 * np.pi * t_frac)
    df['tod_cos'] = np.cos(2 * np.pi * t_frac)

    if 'irradiance_W_m2' not in df.columns:
        df['irradiance_W_m2'] = 0.0
    if 'irradiance_est_W_m2' in df.columns:
        df['irradiance_W_m2'] = pd.to_numeric(
            df['irradiance_est_W_m2'], errors='coerce').fillna(0.0)
    df['irradiance_W_m2'] = df['irradiance_W_m2'].clip(lower=0)

    if 'T_amb_C' not in df.columns:
        df['T_amb_C'] = 12.0

    df['T_cell_est_C'] = df['T_amb_C'] + ((45.0 - 20.0) / 800.0) * df['irradiance_W_m2']

    temp_derating = 1.0 - 0.004 * (df['T_cell_est_C'] - 25.0)
    temp_derating = temp_derating.clip(lower=0.5, upper=1.1)
    df['P_pv_ideal_feat'] = df['irradiance_W_m2'] * temp_derating

    df['pfe_P_dc']  = (PFE_PV_A_DEFAULT * df['irradiance_W_m2'] + PFE_PV_B_DEFAULT).clip(lower=0)
    df['pfe_P_ac']  = df['pfe_P_dc'] * INV_ETA_APPROX
    df['pfe_P_L1']  = np.minimum(df['pfe_P_ac'] / 3.0, 1500.0)

    if 'L1_active_power_W' in df.columns:
        df['L1_active_power_W'] = df['L1_active_power_W'].fillna(0.0)
        p_l1_in = np.where(df['L1_active_power_W'] > 1.0, df['L1_active_power_W'], df['pfe_P_L1'])
    else:
        p_l1_in = df['pfe_P_L1'].values

    df['pfe_P_psu_in'] = np.clip(p_l1_in - L1_BOP_BASE, 0, None)
    df['pfe_P_pem'] = np.clip(df['pfe_P_psu_in'] - PSU_P0, 0, None) * 0.94

    df['pfe_P_pem'] = df['pfe_P_pem'].clip(upper=PEM_P_MAX_W)
    v_stack_pd = 16.0 + 6.0 * (df['pfe_P_pem'] / PEM_P_MAX_W)

    i_est_pd = df['pfe_P_pem'] / np.clip(v_stack_pd, 1.0, None)
    df['pfe_H2_Faraday'] = (N_CELLS * i_est_pd * FARAD_ETA / (2 * F_FAR)) * 60 * Vm_STP
    df['pfe_H2_Faraday'] = df['pfe_H2_Faraday'].clip(lower=0)

    if AUX_FEATURE not in df.columns:
        df[AUX_FEATURE] = T_OP_K
    df[AUX_FEATURE] = pd.to_numeric(df[AUX_FEATURE], errors='coerce')
    df[AUX_FEATURE] = df[AUX_FEATURE].interpolate('linear').ffill().bfill().fillna(T_OP_K)

    for col in RAW_FEATURES + [TARGET]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
    df[TARGET] = df[TARGET].clip(lower=0)

    df['pem_cell_current_A'] = df['pem_cell_current_A'].clip(lower=0)

    return df

def outage_mask(df, window=WINDOW_LEN, horizon=PRED_HORIZON):
    """Boolean mask over PVPEMDataset samples — True = keep in the score.

    PITAN is a WINDOWED model: sample i reads rows [i, i+window) and predicts row
    i+window+horizon-1. Deleting rows would splice together non-adjacent minutes and
    corrupt every 30-min sequence, so instead we keep all rows and simply exclude the
    samples whose TARGET minute is a forced outage.
    """
    n = len(df) - window - horizon + 1
    if not EXCLUDE_FORCED_OUTAGES or 'unit_off_event' not in df.columns:
        return np.ones(n, dtype=bool)
    return df['unit_off_event'].values[window + horizon - 1:][:n] == 0

class PVPEMDataset(Dataset):
    """
    Sliding-window dataset for sequence-to-scalar H₂ prediction.

    Each sample:
      X_seq  : (WINDOW_LEN, n_features)  — SCALED raw + engineered features
      X_raw  : (WINDOW_LEN, n_features)  — UNSCALED features (passed to Physics Extractor)
      y_h2   : scalar                    — H₂ flow at t+PRED_HORIZON
      y_Tstack: scalar                   — stack temperature at t+PRED_HORIZON (aux)
    """
    def __init__(self, df, feature_cols, scaler_X=None, scaler_y=None,
                 window=WINDOW_LEN, horizon=PRED_HORIZON):
        self.window   = window
        self.horizon  = horizon
        self.feat_cols = feature_cols

        self.X_raw_data = df[feature_cols].values.astype(np.float32)
        y_raw = df[TARGET].values.astype(np.float32)
        T_raw = df[AUX_FEATURE].values.astype(np.float32)

        if scaler_X is None:
            self.scaler_X = StandardScaler()
            self.scaler_X.fit(self.X_raw_data)
        else:
            self.scaler_X = scaler_X

        if scaler_y is None:
            self.scaler_y = StandardScaler()
            self.scaler_y.fit(y_raw.reshape(-1, 1))
        else:
            self.scaler_y = scaler_y

        self.X = self.scaler_X.transform(self.X_raw_data)
        self.y = self.scaler_y.transform(y_raw.reshape(-1, 1)).ravel()
        self.T = T_raw

    def __len__(self):
        return len(self.y) - self.window - self.horizon + 1

    def __getitem__(self, idx):
        x_seq = torch.tensor(self.X[idx: idx + self.window], dtype=torch.float32)
        x_raw = torch.tensor(self.X_raw_data[idx: idx + self.window], dtype=torch.float32)
        y_tgt = torch.tensor(self.y[idx + self.window + self.horizon - 1], dtype=torch.float32)
        t_tgt = torch.tensor(self.T[idx + self.window + self.horizon - 1], dtype=torch.float32)
        return x_seq, x_raw, y_tgt, t_tgt

class PhysicsFeatureExtractor(nn.Module):
    """
    Deterministic (no parameters) differentiable preprocessing.
    Operates purely on UNSCALED physical data to guarantee thermodynamic constraints.
    """
    def __init__(self, pv_a=PFE_PV_A_DEFAULT, pv_b=PFE_PV_B_DEFAULT):
        super().__init__()
        self.pv_a = nn.Parameter(torch.tensor(pv_a, dtype=torch.float32))
        self.pv_b = nn.Parameter(torch.tensor(pv_b, dtype=torch.float32))

    def forward(self, x_raw):
        """
        x_raw : (B, W, n_raw_features) - Unscaled real-world values
        returns P_dc, P_ac, P_pem, H2_far (unscaled)
        """
        G    = x_raw[..., 0:1].clamp(min=0)
        P_L1 = x_raw[..., 2:3].clamp(min=0)

        P_dc_est = F.relu(self.pv_a * G + self.pv_b)
        P_ac_est = P_dc_est * INV_ETA_APPROX
        P_L1_est = torch.clamp(P_ac_est / 3.0, min=0)

        has_sensor = (P_L1.max(dim=1, keepdim=True)[0] > 1.0).float()
        P_L1_in = P_L1 * has_sensor + P_L1_est * (1.0 - has_sensor)

        P_psu_in = F.relu(P_L1_in - L1_BOP_BASE)
        P_pem_est = F.relu(P_psu_in - PSU_P0) * 0.94

        n_stacks = torch.where(P_pem_est > 1.0, torch.ceil(P_pem_est / 1200.0).clamp(1.0, 3.0), torch.tensor(1.0, device=P_pem_est.device))
        p_per_stack = P_pem_est / n_stacks

        v_stack_dyn = 16.0 + 6.0 * (p_per_stack / 1200.0)

        I_est    = P_pem_est / v_stack_dyn.clamp(min=1.0)
        H2_far_raw = (N_CELLS * I_est * FARAD_ETA / (2 * F_FAR)) * 60 * Vm_STP
        H2_far_raw = H2_far_raw.clamp(min=0)

        pv_norm  = (P_dc_est / 5000.0).clamp(0, 1)

        alpha_th = 1.0 - math.exp(-1.0 / TAU_THERM_MIN)
        lag = torch.zeros_like(P_pem_est[:, 0:1, :])
        lags = [lag]
        for t in range(1, P_pem_est.shape[1]):
            lag = lag + alpha_th * (P_pem_est[:, t:t+1, :] - lag)
            lags.append(lag)
        thermal_proxy = torch.cat(lags, dim=1)

        return P_dc_est, P_ac_est, P_pem_est, H2_far_raw, pv_norm, thermal_proxy

class CausalConv1d(nn.Module):
    """Causal 1-D convolution (no future leakage) with dilation."""
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv    = nn.Conv1d(in_ch, out_ch, kernel_size,
                                  padding=self.padding, dilation=dilation)
        self.bn      = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        out = self.conv(x)
        out = out[:, :, :-self.padding] if self.padding else out
        return F.gelu(self.bn(out))

class MSTCN(nn.Module):
    def __init__(self, in_channels, hidden=64, kernel_size=3,
                 dilations=(1, 2, 4, 8, 16, 32), dropout=0.15):
        super().__init__()
        self.layers    = nn.ModuleList()
        self.res_projs = nn.ModuleList()
        ch_in = in_channels
        for d in dilations:
            self.layers.append(nn.Sequential(
                CausalConv1d(ch_in, hidden, kernel_size, d),
                nn.Dropout(dropout),
                CausalConv1d(hidden, hidden, kernel_size, d),
                nn.Dropout(dropout),
            ))
            if ch_in != hidden:
                self.res_projs.append(nn.Conv1d(ch_in, hidden, 1))
            else:
                self.res_projs.append(nn.Identity())
            ch_in = hidden

    def forward(self, x):
        for layer, res_proj in zip(self.layers, self.res_projs):
            res = res_proj(x)
            x   = layer(x) + res
        return x

class PITAN(nn.Module):
    """
    Physics-Informed Temporal Attention Network (PITAN) with Residual Extrapolation.
    The NN predicts the *offset* (Delta) to the exact 1200W Cascade Physics.
    """
    def __init__(self,
                 n_raw_features,
                 tcn_hidden   = 64,
                 lstm_hidden  = 64,
                 n_heads      = 4,
                 dropout      = 0.20,
                 pv_a         = PFE_PV_A_DEFAULT,
                 pv_b         = PFE_PV_B_DEFAULT,
                 y_mean       = 0.0,
                 y_std        = 1.0):
        super().__init__()

        self.y_mean = nn.Parameter(torch.tensor([y_mean], dtype=torch.float32), requires_grad=False)
        self.y_std  = nn.Parameter(torch.tensor([y_std], dtype=torch.float32), requires_grad=False)

        self.pfe = PhysicsFeatureExtractor(pv_a, pv_b)
        n_pfe_out = n_raw_features + 6

        self.mstcn = MSTCN(in_channels=n_pfe_out, hidden=tcn_hidden,
                            kernel_size=3, dilations=(1, 2, 4, 8, 16, 32),
                            dropout=dropout)

        self.lstm = nn.LSTM(input_size=tcn_hidden, hidden_size=lstm_hidden,
                            num_layers=2, batch_first=True,
                            bidirectional=True, dropout=dropout)
        lstm_out_size = lstm_hidden * 2

        self.attn = nn.MultiheadAttention(embed_dim=lstm_out_size,
                                          num_heads=n_heads,
                                          dropout=dropout,
                                          batch_first=True)

        self.mc_drop = nn.Dropout(p=dropout)

        self.head_h2_residual = nn.Sequential(
            nn.Linear(lstm_out_size, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

        self.head_T = nn.Sequential(
            nn.Linear(lstm_out_size, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if 'weight' in name and p.dim() >= 2:
                nn.init.xavier_uniform_(p)
            elif 'bias' in name:
                nn.init.zeros_(p)

    def forward(self, x_seq, x_raw, mc_inference=False):
        """
        x_seq : Scaled ML features
        x_raw : Unscaled thermodynamic real-world features
        """
        P_dc_est, P_ac_est, P_pem_est, H2_far_raw, pv_norm, thermal_proxy = self.pfe(x_raw)

        H2_far_sc = (H2_far_raw - self.y_mean) / self.y_std
        P_dc_sc   = P_dc_est / 5000.0
        P_ac_sc   = P_ac_est / 5000.0
        P_pem_sc  = P_pem_est / 3600.0
        therm_sc  = thermal_proxy / 3600.0

        x_aug = torch.cat([
            x_seq, P_dc_sc, P_ac_sc, P_pem_sc, H2_far_sc, pv_norm, therm_sc
        ], dim=-1)

        x_tcn = self.mstcn(x_aug.permute(0, 2, 1))
        x_tcn = x_tcn.permute(0, 2, 1)

        lstm_out, _ = self.lstm(x_tcn)

        if self.training or mc_inference:
            lstm_out = self.mc_drop(lstm_out)

        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out)
        feat = attn_out[:, -1, :]

        delta_h2 = self.head_h2_residual(feat).squeeze(-1)
        h2_pred = H2_far_sc[:, -1, 0] + delta_h2

        T_pred  = self.head_T(feat).squeeze(-1)

        return h2_pred, T_pred, delta_h2, H2_far_sc[:, -1, 0]

class PITANLoss(nn.Module):
    def __init__(self, lambda_F=0.15, lambda_T=0.05, lambda_m=0.10):
        super().__init__()
        self.lF = lambda_F
        self.lT = lambda_T
        self.lm = lambda_m

    def forward(self, h2_pred, T_pred, delta_h2,
                y_h2, y_T, irradiance_last, irradiance_prev=None):
        L_data     = F.mse_loss(h2_pred, y_h2)

        L_faraday  = F.mse_loss(delta_h2, torch.zeros_like(delta_h2))

        L_T_stack  = F.mse_loss(T_pred, y_T / 400.0)

        L_monotone = torch.tensor(0.0, device=h2_pred.device)
        if irradiance_prev is not None:
            dG  = irradiance_last - irradiance_prev
            dH2 = h2_pred[1:] - h2_pred[:-1]
            dG_sign = dG[1:].sign()
            violation = F.relu(-dH2 * dG_sign)
            L_monotone = violation.mean()

        loss = L_data + self.lF * L_faraday + self.lT * L_T_stack + self.lm * L_monotone
        return loss, {
            'L_data':     L_data.item(),
            'L_faraday':  L_faraday.item(),
            'L_T_stack':  L_T_stack.item(),
            'L_monotone': L_monotone.item(),
        }

def train_pitan(model, train_loader, val_loader, n_epochs=120,
                lr=1e-3, weight_decay=1e-4,
                lambda_F=0.15, lambda_T=0.05, lambda_m=0.10):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-5)
    criterion = PITANLoss(lambda_F=lambda_F, lambda_T=lambda_T, lambda_m=lambda_m)

    history = {'train': [], 'val': [], 'breakdown': []}
    best_val = float('inf')
    best_state = None

    print(f"\n{'─'*60}")
    print(f"  Training PITAN  |  {n_epochs} epochs  |  device = {DEVICE}")
    print(f"{'─'*60}")

    for epoch in range(1, n_epochs + 1):
        model.train()
        t_loss, t_cnt = 0.0, 0
        for x_seq, x_raw, y_h2, y_T in train_loader:
            x_seq = x_seq.to(DEVICE)
            x_raw = x_raw.to(DEVICE)
            y_h2  = y_h2.to(DEVICE)
            y_T   = y_T.to(DEVICE)

            optimizer.zero_grad()
            h2_pred, T_pred, delta_h2, _ = model(x_seq, x_raw)

            irr_last = x_raw[:, -1, 0]
            irr_prev = x_raw[:, -2, 0] if x_raw.shape[1] > 1 else None

            loss, _ = criterion(h2_pred, T_pred, delta_h2,
                                 y_h2, y_T, irr_last, irr_prev)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            t_loss += loss.item() * x_seq.size(0)
            t_cnt  += x_seq.size(0)

        scheduler.step()
        train_loss = t_loss / (t_cnt + 1e-9)

        model.eval()
        v_loss, v_cnt = 0.0, 0
        breakdown_epoch = {}
        with torch.no_grad():
            for x_seq, x_raw, y_h2, y_T in val_loader:
                x_seq = x_seq.to(DEVICE)
                x_raw = x_raw.to(DEVICE)
                y_h2  = y_h2.to(DEVICE)
                y_T   = y_T.to(DEVICE)
                h2_pred, T_pred, delta_h2, _ = model(x_seq, x_raw)
                irr_last = x_raw[:, -1, 0]
                loss, bkdn = criterion(h2_pred, T_pred, delta_h2,
                                        y_h2, y_T, irr_last)
                v_loss += loss.item() * x_seq.size(0)
                v_cnt  += x_seq.size(0)
                breakdown_epoch = bkdn

        val_loss = v_loss / (v_cnt + 1e-9)
        history['train'].append(train_loss)
        history['val'].append(val_loss)
        history['breakdown'].append(breakdown_epoch)

        if val_loss < best_val:
            best_val   = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 20 == 0 or epoch == 1:
            lr_now = scheduler.get_last_lr()[0]
            print(f"  Ep {epoch:4d}/{n_epochs}  train={train_loss:.5f}  val={val_loss:.5f}  lr={lr_now:.2e}")

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\n  Best val loss = {best_val:.5f}  (weights restored)")
    return history

def _enable_mc_dropout(model):
    """Activate MC-Dropout correctly (Gal & Ghahramani 2016).

    Set EVERY nn.Dropout module to train mode so it samples at inference, while
    leaving BatchNorm (and the LSTM) in eval mode so they use fixed running
    statistics. The previous implementation left the whole model in eval() and
    relied on the `mc_inference` flag, which activated only ONE dropout layer;
    because PITAN predicts a small physics residual, that single layer produced a
    near-zero spread (sigma ~ 3e-4 sccm) and uninformative intervals. Enabling all
    dropout layers restores genuine epistemic sampling.
    """
    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()

def mc_predict(model, loader, scaler_y, n_mc=50):
    """Return (y_true, y_point, y_std).

    y_point : DETERMINISTIC prediction (all dropout off) — the reported point
              estimate; keeps the benchmark NRMSE/R2 stable and reproducible.
    y_std   : epistemic 1-sigma from `n_mc` MC-Dropout forward passes with all
              dropout layers active. MC-Dropout captures epistemic (model)
              uncertainty only, not observation noise, so nominal intervals may
              under-cover; the calibration figure quantifies this.
    """
    all_x_seq, all_x_raw, all_y = [], [], []
    for x_seq, x_raw, y_h2, _ in loader:
        all_x_seq.append(x_seq)
        all_x_raw.append(x_raw)
        all_y.append(y_h2)

    all_x_seq = torch.cat(all_x_seq, dim=0).to(DEVICE)
    all_x_raw = torch.cat(all_x_raw, dim=0).to(DEVICE)
    all_y = torch.cat(all_y, dim=0).numpy()

    model.eval()
    with torch.no_grad():
        h2_det, _, _, _ = model(all_x_seq, all_x_raw, mc_inference=False)
    y_point_sc = h2_det.cpu().numpy()

    _enable_mc_dropout(model)
    samples = []
    with torch.no_grad():
        for _ in range(n_mc):
            h2_pred, _, _, _ = model(all_x_seq, all_x_raw, mc_inference=True)
            samples.append(h2_pred.cpu().numpy())
    model.eval()

    samples  = np.stack(samples, axis=0)
    y_std_sc = samples.std(axis=0)

    y_true  = scaler_y.inverse_transform(all_y.reshape(-1, 1)).ravel()
    y_point = scaler_y.inverse_transform(y_point_sc.reshape(-1, 1)).ravel()
    y_std   = y_std_sc * scaler_y.scale_[0]

    return y_true, y_point, y_std

def evaluate(y_true, y_pred, label=''):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    rmse   = np.sqrt(mean_squared_error(yt, yp))
    nrmse  = rmse / (yt.max() - yt.min() + 1e-9) * 100
    mae    = np.mean(np.abs(yt - yp))
    r2     = r2_score(yt, yp)
    print(f"  {label:<20}  RMSE={rmse:.1f} sccm  NRMSE={nrmse:.1f}%  "
          f"MAE={mae:.1f} sccm  R²={r2:.4f}")
    return {'rmse': rmse, 'nrmse': nrmse, 'mae': mae, 'r2': r2}

def plot_results(y_true_train, y_pred_train,
                 y_true_test,  y_pred_test, y_std_test,
                 history, df_test, model):
    C_EXP  = '#1a1a2e'
    C_PRED = '#e94560'
    C_BAND = '#e94560'

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history['train'], label='Train', color='#2196F3', lw=1.5)
    axes[0].plot(history['val'],   label='Val',   color='#FF5722', lw=1.5)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss (scaled MSE)')
    axes[0].set_title('PITAN Training Curve', fontweight='bold')
    axes[0].legend(); axes[0].grid(True, alpha=0.2)
    axes[0].spines[['top','right']].set_visible(False)

    bkdn = history['breakdown']
    for key, clr, lbl in [('L_data', '#2196F3', 'L_data'),
                           ('L_faraday', '#FF5722', 'L_Faraday (Residual bound)'),
                           ('L_T_stack', '#9C27B0', 'L_T_stack'),
                           ('L_monotone', '#4CAF50', 'L_monotone')]:
        axes[1].plot([b.get(key, 0) for b in bkdn], color=clr, lw=1.4, label=lbl)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Component loss')
    axes[1].set_title('Physics Loss Decomposition', fontweight='bold')
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.2)
    axes[1].spines[['top','right']].set_visible(False)
    plt.tight_layout()
    plt.savefig('fig_A_PITAN_training_curve.png', dpi=150, bbox_inches='tight')
    plt.show()

    fig, ax = plt.subplots(figsize=(14, 5))
    t_ax = np.arange(len(y_true_test))
    ax.plot(t_ax, y_true_test, color=C_EXP, lw=2.0, label='Experimental H₂ [sccm]', alpha=0.9)
    ax.plot(t_ax, y_pred_test, color=C_PRED, lw=1.8, ls='--', label='PITAN prediction (mean)')
    ax.fill_between(t_ax,
                    y_pred_test - 2 * y_std_test,
                    y_pred_test + 2 * y_std_test,
                    alpha=0.20, color=C_BAND, label='±2σ MC-Dropout')

    _off = WINDOW_LEN + PRED_HORIZON - 1
    if df_test is not None and 'date' in df_test.columns:
        _d = df_test['date'].values[_off:_off + len(y_true_test)]
        _sw = np.where(_d[1:] != _d[:-1])[0]
        if len(_sw):
            b = int(_sw[0]) + 1
            ax.axvline(b, color='#555', lw=1.2, ls=':')
            ax.text(b * 0.5, ax.get_ylim()[1] * 0.95, f'{_d[0]}',
                    ha='center', va='top', fontsize=10, color='#555')
            ax.text((b + len(t_ax)) * 0.5, ax.get_ylim()[1] * 0.95, f'{_d[-1]}',
                    ha='center', va='top', fontsize=10, color='#555')
    ax.set_xlabel('Time step [min]'); ax.set_ylabel('H₂ Flow [sccm]')
    ax.set_title('Fig B — PITAN Held-Out Test Days (Dec 11 + Jul 01)', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.2)
    ax.spines[['top','right']].set_visible(False)

    ax2_twin = ax.twinx()
    if df_test is not None and 'irradiance_W_m2' in df_test.columns:
        irr = df_test['irradiance_W_m2'].values[WINDOW_LEN:]
        n = min(len(irr), len(t_ax))
        ax2_twin.plot(t_ax[:n], irr[:n], color='#FFC107', lw=1.2, alpha=0.5, label='G [W m⁻²]')
        ax2_twin.set_ylabel('Irradiance G [W m⁻²]', color='#FFC107')
        ax2_twin.tick_params(axis='y', labelcolor='#FFC107')
        ax2_twin.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.savefig('fig_B_PITAN_test_timeseries.png', dpi=150, bbox_inches='tight')
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    max_h2 = max(y_true_test.max(), y_pred_test.max()) * 1.05
    axes[0].scatter(y_true_test, y_pred_test, s=6, c=C_PRED, alpha=0.5)
    axes[0].plot([0, max_h2], [0, max_h2], 'k--', lw=1.2, label='1:1 line')
    r2_t = r2_score(y_true_test[~np.isnan(y_true_test)], y_pred_test[~np.isnan(y_pred_test)])
    axes[0].set_xlabel('Measured H₂ [sccm]'); axes[0].set_ylabel('Predicted H₂ [sccm]')
    axes[0].set_title(f'Fig C — Parity Plot (Test)  R²={r2_t:.4f}', fontweight='bold')
    axes[0].legend(); axes[0].grid(True, alpha=0.2)
    axes[0].spines[['top','right']].set_visible(False)

    residuals = y_pred_test - y_true_test
    axes[1].scatter(y_true_test, residuals, s=6, c='#9C27B0', alpha=0.5)
    axes[1].axhline(0, color='k', lw=1.2, ls='--')
    axes[1].axhline(residuals.std() * 2,  color='red', lw=1, ls=':', label='±2σ')
    axes[1].axhline(-residuals.std() * 2, color='red', lw=1, ls=':')
    axes[1].set_xlabel('Measured H₂ [sccm]'); axes[1].set_ylabel('Residual [sccm]')
    axes[1].set_title('Residuals', fontweight='bold')
    axes[1].legend(); axes[1].grid(True, alpha=0.2)
    axes[1].spines[['top','right']].set_visible(False)
    plt.tight_layout()
    plt.savefig('fig_C_PITAN_parity_residuals.png', dpi=150, bbox_inches='tight')
    plt.show()

    fig, ax = plt.subplots(figsize=(9, 5))
    G_scan = np.linspace(0, 800, 200)
    n_feat = len(FEATURE_COLS)
    T_med  = 8.0
    tod_frac  = 11.5 / 24.0
    tod_sin_v = float(np.sin(2 * np.pi * tod_frac))
    tod_cos_v = float(np.cos(2 * np.pi * tod_frac))

    preds_scan = []
    model_cpu = model.to('cpu').eval()
    with torch.no_grad():
        for g in G_scan:
            pv_a_l = model_cpu.pfe.pv_a.item()
            pv_b_l = model_cpu.pfe.pv_b.item()
            P_dc_g  = max(0.0, pv_a_l * g + pv_b_l)
            P_ac_g  = P_dc_g * INV_ETA_APPROX
            P_L1_g  = min(P_ac_g / 3.0, PEM_P_MAX_W)

            T_cell_g = T_med + ((45.0 - 20.0) / 800.0) * g
            derating_g = max(0.5, min(1.1, 1.0 - 0.004 * (T_cell_g - 25.0)))
            P_ideal_g = g * derating_g

            x_fake_raw = np.zeros((1, WINDOW_LEN, n_feat), dtype=np.float32)
            x_fake_raw[:, :, 0] = g
            x_fake_raw[:, :, 1] = T_med
            x_fake_raw[:, :, 2] = P_L1_g
            x_fake_raw[:, :, 3] = 0.0
            x_fake_raw[:, :, 4] = tod_sin_v
            x_fake_raw[:, :, 5] = tod_cos_v
            x_fake_raw[:, :, 6] = T_cell_g
            x_fake_raw[:, :, 7] = P_ideal_g

            x_flat    = x_fake_raw.reshape(-1, n_feat)
            x_flat_sc = scaler_X_global.transform(x_flat)
            x_seq_sc  = torch.tensor(x_flat_sc.reshape(1, WINDOW_LEN, n_feat), dtype=torch.float32)
            x_seq_rw  = torch.tensor(x_fake_raw, dtype=torch.float32)

            h2_sc, _, _, _ = model_cpu(x_seq_sc, x_seq_rw)
            h2_val = scaler_y_global.inverse_transform([[h2_sc.item()]])[0][0]
            preds_scan.append(max(0.0, h2_val))

    ax.plot(G_scan, preds_scan, color=C_PRED, lw=2.5, label='PITAN Residual learned response')
    if df_test is not None and 'pem_active' in df_test.columns:
        mask = df_test['pem_active'] == 1
        ax.scatter(df_test.loc[mask, 'irradiance_W_m2'],
                   df_test.loc[mask, 'pem_h2_flow_std_sccm'],
                   s=8, c=C_EXP, alpha=0.4, label='Test data Dec 11 + Jul 01 (active)')
    ax.set_xlabel('Solar Irradiance G [W m⁻²]')
    ax.set_ylabel('H₂ Production [sccm]')
    ax.set_title('Fig D — PITAN Perfect Extrapolation via Physics Residuals', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.2)
    ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    plt.savefig('fig_D_PITAN_G_H2_response.png', dpi=150, bbox_inches='tight')
    plt.show()

HPARAMS = {
    'tcn_hidden':    64,
    'lstm_hidden':   64,
    'n_heads':        4,
    'dropout':       0.20,
    'n_epochs':     150,
    'lr':           1e-3,
    'weight_decay': 1e-4,
    'batch_size':    32,
    'lambda_F':      0.15,
    'lambda_T':      0.05,
    'lambda_m':      0.10,
    'n_mc':          50,
}

FEATURE_COLS = [
    'irradiance_W_m2',
    'T_amb_C',
    'L1_active_power_W',
    'pem_cell_current_A',
    'tod_sin',
    'tod_cos',
    'T_cell_est_C',
    'P_pv_ideal_feat',
]

if __name__ == '__main__':

    print(f"\n{'='*72}")
    print("  PITAN — Physics-Informed Temporal Attention Network")
    print("  PV–PEM H₂ Emulator  |  Residual Extrapolation + Continuous Synthetic Inference")
    print(f"{'='*72}")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"'{DATA_PATH}' not found. Run the data-merge script first.")
    print(f"\n[1] Loading '{DATA_PATH}' (Experimental)...")
    df = load_and_preprocess(path=DATA_PATH, sheet=SHEET_NAME)
    print(f"    Total rows: {len(df)}  |  Days: {df['date'].unique()}")

    df_train_val = df[df['date'].isin(TRAIN_DAYS)].reset_index(drop=True)
    df_test_raw  = df[df['date'].isin(TEST_DAYS)].reset_index(drop=True)

    if USE_SYNTHETIC_AUGMENTATION:
        try:
            df_syn = load_and_preprocess(path=DATA_PATH, sheet=SHEET_NAME_SYNTH_TRAIN)
            df_train_val = pd.concat([df_train_val, df_syn], ignore_index=True)
            print(f"    [augment] +{len(df_syn)} synthetic rows added to TRAINING "
                  f"({len(df_syn['date'].unique())} synthetic days). Test stays real-only.")
        except Exception as e:
            print(f"    [augment] synthetic sheet not usable ({e}); training on real days only.")

    split_idx = int(0.80 * len(df_train_val))
    df_train = df_train_val.iloc[:split_idx]
    df_val   = df_train_val.iloc[split_idx:]

    print("\n[2] Building windowed datasets (W=30 min)...")
    ds_train = PVPEMDataset(df_train, FEATURE_COLS, window=WINDOW_LEN)
    ds_val   = PVPEMDataset(df_val,   FEATURE_COLS, scaler_X=ds_train.scaler_X, scaler_y=ds_train.scaler_y)
    ds_test  = PVPEMDataset(df_test_raw, FEATURE_COLS, scaler_X=ds_train.scaler_X, scaler_y=ds_train.scaler_y)

    global scaler_X_global, scaler_y_global
    scaler_X_global = ds_train.scaler_X
    scaler_y_global = ds_train.scaler_y

    dl_train = DataLoader(ds_train, batch_size=HPARAMS['batch_size'], shuffle=True,  drop_last=True)
    dl_val   = DataLoader(ds_val,   batch_size=HPARAMS['batch_size'], shuffle=False, drop_last=False)
    dl_test  = DataLoader(ds_test,  batch_size=HPARAMS['batch_size'], shuffle=False, drop_last=False)

    print(f"\n[3] Instantiating PITAN (n_features={len(FEATURE_COLS)})...")
    model = PITAN(
        n_raw_features = len(FEATURE_COLS),
        tcn_hidden     = HPARAMS['tcn_hidden'],
        lstm_hidden    = HPARAMS['lstm_hidden'],
        n_heads        = HPARAMS['n_heads'],
        dropout        = HPARAMS['dropout'],
        pv_a           = PFE_PV_A_DEFAULT,
        pv_b           = PFE_PV_B_DEFAULT,
        y_mean         = scaler_y_global.mean_[0],
        y_std          = scaler_y_global.scale_[0]
    ).to(DEVICE)

    history = train_pitan(
        model, dl_train, dl_val,
        n_epochs     = HPARAMS['n_epochs'],
        lr           = HPARAMS['lr'],
        weight_decay = HPARAMS['weight_decay'],
        lambda_F     = HPARAMS['lambda_F'],
        lambda_T     = HPARAMS['lambda_T'],
        lambda_m     = HPARAMS['lambda_m'],
    )

    print("\n[4] MC-Dropout inference...")
    y_true_test, y_mean_test, y_std_test = mc_predict(model, dl_test, ds_train.scaler_y, n_mc=HPARAMS['n_mc'])
    y_true_train, y_mean_train, _ = mc_predict(model, dl_train, ds_train.scaler_y, n_mc=1)

    print("\n[5] Performance metrics:")
    keep = outage_mask(df_test_raw)
    n_drop = int((~keep).sum())
    if n_drop:
        print(f"    [outages] excluding {n_drop} forced-outage target minutes from the score "
              f"(unit off while sun up); windows left intact.")
    m_te = evaluate(y_true_test[keep], y_mean_test[keep],
                    label=f"Test  ({'+'.join(TEST_DAYS)})")

    _off = WINDOW_LEN + PRED_HORIZON - 1
    _n = len(y_mean_test)
    _tgt = df_test_raw.iloc[_off:_off + _n]
    _pred = pd.DataFrame({
        'date':        _tgt['date'].values,
        'timestamp':   pd.to_datetime(_tgt['timestamp']).values,
        'h2_measured': y_true_test,
        'h2_pitan':    y_mean_test,
        'h2_pitan_std': y_std_test,
    })
    _pred.to_csv('ml_pitan_h2.csv', index=False)
    print(f"    [saved] ml_pitan_h2.csv  ({len(_pred)} test rows)")

    print("\n[6] Generating experimental figures...")
    plot_results(y_true_train, y_mean_train, y_true_test,  y_mean_test, y_std_test, history, df_test_raw, model)

    SHEET_NAME_SYNTH = 'Synthesized_Days'
    print(f"\n\n[7] Loading synthesized dataset from '{SHEET_NAME_SYNTH}'...")
    try:
        df_synth_all = load_and_preprocess(path=DATA_PATH, sheet=SHEET_NAME_SYNTH)
        print(f"    Loaded: {len(df_synth_all)} rows.")

        if len(df_synth_all) > WINDOW_LEN:
            print(f"  [Synth] Processing all synthesized days as a continuous sequence...")

            ds_synth = PVPEMDataset(df_synth_all, FEATURE_COLS,
                                    scaler_X=scaler_X_global, scaler_y=scaler_y_global)
            dl_synth = DataLoader(ds_synth, batch_size=HPARAMS['batch_size'], shuffle=False)

            _, y_mean_synth, y_std_synth = mc_predict(model, dl_synth, scaler_y_global, n_mc=HPARAMS['n_mc'])

            synth_G = df_synth_all['irradiance_W_m2'].values[WINDOW_LEN:]
            pv_a_learned = model.pfe.pv_a.item()
            pv_b_learned = model.pfe.pv_b.item()

            synth_P_dc = np.clip(pv_a_learned * synth_G + pv_b_learned, 0, None)
            synth_P_ac = synth_P_dc * INV_ETA_APPROX
            synth_P_L1 = synth_P_ac / 3.0

            synth_P_psu_in = np.clip(synth_P_L1 - L1_BOP_BASE, 0, None)
            synth_P_pem = np.where(synth_P_psu_in > 0,
                                   np.clip(synth_P_psu_in - PSU_P0, 0, None) * 0.94,
                                   0.0)
            n_stacks_synth = np.where(synth_P_pem > 1.0, np.clip(np.ceil(synth_P_pem / 1200.0), 1, 3), 0)

            C_PRED = '#e94560'
            C_BAND = '#e94560'

            t_ax = df_synth_all['timestamp'].iloc[WINDOW_LEN:].reset_index(drop=True)
            irr  = df_synth_all['irradiance_W_m2'].iloc[WINDOW_LEN:].reset_index(drop=True)

            fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

            ax = axes[0]
            ax.plot(t_ax, y_mean_synth, color=C_PRED, lw=1.8, label='PITAN prediction (mean)')
            ax.fill_between(t_ax,
                            y_mean_synth - 2 * y_std_synth,
                            y_mean_synth + 2 * y_std_synth,
                            alpha=0.20, color=C_BAND, label='±2σ MC-Dropout')
            ax.set_ylabel('Predicted H₂ Flow [sccm]')
            ax.set_title('PITAN Continuous Synthetic Prediction (Residual Physics Extrapolation)', fontweight='bold')
            ax.grid(True, alpha=0.2)
            ax.spines[['top','right']].set_visible(False)

            ax2_twin = ax.twinx()
            ax2_twin.plot(t_ax, irr, color='#FFC107', lw=1.2, alpha=0.5, label='G [W m⁻²]')
            ax2_twin.set_ylabel('Irradiance G [W m⁻²]', color='#FFC107')
            ax2_twin.tick_params(axis='y', labelcolor='#FFC107')

            lines_1, labels_1 = ax.get_legend_handles_labels()
            lines_2, labels_2 = ax2_twin.get_legend_handles_labels()
            ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', fontsize=9)

            ax_st = axes[1]
            ax_st.step(t_ax, n_stacks_synth, where='post', color='#9C27B0', lw=2.0, label='Active Stacks')
            ax_st.set_xlabel('Time')
            ax_st.set_ylabel('Active Stacks [#]')
            ax_st.set_yticks([0, 1, 2, 3])
            ax_st.grid(True, alpha=0.2, axis='y')
            ax_st.spines[['top','right']].set_visible(False)
            ax_st.legend(loc='upper left', fontsize=9)

            plt.tight_layout()
            plt.savefig('fig_synth_PITAN_continuous.png', dpi=150, bbox_inches='tight')
            plt.show()

    except Exception as e:
        print(f"  [!] Error processing synthesized data: {e}")

    print("\n" + "=" * 72)
    print("  PITAN complete.")
    print("=" * 72)
