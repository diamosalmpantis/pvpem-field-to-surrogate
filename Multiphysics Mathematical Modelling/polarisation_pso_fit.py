# -*- coding: utf-8 -*-
"""
Particle-swarm calibration of the PEM polarisation model (Layer 2).

Fits the lumped area-specific resistance and the anode/cathode exchange-current
densities to the measured current-voltage data by minimising cell-voltage residuals.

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

np.random.seed(42)

R_gas, F_fdy = 8.314, 96485.0
E0_std, V_TN = 1.229, 1.480
N_CELLS, A_CELL = 10, 30.0
DELTA_MEM, RH_MEM = 50.8e-6, 0.90
T_ref_act = 333.15
E_a_an, E_a_cat, z_el = 45000.0, 50000.0, 2
p_cat_bar, p_an_bar = 13.8, 0.3
I_CROSS = 5e-4
T_EFF = 323.15

CUR = dict(R0_hw=0.12, i_lim=4.0, alpha_an=0.75, alpha_cat=0.40,
           j0_an_ref=2.44e-3, j0_cat_ref=2.28e-3)

def nafion_sigma(T_K, RH=RH_MEM):
    lam = 14.0 * RH
    s_cm = max((0.00514 * lam - 0.00326) * np.exp(1268.0 * (1.0/303.0 - 1.0/T_K)), 1e-6)
    return s_cm * 100.0

def V_cell(i_cd, p, T_K=T_EFF):
    """Arrhenius Butler-Volmer cell voltage with fittable params dict p."""
    i_s = np.clip(i_cd, 1e-9, p['i_lim'] - 1e-9)
    p_sat = 6.1078e-3 * np.exp(17.694 * (T_K - 273.15) / (T_K - 34.85))
    p_sat = min(p_sat, 0.99 * min(p_cat_bar, p_an_bar))
    E_rev = (E0_std - 8.5e-4 * (T_K - 298.15)
             + (R_gas * T_K / (2 * F_fdy)) * np.log(max((p_cat_bar - p_sat)
               * np.sqrt(p_an_bar - p_sat), 1e-12)))
    Vt = R_gas * T_K / F_fdy
    j0a = p['j0_an_ref'] * np.exp(-E_a_an / R_gas * (1/T_K - 1/T_ref_act))
    j0c = p['j0_cat_ref'] * np.exp(-E_a_cat / R_gas * (1/T_K - 1/T_ref_act))
    eta_a = (Vt / (p['alpha_an'] * z_el)) * np.arcsinh(i_s / (2*j0a)) \
          + (Vt / (p['alpha_cat'] * z_el)) * np.arcsinh(i_s / (2*j0c))
    R_mem = (DELTA_MEM / nafion_sigma(T_K)) * 1e4
    V_ohm = (R_mem + p['R0_hw']) * i_s
    V_con = (R_gas * T_K / (2 * p['alpha_an'] * F_fdy)) * np.log(p['i_lim'] / (p['i_lim'] - i_s))
    V_cross = I_CROSS * R_mem
    return E_rev + eta_a + V_ohm + V_con + V_cross

df = pd.read_excel('PV_PEM_Combined_Dataset.xlsx', sheet_name='Combined_6Days')
i_all = pd.to_numeric(df['pem_cell_current_A'], errors='coerce').values / A_CELL
V_all = pd.to_numeric(df['pem_cell_voltage_V'], errors='coerce').values / N_CELLS
P_all = pd.to_numeric(df['pem_cell_power_W'], errors='coerce').values
ok = (P_all > 50) & (i_all > 0.05) & (V_all > 1.4) & (V_all < 2.6)
i_m, V_m = i_all[ok], V_all[ok]

bins = np.arange(0.05, 2.45, 0.1)
i_fit, V_fit = [], []
idx = np.digitize(i_m, bins)
for b in range(1, len(bins)):
    m = idx == b
    if m.sum() > 5:
        i_fit.append(np.median(i_m[m])); V_fit.append(np.median(V_m[m]))
i_fit, V_fit = np.array(i_fit), np.array(V_fit)
print(f"Fitting to {len(i_fit)} binned-median points  ({ok.sum()} raw active points)")

FIX = dict(alpha_an=0.75, alpha_cat=0.50, i_lim=4.0)
lower = np.array([0.02,  5e-4,  5e-5])
upper = np.array([0.20,  1e-2,  5e-3])
KEYS = ['R0_hw', 'j0_an_ref', 'j0_cat_ref']

def unpack(x):
    return {**FIX, **dict(zip(KEYS, x))}

def cost(x):
    p = unpack(x)
    Vmod = np.array([V_cell(i, p) for i in i_fit])
    return np.mean((V_fit - Vmod) ** 2)

class Particle:
    def __init__(self):
        self.pos = np.random.uniform(lower, upper)
        self.vel = np.zeros_like(self.pos)
        self.best = self.pos.copy()
        self.best_f = cost(self.pos)

def PSO(pop=40, iters=120, w=0.6, c1=1.5, c2=1.5):
    parts = [Particle() for _ in range(pop)]
    gbest = min(parts, key=lambda p: p.best_f)
    g, gf = gbest.best.copy(), gbest.best_f
    for _ in range(iters):
        for p in parts:
            r1, r2 = np.random.rand(len(g)), np.random.rand(len(g))
            p.vel = w*p.vel + c1*r1*(p.best - p.pos) + c2*r2*(g - p.pos)
            p.pos = np.clip(p.pos + p.vel, lower, upper)
            f = cost(p.pos)
            if f < p.best_f:
                p.best, p.best_f = p.pos.copy(), f
                if f < gf:
                    g, gf = p.pos.copy(), f
    return g, gf

best, best_f = PSO()
fit = unpack(best)
T_CUR_PLOT = 308.15
rmse_fit = np.sqrt(np.mean((V_fit - np.array([V_cell(i, fit, T_EFF) for i in i_fit])) ** 2))
rmse_cur = np.sqrt(np.mean((V_fit - np.array([V_cell(i, CUR, T_CUR_PLOT) for i in i_fit])) ** 2))

print("\n" + "=" * 60)
print("  PSO-FITTED POLARISATION PARAMETERS  (T_eff = %.0f °C)" % (T_EFF - 273.15))
print("=" * 60)
for k in KEYS:
    print(f"    {k:12s} = {fit[k]:.4g}   (was {CUR[k]:.4g})")
print(f"\n    RMSE fitted : {rmse_fit*1000:.1f} mV/cell   (current model: {rmse_cur*1000:.1f} mV/cell)")
print("=" * 60)

irng = np.linspace(0.02, 2.4, 300)
Vcur = [V_cell(i, CUR, T_CUR_PLOT) for i in irng]
Vnew = [V_cell(i, fit, T_EFF) for i in irng]

fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.scatter(i_m, V_m, s=5, c='#1a1a2e', alpha=0.25, label='Measured (all 6 days)')
ax.scatter(i_fit, V_fit, s=45, c='#111', marker='D', zorder=5, label='Binned median (fit target)')
ax.plot(irng, Vcur, color='#e94560', lw=2.2, ls='--',
        label=f'Current model @35°C — over-predicts  (RMSE {rmse_cur*1000:.0f} mV)')
ax.plot(irng, Vnew, color='#2196F3', lw=2.6,
        label=f'PSO-fitted @{T_EFF-273.15:.0f}°C  (RMSE {rmse_fit*1000:.0f} mV)')
ax.axhline(V_TN, color='grey', ls=':', lw=1.3, label=f'V_tn = {V_TN} V (HHV)')
ax.set_xlabel('Current density  i  [A cm⁻²]', fontsize=12)
ax.set_ylabel('Cell voltage  V_cell  [V]', fontsize=12)
ax.set_xlim(0, 2.45); ax.set_ylim(1.35, 2.35)
ax.grid(True, alpha=0.25); ax.spines[['top', 'right']].set_visible(False)
ax.legend(fontsize=11, loc='lower right')
plt.tight_layout()
plt.savefig('fig_polarisation_PSO_fit.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved fig_polarisation_PSO_fit.png")

pd.Series({**fit, 'T_eff_K': T_EFF, 'rmse_mV': rmse_fit*1000}).to_json('polarisation_fit_params.json', indent=2)
print("Saved polarisation_fit_params.json")

import sys as _sys_g
try:
    _sys_g.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

TRAIN_DAYS = ['Dec08', 'Dec10', 'Jun26', 'Jun30']
mtr = df['date'].isin(TRAIN_DAYS).values & ok
i_mt, V_mt = i_all[mtr], V_all[mtr]
i_fit_t, V_fit_t = [], []
idx_t = np.digitize(i_mt, bins)
for b in range(1, len(bins)):
    m = idx_t == b
    if m.sum() > 5:
        i_fit_t.append(np.median(i_mt[m])); V_fit_t.append(np.median(V_mt[m]))
i_fit, V_fit = np.array(i_fit_t), np.array(V_fit_t)
print(f"\n[hold-out] refit on 4 train days {TRAIN_DAYS}: "
      f"{len(i_fit)} binned points ({mtr.sum()} raw active)")
best_t, best_ft = PSO()
fit_t = unpack(best_t)
rmse_t = np.sqrt(np.mean((V_fit - np.array([V_cell(i, fit_t, T_EFF) for i in i_fit])) ** 2))
print("  train-only PSO params (6-day value in brackets):")
for k in KEYS:
    print(f"    {k:12s} = {fit_t[k]:.4g}   [{fit[k]:.4g}]")
print(f"  RMSE train-only : {rmse_t*1000:.1f} mV/cell")
pd.Series({**fit_t, 'T_eff_K': T_EFF, 'rmse_mV': rmse_t*1000,
           'train_days': ",".join(TRAIN_DAYS)}).to_json('polarisation_fit_params_train4.json', indent=2)
print("Saved polarisation_fit_params_train4.json")
