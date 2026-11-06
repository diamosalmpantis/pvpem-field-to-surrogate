# -*- coding: utf-8 -*-
"""
Multiphysics grey-box model of an AC-coupled PV-PEM electrolysis plant (Layer 2).

Forward chain: PV array -> 3-phase inverter -> single-phase rectifier -> PEM stack
-> dry hydrogen. Couples a Butler-Volmer / Nernst / Springer-Nafion cell model with
inverter and rectifier loss models, first-order RC thermal dynamics, and a
balance-of-plant representation. Runs in three validation modes: full weather-driven
chain, DC grey-box, and L1-power grey-box.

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
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import warnings
import os
import json
warnings.filterwarnings('ignore')
try:
    _sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

print("=" * 72)
print("  Solar → PEM Hydrogen  |  Physics Emulator  v4.5")
print("  Explicit IGBT Inverter + Sequential Staging + True BOP")
print("=" * 72)

DATA_PATH  = '../PV_PEM_Combined_Dataset.xlsx'
SHEET_NAME = 'Combined_6Days'

EXCLUDE_FORCED_OUTAGES = True

DAY_CONFIGS = {
    "Dec08": {"date_str": "2025-12-08", "weather": "Partly cloudy"},
    "Dec10": {"date_str": "2025-12-10", "weather": "Clear sky"},
    "Dec11": {"date_str": "2025-12-11", "weather": "Partly cloudy"},
    "Jun26": {"date_str": "2026-06-26", "weather": "Sunny / tropical (~40 C)"},
    "Jun30": {"date_str": "2026-06-30", "weather": "Cloudy, no rain"},
    "Jul01": {"date_str": "2026-07-01", "weather": "Rainy, AM thunderstorm"},
}

_CAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'calibration.json')
try:
    with open(_CAL_PATH, encoding='utf-8') as _f:
        _CAL = json.load(_f)
    P_EFF_PV   = float(_CAL['p_eff_W'])
    GAMMA_P_PV = float(_CAL['gamma_p'])
    K_TCELL_PV = float(_CAL['k_tcell'])
except Exception as _e:
    print(f"  [!] calibration.json not loaded ({_e}); using defaults for reconstructed PV.")
    P_EFF_PV, GAMMA_P_PV, K_TCELL_PV = 10003.0, -0.004, (45.0 - 20.0) / 800.0

def _col_to_C(x):
    """Drying-column temperature in Celsius. Pass-through with a wide sanity clip.

    ⚠ CORRECTED 2026-07-18. This previously (a) subtracted 273.15 from any value
    above 200, on the false assumption of Kelvin/Celsius switching, and (b) discarded
    everything above 130 C as a "glitch". Both were wrong, and together they deleted
    or corrupted the entire thermal-regeneration half of the TSA cycle.

    The channel is in Celsius throughout: zero single-sample changes above 200 in
    86 338 samples (a unit switch would be ~273), the traces are smooth heating and
    cooling curves, and the two columns are hot simultaneously 0.0 % of the time —
    they alternate perfectly, which is exactly how thermal swing adsorption works.
    Molecular-sieve regeneration at 200-370 C is normal.
    """
    c = np.asarray(x, float)
    return np.where((c >= -10.0) & (c <= 450.0), c, np.nan)

def _t_hours(df_exp, N):
    """Time-of-day axis in hours for a day slice (falls back to a minute index)."""
    if 'time_of_day_h' in df_exp.columns:
        return pd.to_numeric(df_exp['time_of_day_h'], errors='coerce').values[:N]
    if 'timestamp' in df_exp.columns:
        ts = pd.to_datetime(df_exp['timestamp'])
        return (ts.dt.hour + ts.dt.minute / 60.0).values[:N]
    return np.arange(N) / 60.0

def pv_from_reconstructed(G_est, T_amb_C):
    """PV DC power from the reconstructed irradiance, via the reconstruction's own
    forward model:  P_dc = P_eff·(G/1000)·[1 + γ·(T_cell − 25)],  T_cell = T_amb + k·G.
    By construction this returns the measured DC power (perfect PV stage)."""
    G = max(0.0, float(G_est))
    if G < 1.0:
        return 0.0
    T_cell = T_amb_C + K_TCELL_PV * G
    return max(0.0, P_EFF_PV * (G / 1000.0) * (1.0 + GAMMA_P_PV * (T_cell - 25.0)))

PEM_P_MAX_W    = 1450.0
PEM_Q_MAX_SCCM = 4000.0
N_STACKS       = 1
PEM_L1_MAX     = 1500.0

R_gas   = 8.314
F_fdy   = 96485
k_B     = 1.38e-23
q_e     = 1.602e-19
pi      = np.pi

E0_std          = 1.229
V_thermoneutral = 1.480
LHV_H2_Nm3      = 3.0
HHV_H2_Nm3      = 3.54
Vm_STP          = 22414.0

Iph_ref   = 9.0
Is_ref    = 2e-10
Rs_cell   = 0.005
Rsh_cell  = 300.0
n_id      = 1.05
T_ref_pv  = 298.15
Eg_Si     = 1.121

Ns_cells  = 60
N_mod_s   = 10
Np_str    = 1
Ns_total  = Ns_cells * N_mod_s
P_DC_MAX  = 10000.0
NOCT      = 45.0
PV_SCALE_INIT = 1.0

INV_P_RATED    = 8000.0
INV_V_AC       = 400.0
INV_F_SW       = 16e3
INV_P_IRON     = 15.0
INV_k1         = 0.008
INV_k2         = 2.5e-6
INV_T_J_REF    = 298.15
INV_ALPHA_SW   = 1.8e-3
INV_ALPHA_COND = 2.3
INV_R_TH       = 0.08
INV_C_TH       = 800.0
INV_T_MIN_ON   = 30.0
INV_T_J_INIT   = 303.15

V_AC_NOM    = 240.0
L1_FRAC     = 1.0/3.0
L1_BASELINE = 110.0
L1_BOP_BASE = 50.0
PEM_L1_MIN  = 50.0

PSU_P_RATED    = 1000.0
PSU_V_F_DIODE  = 0.85
PSU_N_DIODE    = 2
PSU_R_DS0      = 0.18
PSU_ALPHA_RDSN = 2.4
PSU_R_CU       = 0.32
PSU_K_FE       = 0.40
PSU_BETA_FE    = 1.5
PSU_F_SW_PSU   = 100e3
PSU_V_F_SBD    = 0.55
PSU_P_CTRL     = 8.0
PSU_PF         = 0.72
PSU_T_J_REF    = 298.15
PSU_R_TH       = 0.12
PSU_C_TH       = 600.0
PSU_T_J_INIT   = 303.15

N_CELLS    = 10
A_CELL     = 30.0
T_OP_K     = 323.15
DELTA_MEM  = 50.8e-6
RH_MEM     = 0.90

j0_an_ref  = 0.894e-3
j0_cat_ref = 5.0e-5
E_a_an     = 45000.0
E_a_cat    = 50000.0
T_ref_act  = 333.15
alpha_an   = 0.75
alpha_cat  = 0.50
z_el       = 2

R0_hw      = 0.143

i_lim      = 4.0
k_mt       = 0.001
n_mt       = 2.0

p_cat_bar  = 13.8
p_an_bar   = 0.3

ETA_F      = 0.98
I_CROSS    = 5e-4

TAU_THERM    = 45.0
C_TH_STACK   = 500.0

PUMP_MAX_W   = 50.0
PUMP_MAX_RPM = 875.0
FAN_MAX_W    = 30.0
FAN_MAX_RPM  = 2211.0
CTRL_W       = 22.0
TAU_GAS      = 2.5

print("[1] Constants + parameters loaded.")

def pv_cell_current(V, Iph, Is, Rs, Rsh, n, Ns, T_K, tol=1e-7, max_iter=60):
    """Solve I from the implicit single-diode equation (Newton-Raphson)."""
    Vt_s = n * Ns * (k_B * T_K / q_e)
    Rs_s = Rs * Ns
    Rsh_s = Rsh * Ns
    I = float(Iph)

    for _ in range(max_iter):
        x  = np.clip((V + I * Rs_s) / Vt_s, -200, 200)
        f  = Iph - Is * (np.exp(x) - 1) - (V + I * Rs_s) / Rsh_s - I
        df = -Is * (Rs_s / Vt_s) * np.exp(x) - Rs_s / Rsh_s - 1.0
        dI = -f / (df + 1e-20)
        I += dI
        if abs(dI) < tol:
            break
    return float(np.clip(I, 0.0, Iph * 1.05))

def pv_string_power(G, T_amb_C, Ns_tot, Np=1, V_op=None,
                    NOCT=NOCT, irr_ref=800, T_ref_amb=20):
    """
    Compute PV string P at a given operating voltage V_op.
    If V_op is None, returns (Iph, Is, Voc) for external MPPT use.
    """
    if G < 2.0:
        return 0.0, 0.0, 0.0
    T_cell_C = float(T_amb_C) + (NOCT - T_ref_amb) * (G / irr_ref)
    T_cell_C = float(np.clip(T_cell_C, -10, 85))
    T_cell_K = T_cell_C + 273.15

    Iph = Iph_ref * (G / 1000.0) * (1.0 + 0.0005 * (T_cell_C - 25.0))
    Is  = Is_ref * (T_cell_K / T_ref_pv)**3 * np.exp(
              (Eg_Si * q_e / (n_id * k_B)) * (1.0/T_ref_pv - 1.0/T_cell_K))
    Vt  = n_id * Ns_tot * k_B * T_cell_K / q_e
    Voc = Vt * np.log(max(Iph / (Is + 1e-30) + 1, 1.1))

    if V_op is None:
        return Iph, Is, Voc

    I = pv_cell_current(V_op, Iph, Is, Rs_cell, Rsh_cell, n_id, Ns_tot, T_cell_K)
    P = max(0.0, V_op * I * Np)
    return P, I, V_op

class Physics_MPPT:
    """
    Instantaneous Maximum Power Point Tracker.
    For a 1-minute simulation step, a real inverter has already perfectly
    found the MPP. This sweeps the local voltage space to find the exact peak.
    """
    def __init__(self):
        self.V_op = Ns_total * 0.6 * 0.8

    def update(self, G, T_amb_C, pv_scale):
        if G < 2.0:
            return 0.0, self.V_op

        _, _, Voc = pv_string_power(G, T_amb_C, Ns_total, Np_str)

        v_sweep = np.linspace(Voc * 0.6, Voc * 0.95, 15)
        best_p = 0.0
        best_v = self.V_op

        for v in v_sweep:
            p, _, _ = pv_string_power(G, T_amb_C, Ns_total, Np_str, V_op=v)
            if p > best_p:
                best_p = p
                best_v = v

        self.V_op = best_v

        P_dc = 2.0 * best_p * pv_scale
        P_dc = float(np.clip(P_dc, 0.0, P_DC_MAX))

        return P_dc, self.V_op

class IGBTInverter:
    """3-phase IGBT solar inverter with explicit loss model and junction-temperature feedback."""
    def __init__(self):
        self.T_j = INV_T_J_INIT

    def _losses(self, P_out):
        T_ratio   = self.T_j / INV_T_J_REF
        k2_T      = INV_k2 * T_ratio**INV_ALPHA_COND
        k1_T      = INV_k1 * (1.0 + INV_ALPHA_SW * (self.T_j - INV_T_J_REF))
        P_iron_T  = INV_P_IRON * (1.0 + 0.5e-3 * (self.T_j - INV_T_J_REF))
        return P_iron_T + k1_T * P_out + k2_T * P_out**2

    def step(self, P_dc, T_amb_K, dt_s=60.0):
        if P_dc < INV_T_MIN_ON:
            P_loss = INV_P_IRON * 0.3
            P_ac   = 0.0
            eta    = 0.0
        else:
            P_ac_est = P_dc * 0.96
            for _ in range(5):
                P_loss_est = self._losses(P_ac_est)
                P_ac_new   = max(0.0, P_dc - P_loss_est)
                if abs(P_ac_new - P_ac_est) < 0.1:
                    break
                P_ac_est = 0.5 * P_ac_est + 0.5 * P_ac_new
            P_ac   = P_ac_est
            P_loss = max(0.0, P_dc - P_ac)
            eta    = P_ac / (P_dc + 1e-10)

        T_j_ss = T_amb_K + INV_R_TH * P_loss
        alpha  = 1.0 - np.exp(-dt_s / (INV_R_TH * INV_C_TH + 1e-10))
        self.T_j = float(np.clip(
            self.T_j + alpha * (T_j_ss - self.T_j), T_amb_K - 5, T_amb_K + 80))

        return float(eta), float(P_ac), float(P_loss)

class TwoStagePSU:
    """AC→DC power supply: uncontrolled diode bridge + isolated DC-DC converter."""
    def __init__(self):
        self.T_j = PSU_T_J_INIT

    def _rds_on(self):
        return PSU_R_DS0 * (self.T_j / PSU_T_J_REF)**PSU_ALPHA_RDSN

    def _core_loss(self, P_out):
        relative_pwr = max(P_out / (PSU_P_RATED + 1e-6), 0.01)
        return PSU_K_FE * (PSU_F_SW_PSU / 100e3)**PSU_BETA_FE * relative_pwr

    def step(self, P_psu_in, V_L1, T_amb_K, dt_s=60.0):
        if P_psu_in < 1.0:
            return 0.0, 0.0, 0.0

        I_avg_bridge = P_psu_in / max(V_L1, 1.0)
        P_diode1     = PSU_N_DIODE * PSU_V_F_DIODE * I_avg_bridge
        P_after_bridge = max(0.0, P_psu_in - P_diode1)

        V_dc_bus    = max(np.sqrt(2) * V_L1 - 2 * PSU_V_F_DIODE, 1.0)
        I_rms_prim  = P_after_bridge / max(V_dc_bus * 0.5, 1.0)

        P_mosfet    = self._rds_on() * I_rms_prim**2
        P_copper    = PSU_R_CU * I_rms_prim**2 * 1.5
        P_core      = self._core_loss(P_after_bridge)
        I_out_approx = P_after_bridge / 40.0
        P_diode2    = PSU_V_F_SBD * I_out_approx * 2.0
        P_ctrl_psu  = PSU_P_CTRL

        P_loss_total = P_diode1 + P_mosfet + P_copper + P_core + P_diode2 + P_ctrl_psu
        P_out        = max(0.0, P_psu_in - P_loss_total)
        eta_psu      = P_out / (P_psu_in + 1e-10)
        I_L1         = P_psu_in / (max(V_L1, 1.0) * PSU_PF)

        T_j_ss = T_amb_K + PSU_R_TH * P_loss_total
        alpha  = 1.0 - np.exp(-dt_s / (PSU_R_TH * PSU_C_TH + 1e-10))
        self.T_j = float(np.clip(
            self.T_j + alpha * (T_j_ss - self.T_j), T_amb_K - 5, T_amb_K + 80))

        return float(P_out), float(eta_psu), float(I_L1)

def nafion_sigma(T_K, RH=RH_MEM):
    lam   = 14.0 * RH
    s_cm  = max((0.00514 * lam - 0.00326) * np.exp(1268.0 * (1.0/303.0 - 1.0/T_K)), 1e-6)
    return s_cm * 100.0

def E_nernst(T_K, p_H2=p_cat_bar, p_O2=p_an_bar):
    k1    = 8.5e-4
    p_sat = 6.1078e-3 * np.exp(17.694 * (T_K - 273.15) / (T_K - 34.85))
    p_sat = min(p_sat, 0.99 * min(p_H2, p_O2))
    pH2   = max(p_H2 - p_sat, 1e-6)
    pO2   = max(p_O2 - p_sat, 1e-6)
    return float(E0_std - k1 * (T_K - 298.15)
                 + (R_gas * T_K / (2 * F_fdy)) * np.log(max(pH2 * np.sqrt(pO2), 1e-12)))

def exchange_current_density(T_K, j0_ref, E_a):
    """Temperature-dependent exchange current density (Arrhenius, García-Valverde 2012)."""
    return j0_ref * np.exp(-E_a / R_gas * (1.0 / T_K - 1.0 / T_ref_act))

def eta_activation(i_cd, T_K):
    """Butler-Volmer activation overpotential (OER + HER) with Arrhenius j0(T).

    Uses the arcsinh form of the Butler-Volmer inversion rather than the bare Tafel
    log of the thesis: the two coincide for j >> j0 but arcsinh stays physical (never
    negative) at the near-zero currents seen during standby/startup, where ln(j/j0)
    would diverge to a spurious negative overpotential.
    """
    i_s   = max(i_cd, 1e-9)
    Vt    = R_gas * T_K / F_fdy
    j0_an = exchange_current_density(T_K, j0_an_ref, E_a_an)
    j0_ct = exchange_current_density(T_K, j0_cat_ref, E_a_cat)
    eta_an  = (Vt / (alpha_an * z_el)) * np.arcsinh(i_s / (2.0 * j0_an))
    eta_cat = (Vt / (alpha_cat * z_el)) * np.arcsinh(i_s / (2.0 * j0_ct))
    return float(eta_an + eta_cat)

def V_ohmic(i_cd, T_K):
    sigma = nafion_sigma(T_K)
    R_mem = (DELTA_MEM / sigma) * 1e4
    return float((R_mem + R0_hw) * i_cd)

def V_mass_transport(i_cd, T_K=T_OP_K):
    """Concentration (mass-transport) overpotential, thesis form.

        U_conc = R·T / (2·α_an·F) · ln( j_lim / (j_lim − j) )

    Temperature-dependent (uses the actual stack T, not a fixed T_OP), and the
    empirical k_mt·(i/(i_lim−i))^n term is dropped — the García-Valverde
    concentration model already captures the rise toward the limiting current.
    """
    i_s = min(i_cd, i_lim - 1e-8)
    return float((R_gas * T_K / (2.0 * alpha_an * F_fdy)) * np.log(i_lim / (i_lim - i_s)))

def V_crossover(T_K):
    sigma = nafion_sigma(T_K)
    R_mem = (DELTA_MEM / sigma) * 1e4
    return float(I_CROSS * R_mem)

def pem_cell_voltage(i_cd, T_K):
    E_rev  = E_nernst(T_K)
    eta_a  = eta_activation(i_cd, T_K)
    V_ohm_ = V_ohmic(i_cd, T_K)
    V_mt_  = V_mass_transport(i_cd, T_K)
    V_cr_  = V_crossover(T_K)
    V_cell = float(np.clip(E_rev + eta_a + V_ohm_ + V_mt_ + V_cr_, 1.6, 2.8))
    return V_cell, (E_rev, eta_a, V_ohm_, V_mt_, V_cr_)

def pem_stack_solve(P_cell_W, T_K, n_iter=25):
    if P_cell_W < 1.0:
        V_oc, br = pem_cell_voltage(1e-8, T_K)
        return V_oc * N_CELLS, 0.0, 0.0, br

    I = P_cell_W / (1.75 * N_CELLS)
    breakdown = None
    for _ in range(n_iter):
        i_cd     = np.clip(I / A_CELL, 1e-9, i_lim - 1e-9)
        V_c, breakdown = pem_cell_voltage(i_cd, T_K)
        V_s      = V_c * N_CELLS
        I_new    = P_cell_W / (V_s + 1e-10)
        converged = abs(I_new - I) / (abs(I) + 1e-10) < 1e-5
        I        = 0.5 * I + 0.5 * I_new
        if converged:
            break

    I    = max(0.0, I)
    i_cd = I / A_CELL
    V_c, breakdown = pem_cell_voltage(i_cd, T_K)
    return float(V_c * N_CELLS), float(I), float(i_cd), breakdown

def h2_flow_sccm(I_stack, eta_F=ETA_F):
    n_mol_s = (N_CELLS * I_stack * eta_F) / (2.0 * F_fdy)
    return float(n_mol_s * 60.0 * Vm_STP)

def run_electrolyzer_cascade(P_in_total, T_stack_K):
    """
    Electrolyzer power staging.

    CORRECTED (6-day rebuild): the rig uses ONE HG 5U PRO 4000 LN unit, whose
    nameplate maximum is PEM_P_MAX_W = 1450 W (confirmed on the independent power
    meter, which peaks at 1480 W on Jun 26). The previous 3 × 1200 W cascade came
    from a different 3-unit stack configuration that is NOT the machine used here;
    it let the model draw up to 3600 W and fabricate hydrogen that cannot exist.

    Surplus PV above the electrolyzer maximum is exported to the grid (the system is
    grid-tied, not islanded), so power in excess of PEM_P_MAX_W is simply discarded.
    """
    max_p_per_stack = PEM_P_MAX_W
    p_rem = min(max(0.0, P_in_total), PEM_P_MAX_W)

    tot_I = 0.0
    tot_P_cell = 0.0
    tot_Q = 0.0
    tot_heat = 0.0
    active_cnt = 0

    v_plot, i_cd_plot = 0.0, 0.0
    br_plot = None

    for s in range(N_STACKS):
        p_s = min(max_p_per_stack, p_rem)
        if p_s > 1.0:
            V_s, I_s, i_cd_s, br_s = pem_stack_solve(p_s, T_stack_K)
            tot_I += I_s
            tot_P_cell += (V_s * I_s)
            tot_Q += h2_flow_sccm(I_s)
            tot_heat += max(0.0, (V_s/N_CELLS - V_thermoneutral) * I_s * N_CELLS)
            active_cnt += 1

            if s == 0:
                v_plot = V_s
                i_cd_plot = i_cd_s
                br_plot = br_s

        elif s == 0:
            v_plot, _, _, br_plot = pem_stack_solve(0.0, T_stack_K)
            i_cd_plot = 0.0

        p_rem -= p_s
        if p_rem <= 0:
            break

    if active_cnt == 0 and br_plot is None:
        v_plot, _, _, br_plot = pem_stack_solve(0.0, T_stack_K)
        i_cd_plot = 0.0

    return v_plot, tot_I, i_cd_plot, br_plot, tot_P_cell, tot_Q, tot_heat, active_cnt

def bop_power(P_cell_W, P_max=1000.0):
    if P_cell_W <= 0:
        return CTRL_W, 0.0, 0.0, 0.0, 0.0
    lf = min(1.0, P_cell_W / P_max)
    pw = PUMP_MAX_W * lf**3
    fw = FAN_MAX_W  * lf**3
    return (float(pw + fw + CTRL_W), float(PUMP_MAX_RPM * lf),
            float(FAN_MAX_RPM * lf), float(pw), float(fw))

def update_T_stack(T_prev_K, T_target_K, P_heat_W, dt_min=1.0):
    alpha = 1.0 - np.exp(-dt_min / TAU_THERM)
    dT    = (P_heat_W / C_TH_STACK) * dt_min
    return float(np.clip(T_prev_K + alpha * (T_target_K - T_prev_K) + dT, 270, 420))

print("[2] Physics functions defined (IGBT inverter + two-stage PSU + MPPT).")

METRIC_MASK = None

def _apply_mask(a, m):
    if METRIC_MASK is None or len(a) != len(METRIC_MASK):
        return a, m
    return a[METRIC_MASK], m[METRIC_MASK]

def nrmse(a, m):
    a, m = np.array(a, float), np.array(m, float)
    a, m = _apply_mask(a, m)
    ok   = ~np.isnan(a) & ~np.isnan(m)
    if ok.sum() < 2:
        return float('nan')
    rng = a[ok].max() - a[ok].min()
    return float(np.sqrt(np.mean((a[ok] - m[ok])**2)) / (rng + 1e-10) * 100)

def r2_score(a, m):
    a, m = np.array(a, float), np.array(m, float)
    a, m = _apply_mask(a, m)
    ok   = ~np.isnan(a) & ~np.isnan(m)
    if ok.sum() < 2:
        return float('nan')
    ss_r = np.sum((a[ok] - m[ok])**2)
    ss_t = np.sum((a[ok] - np.mean(a[ok]))**2)
    return float(1 - ss_r / (ss_t + 1e-20))

def run_simulation_for_day(day_key, config, df_all, is_synth=False, force_pv_scale=None):
    prefix_title = "[Synthesized] " if is_synth else ""
    print(f"\n{'='*72}")
    print(f"  SIMULATION: {day_key}  ({config['date_str']})")
    print(f"{'='*72}")

    df_exp = df_all[df_all['date'] == day_key].copy().reset_index(drop=True)

    global METRIC_MASK
    if EXCLUDE_FORCED_OUTAGES and 'unit_off_event' in df_exp.columns:
        METRIC_MASK = (df_exp['unit_off_event'].values == 0)
        n_drop = int((~METRIC_MASK).sum())
        if n_drop:
            print(f"  [outages] excluding {n_drop} forced-outage min from the metrics "
                  f"(unit off while sun up); traces still plotted in full.")
    else:
        METRIC_MASK = None

    if len(df_exp) == 0:
        print(f"  [!] No data for {day_key}. Skipping.")
        return None

    print(f"  Loaded {len(df_exp)} 1-min rows.")

    first_T_K_val = df_exp['drycol2_temp_K'].iloc[0] if 'drycol2_temp_K' in df_exp.columns else np.nan
    if pd.isna(first_T_K_val) or float(first_T_K_val) < 200 or float(first_T_K_val) > 450:
        first_T_K = float(df_exp.get('T_amb_C', pd.Series([12.0])).iloc[0]) + 273.15 + 10.0
    else:
        first_T_K = float(first_T_K_val)

    T_stack_K_init = float(np.clip(first_T_K, 270, 420))
    print(f"  Initial stack temperature: {T_stack_K_init - 273.15:.1f} °C "
          f"({T_stack_K_init:.1f} K)  — {'hot' if T_stack_K_init > 305 else 'cold'} start")

    if force_pv_scale is not None:
        PV_SCALE = force_pv_scale
    elif 'irradiance_W_m2' in df_exp.columns and 'inv_dc_power_W' in df_exp.columns and not is_synth:
        mask_cal = df_exp['irradiance_W_m2'] > 20
        G_cal    = df_exp.loc[mask_cal, 'irradiance_W_m2'].values[::8]
        T_cal    = df_exp.loc[mask_cal, 'T_amb_C'].values[::8]
        DC_cal   = df_exp.loc[mask_cal, 'inv_dc_power_W'].values[::8]

        temp_mppt = Physics_MPPT()
        raw_phy = []
        for g, t in zip(G_cal, T_cal):
            t_amb = float(t) if not np.isnan(t) else 12.0
            p, _ = temp_mppt.update(g, t_amb, 1.0)
            raw_phy.append(p)
        raw_phy = np.array(raw_phy)

        ok       = (raw_phy > 5) & (~np.isnan(DC_cal)) & (DC_cal > 50)
        PV_SCALE = float(np.clip(
            np.median(DC_cal[ok] / raw_phy[ok]) if ok.sum() > 3 else PV_SCALE_INIT,
            0.1, 5.0))
    else:
        PV_SCALE = PV_SCALE_INIT

    print(f"  PV physics scale factor: {PV_SCALE:.3f}")

    mppt    = Physics_MPPT()
    inv_obj = IGBTInverter()
    psu_obj = TwoStagePSU()
    inv_obj.T_j = INV_T_J_INIT
    psu_obj.T_j = PSU_T_J_INIT

    print("\n[FULL] Running Reconstructed-G → PV (exact) → IGBT Inv → 2-stage PSU → PEM...")
    T_stack_K = T_stack_K_init
    h2_filt   = 0.0
    rows = []

    for i, row in df_exp.iterrows():
        G_est = row.get('irradiance_est_W_m2', np.nan)
        if pd.isna(G_est):
            G_est = row.get('irradiance_W_m2', 0.0)
        G   = max(0.0, float(G_est) if not pd.isna(G_est) else 0.0)
        T_a = float(row.get('T_amb_C', 12.0))        if not pd.isna(row.get('T_amb_C')) else 12.0
        V_L1= float(row.get('L1_voltage_V', V_AC_NOM)) if not pd.isna(row.get('L1_voltage_V')) else V_AC_NOM
        T_aK= T_a + 273.15

        if not is_synth:
            P_dc = pv_from_reconstructed(G, T_a)
            V_mpp = 0.0
        else:
            P_dc, V_mpp = mppt.update(G, T_a, PV_SCALE)

        eta_inv, P_ac, P_inv_loss = inv_obj.step(P_dc, T_aK, dt_s=60.0)

        P_L1_avail = P_ac * L1_FRAC
        if G > 5.0:
            P_L1 = min(P_L1_avail, PEM_L1_MAX)
            P_psu_in = max(0.0, P_L1 - L1_BOP_BASE)
        else:
            P_L1 = 0.0
            P_psu_in = 0.0

        P_pem_in, eta_psu, I_L1_sim = 0.0, 0.0, 0.0
        if P_psu_in > 2.0:
            P_pem_in, eta_psu, I_L1_sim = psu_obj.step(P_psu_in, V_L1, T_aK, dt_s=60.0)

        V_stack, I_stack_tot, i_cd, br, P_cell_actual, Q_inst, P_heat_tot, n_stacks_on = run_electrolyzer_cascade(P_pem_in, T_stack_K)
        E_rev_v, eta_act_v, V_ohm_v, V_mt_v, V_cr_v = br
        pem_on = n_stacks_on > 0

        T_tgt  = T_OP_K if pem_on else (T_aK + 5)
        avg_heat = (P_heat_tot / n_stacks_on) if pem_on else 0.0
        T_stack_K = update_T_stack(T_stack_K, T_tgt, avg_heat)

        h2_filt += (1.0 / (TAU_GAS + 1e-10)) * (Q_inst - h2_filt)

        P_bop, rpm_pump, rpm_fan, P_pump, P_fan = bop_power(P_cell_actual, P_max=PEM_P_MAX_W)

        eps = 1e-10
        Q_Nm3h  = Q_inst * 60.0 / 1e6
        P_lhv   = Q_Nm3h * LHV_H2_Nm3 * 1e3
        SEC      = (P_cell_actual / 1000.0) / (Q_Nm3h + eps) if Q_Nm3h > 1e-6 else None
        volt_eff = (V_thermoneutral / (V_stack / N_CELLS + eps)) * 100 if V_stack > 0 else 0

        rows.append(dict(
            G_Wm2=G, T_amb_C=T_a, T_stack_C=T_stack_K - 273.15,
            V_mpp_V=V_mpp,
            P_dc_W=P_dc, P_ac_W=P_ac,
            eta_inv_pct=eta_inv * 100, P_inv_loss_W=P_inv_loss,
            T_j_inv_C=inv_obj.T_j - 273.15,
            P_L1_W=P_L1, I_L1_A=I_L1_sim,
            P_pem_in_W=P_pem_in, eta_psu_pct=eta_psu * 100,
            T_j_psu_C=psu_obj.T_j - 273.15,
            V_stack_V=V_stack, I_stack_A=I_stack_tot, i_density_Acm2=i_cd,
            P_cell_W=P_cell_actual,
            V_per_cell_V=V_stack / N_CELLS if N_CELLS > 0 else 0,
            E_rev_V=E_rev_v, eta_act_V=eta_act_v,
            V_ohm_V=V_ohm_v, V_mt_V=V_mt_v, V_cross_V=V_cr_v,
            P_heat_W=P_heat_tot,
            H2_inst_sccm=Q_inst, H2_filt_sccm=h2_filt,
            H2_Nm3h=Q_Nm3h, P_lhv_W=P_lhv,
            P_bop_W=P_bop, P_pump_W=P_pump, P_fan_W=P_fan,
            pump_rpm=rpm_pump, fan_rpm=rpm_fan,
            SEC_kWh_Nm3=SEC, volt_eff_pct=volt_eff,
            eff_L1_H2_pct=(P_lhv / (P_L1 + eps)) * 100 if P_L1 > 0 else 0,
            eff_solar_H2_pct=(P_lhv / (P_ac + eps)) * 100 if P_ac > 0 else 0,
            n_stacks_on=n_stacks_on
        ))

    df_sim = pd.DataFrame(rows)

    df_gb_pv = pd.DataFrame()
    if 'inv_dc_power_W' in df_exp.columns and not is_synth:
        print("[GB-PV] Experimental DC → IGBT Inv → PSU → PEM...")
        inv_gbpv = IGBTInverter(); psu_gbpv = TwoStagePSU()
        T_stack_gb_pv = T_stack_K_init; h2_filt_gb_pv = 0.0
        gb_pv_rows = []

        for i, row in df_exp.iterrows():
            DC_real = float(row.get('inv_dc_power_W', 0.0)) if not pd.isna(row.get('inv_dc_power_W')) else 0.0
            T_a     = float(row.get('T_amb_C', 12.0))       if not pd.isna(row.get('T_amb_C')) else 12.0
            V_L1    = float(row.get('L1_voltage_V', V_AC_NOM)) if not pd.isna(row.get('L1_voltage_V')) else V_AC_NOM
            G       = float(row.get('irradiance_W_m2', 0.0)) if not pd.isna(row.get('irradiance_W_m2')) else 0.0
            T_aK    = T_a + 273.15

            eta_i, P_ac_pv, _ = inv_gbpv.step(DC_real, T_aK)
            P_L1_avail_pv = P_ac_pv * L1_FRAC

            if DC_real > 5.0:
                P_L1_pv = min(P_L1_avail_pv, PEM_L1_MAX)
                P_psu_in_pv = max(0.0, P_L1_pv - L1_BOP_BASE)
            else:
                P_L1_pv = 0.0
                P_psu_in_pv = 0.0

            P_pem_pv, eta_p, _ = 0.0, 0.0, 0.0
            if P_psu_in_pv > 2.0:
                P_pem_pv, eta_p, _ = psu_gbpv.step(P_psu_in_pv, V_L1, T_aK)

            V_pv, I_pv_tot, _, _, P_cell_pv, Q_pv, P_heat_tot, n_stacks_on_pv = run_electrolyzer_cascade(P_pem_pv, T_stack_gb_pv)

            h2_filt_gb_pv += (1.0 / (TAU_GAS + 1e-10)) * (Q_pv - h2_filt_gb_pv)
            T_tgt_pv = T_OP_K if n_stacks_on_pv > 0 else (T_aK + 5)
            avg_heat_pv = (P_heat_tot / n_stacks_on_pv) if n_stacks_on_pv > 0 else 0.0
            T_stack_gb_pv = update_T_stack(T_stack_gb_pv, T_tgt_pv, avg_heat_pv)

            gb_pv_rows.append(dict(
                P_ac_W=P_ac_pv, P_L1_W=P_L1_pv, P_pem_in_W=P_pem_pv,
                eta_psu_pct=eta_p * 100,
                V_stack_V=V_pv, I_stack_A=I_pv_tot,
                P_cell_W=P_cell_pv, H2_filt_sccm=h2_filt_gb_pv,
                n_stacks_on=n_stacks_on_pv
            ))
        df_gb_pv = pd.DataFrame(gb_pv_rows)

    df_gb = pd.DataFrame()
    if 'L1_active_power_W' in df_exp.columns and not is_synth:
        print("[GB-PEM] Experimental L1 → 2-stage PSU → PEM...")
        psu_gbpem = TwoStagePSU()
        T_stack_gb = T_stack_K_init; h2_filt_gb = 0.0
        gb_rows = []

        for i, row in df_exp.iterrows():
            L1_real = float(row.get('L1_active_power_W', 0.0)) if not pd.isna(row.get('L1_active_power_W')) else 0.0
            V_L1    = float(row.get('L1_voltage_V', V_AC_NOM)) if not pd.isna(row.get('L1_voltage_V')) else V_AC_NOM
            T_a     = float(row.get('T_amb_C', 12.0))          if not pd.isna(row.get('T_amb_C')) else 12.0
            G       = float(row.get('irradiance_W_m2', 0.0)) if not pd.isna(row.get('irradiance_W_m2')) else 0.0
            T_aK    = T_a + 273.15

            if L1_real < 50.0 or G < 5.0:
                P_psu_in_gb = 0.0
            else:
                P_psu_in_gb = max(0.0, L1_real - L1_BOP_BASE)

            P_pem_gb, eta_gb, _ = 0.0, 0.0, 0.0
            if P_psu_in_gb > 2.0:
                P_pem_gb, eta_gb, _ = psu_gbpem.step(P_psu_in_gb, V_L1, T_aK)

            V_gb, I_gb_tot, _, _, P_cell_gb, Q_gb, P_heat_tot, n_stacks_on_gb = run_electrolyzer_cascade(P_pem_gb, T_stack_gb)

            h2_filt_gb += (1.0 / (TAU_GAS + 1e-10)) * (Q_gb - h2_filt_gb)
            T_tgt_gb = T_OP_K if n_stacks_on_gb > 0 else (T_aK + 5)
            avg_heat_gb = (P_heat_tot / n_stacks_on_gb) if n_stacks_on_gb > 0 else 0.0
            T_stack_gb = update_T_stack(T_stack_gb, T_tgt_gb, avg_heat_gb)

            gb_rows.append(dict(
                V_stack_V=V_gb, I_stack_A=I_gb_tot, P_cell_W=P_cell_gb,
                H2_filt_sccm=h2_filt_gb, eta_psu_pct=eta_gb * 100,
                n_stacks_on=n_stacks_on_gb
            ))
        df_gb = pd.DataFrame(gb_rows)

    N = min(len(df_sim), len(df_exp))
    df_s, df_e = df_sim.iloc[:N].copy(), df_exp.iloc[:N].copy()

    metrics = {'Day': day_key}
    metrics['calibrated_pv_scale'] = PV_SCALE

    if 'inv_dc_power_W' in df_e.columns and not is_synth:
        metrics['PV_NRMSE'] = nrmse(df_e['inv_dc_power_W'].values, df_s['P_dc_W'].values)
        metrics['PV_R2'] = r2_score(df_e['inv_dc_power_W'].values, df_s['P_dc_W'].values)

    if 'pem_h2_flow_std_sccm' in df_e.columns and not is_synth:
        h2_e = pd.to_numeric(df_e['pem_h2_flow_std_sccm'], errors='coerce').values
        metrics['H2_NRMSE'] = nrmse(h2_e, df_s['H2_filt_sccm'].values)
        metrics['H2_R2'] = r2_score(h2_e, df_s['H2_filt_sccm'].values)
        metrics['H2_GB_PV_NRMSE'] = nrmse(h2_e, df_gb_pv['H2_filt_sccm'].values[:N]) if not df_gb_pv.empty and 'H2_filt_sccm' in df_gb_pv.columns else np.nan
        metrics['H2_GB_PEM_NRMSE'] = nrmse(h2_e, df_gb['H2_filt_sccm'].values[:N]) if not df_gb.empty and 'H2_filt_sccm' in df_gb.columns else np.nan

        keep = METRIC_MASK if (METRIC_MASK is not None and len(METRIC_MASK) == N) else np.ones(N, bool)
        metrics['_h2_meas'] = h2_e[:N][keep]
        metrics['_h2_full'] = df_s['H2_filt_sccm'].values[:N][keep]
        metrics['_h2_elec'] = (df_gb['H2_filt_sccm'].values[:N][keep]
                               if not df_gb.empty and 'H2_filt_sccm' in df_gb.columns
                               else np.full(int(keep.sum()), np.nan))
        metrics['_full_meas'] = h2_e[:N]
        metrics['_full_model'] = df_s['H2_filt_sccm'].values[:N]
        metrics['_full_elec'] = (df_gb['H2_filt_sccm'].values[:N]
                                 if not df_gb.empty and 'H2_filt_sccm' in df_gb.columns
                                 else np.full(N, np.nan))
        metrics['_full_ts'] = (pd.to_datetime(df_e['timestamp']).values[:N]
                               if 'timestamp' in df_e.columns else np.arange(N))

    active = df_s['P_cell_W'] > 10
    print(f"\n  Power conditioning efficiency (active hours, median):")
    eta_inv_med = df_s.loc[active, 'eta_inv_pct'].median() if active.any() else 0
    eta_psu_med = df_s.loc[active, 'eta_psu_pct'].median() if active.any() else 0
    T_j_inv_med = df_s.loc[active, 'T_j_inv_C'].median() if active.any() else 0
    T_j_psu_med = df_s.loc[active, 'T_j_psu_C'].median() if active.any() else 0
    print(f"    IGBT Inverter η : {eta_inv_med:.1f} %    T_j = {T_j_inv_med:.1f} °C")
    print(f"    Two-stage PSU η : {eta_psu_med:.1f} %    T_j = {T_j_psu_med:.1f} °C")

    print("\n[Plots] Generating figures...")

    C_EXP = '#1a1a2e'; C_SIM = '#e94560'; C_GB_PEM = '#2196F3'; C_GB_PV = '#4CAF50'
    t_ax = np.arange(N)

    def _fmt(ax, ylabel, title=None, ylim=None):
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, alpha=0.18, ls='--')
        ax.spines[['top', 'right']].set_visible(False)
        if title: ax.set_title(title, fontsize=10, fontweight='bold', pad=4)
        if ylim:
            lo, min_top = ylim
            ys = np.concatenate([np.asarray(l.get_ydata(), float)
                                 for l in ax.get_lines() if len(l.get_ydata())]) \
                if ax.get_lines() else np.array([min_top])
            ys = ys[np.isfinite(ys)]
            dmax = np.nanmax(ys) if ys.size else min_top
            ax.set_ylim(lo, max(min_top, 1.12 * dmax))

    def _xax(ax):
        n_ticks = len(t_ax)
        step = max(1, n_ticks // 8)
        tks  = np.arange(0, n_ticks, step)
        t0   = df_exp.get('timestamp', pd.Series([None])).iloc[0]
        if t0 is not None:
            labels = [
                pd.Timestamp(t0) + pd.Timedelta(minutes=int(t))
                for t in tks
            ]
            ax.set_xticks(tks)
            ax.set_xticklabels([l.strftime('%H:%M') for l in labels],
                               rotation=45, fontsize=8)
        ax.set_xlabel('Time (HH:MM)', fontsize=9)

    legend_els = [
        Line2D([0],[0], color=C_SIM, lw=1.8, ls='--', label='Model — full system (solar → H₂)'),
    ]
    if not is_synth:
        legend_els.insert(0, Line2D([0],[0], color=C_EXP, lw=2.0, label='Measured'))
        if not df_gb.empty:
            legend_els.append(Line2D([0],[0], color=C_GB_PEM, lw=1.6, ls=':',
                                     label='Model — electrolyzer only (from measured power)'))

    fig, axes = plt.subplots(3, 2, figsize=(16, 13), sharex=True)
    fig.suptitle(
        f"Fig 1 — {prefix_title}Solar → H₂  Power Cascade  |  {day_key}\n"
        f"Measured vs model, stage by stage",
        fontsize=12, fontweight='bold', y=0.99)

    panels = [
        (axes[0,0], 'inv_dc_power_W',    'P_dc_W',       None,           None,
         'PV DC Power [W]  (from reconstructed irradiance)', (0, 1000)),
        (axes[0,1], 'inv_ac_power_W',    'P_ac_W',        None,           None,
         'Inverter AC Power [W]', (0, 1000)),
        (axes[1,0], 'L1_active_power_W', 'P_L1_W',        None,           None,
         'L1 Phase Power [W]  (into electrolyzer channel)', (0, 400)),
        (axes[1,1], 'pem_cell_power_W',  'P_cell_W',      None,           'P_cell_W',
         'Electrolyzer Stack Power [W]', (0, 400)),
        (axes[2,0], 'pem_cell_voltage_V','V_stack_V',      None,          'V_stack_V',
         'Stack Voltage [V]', (12, 22)),
        (axes[2,1], 'pem_h2_flow_std_sccm',  'H2_filt_sccm', None,           'H2_filt_sccm',
         'H₂ Flow [sccm]', (0, 1000)),
    ]

    for ax, ecol, scol, gcol_pv, gcol_pem, ylabel, ylim in panels:
        has_exp = ecol in df_e.columns and df_e[ecol].notna().sum() > 0
        if has_exp and not is_synth:
            e_v = pd.to_numeric(df_e[ecol], errors='coerce').values[:N]
            ax.plot(t_ax, e_v, color=C_EXP, lw=2.0, alpha=0.85, label='Measured')

        s_v = df_s[scol].values[:N].astype(float) if scol in df_s.columns else None
        if s_v is not None:
            ax.plot(t_ax, s_v, color=C_SIM, lw=1.8, ls='--')
            if has_exp and not is_synth:
                nr = nrmse(pd.to_numeric(df_e[ecol], errors='coerce').values[:N], s_v)
                if not np.isnan(nr):
                    ax.text(0.98, 0.95, f'NRMSE={nr:.1f}%', transform=ax.transAxes,
                            ha='right', va='top', fontsize=8, color=C_SIM,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))
        y_off = 0.83
        if not df_gb_pv.empty and gcol_pv and gcol_pv in df_gb_pv.columns and not is_synth:
            gpv = df_gb_pv[gcol_pv].values[:N].astype(float)
            ax.plot(t_ax, gpv, color=C_GB_PV, lw=1.8, ls='-.', alpha=0.8)
            if has_exp:
                nr2 = nrmse(pd.to_numeric(df_e[ecol], errors='coerce').values[:N], gpv)
                if not np.isnan(nr2):
                    ax.text(0.98, y_off, f'GB-PV={nr2:.1f}%', transform=ax.transAxes,
                            ha='right', va='top', fontsize=8, color=C_GB_PV,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))
                    y_off = 0.71
        if not df_gb.empty and gcol_pem and gcol_pem in df_gb.columns and not is_synth:
            gpem = df_gb[gcol_pem].values[:N].astype(float)
            ax.plot(t_ax, gpem, color=C_GB_PEM, lw=1.6, ls=':', alpha=0.9)
            if has_exp:
                nr3 = nrmse(pd.to_numeric(df_e[ecol], errors='coerce').values[:N], gpem)
                if not np.isnan(nr3):
                    ax.text(0.98, y_off, f'electrolyzer NRMSE={nr3:.1f}%', transform=ax.transAxes,
                            ha='right', va='top', fontsize=8, color=C_GB_PEM,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))
        _fmt(ax, ylabel, ylim=ylim)

    for ax in axes[2, :]:
        _xax(ax)
    fig.legend(handles=legend_els, loc='lower center', ncol=4, fontsize=9,
               frameon=True, bbox_to_anchor=(0.5, -0.015))
    plt.tight_layout(rect=[0, 0.02, 1, 0.98])

    suffix = f"synth_{day_key}" if is_synth else day_key
    plt.savefig(f'fig1_v4.5_power_cascade_{suffix}.png', dpi=150, bbox_inches='tight')
    plt.show()

    fig2, ax2 = plt.subplots(2, 3, figsize=(18, 10))
    fig2.suptitle(
        f"Fig 2 — {prefix_title}Power Conditioning Deep-Dive  |  {day_key}\n"
        f"IGBT Inverter thermal & efficiency  |  Two-stage PSU η(P) curve",
        fontsize=12, fontweight='bold')

    P_range = np.linspace(100, INV_P_RATED, 200)
    inv_tmp = IGBTInverter()
    eta_inv_curve = []
    for p in P_range:
        e, _, _ = inv_tmp.step(p, 298.15, dt_s=1)
        eta_inv_curve.append(e * 100)
    ax2[0, 0].plot(P_range, eta_inv_curve, color='#2196F3', lw=2.0)
    ax2[0, 0].set_xlabel('P_out [W]'); ax2[0, 0].set_ylabel('η [%]')
    ax2[0, 0].set_title('IGBT Inverter η(P) — T_j = 25 °C', fontweight='bold')
    ax2[0, 0].set_ylim(85, 100); ax2[0, 0].grid(True, alpha=0.2)
    ax2[0, 0].spines[['top','right']].set_visible(False)

    P_psu_range = np.linspace(10, PSU_P_RATED, 200)
    psu_tmp = TwoStagePSU()
    eta_psu_curve = []
    for p in P_psu_range:
        po, ep, _ = psu_tmp.step(p, V_AC_NOM, 298.15, dt_s=1)
        eta_psu_curve.append(ep * 100)
    ax2[0, 1].plot(P_psu_range, eta_psu_curve, color='#FF5722', lw=2.0)
    ax2[0, 1].set_xlabel('P_in [W]'); ax2[0, 1].set_ylabel('η [%]')
    ax2[0, 1].set_title('Two-Stage PSU η(P) — T_j = 25 °C', fontweight='bold')
    ax2[0, 1].set_ylim(55, 95); ax2[0, 1].grid(True, alpha=0.2)
    ax2[0, 1].spines[['top','right']].set_visible(False)

    ax2[0, 2].plot(t_ax, df_s['T_j_inv_C'].values[:N], color='#2196F3', lw=1.6, label='Inverter T_j [°C]')
    ax2[0, 2].plot(t_ax, df_s['T_j_psu_C'].values[:N], color='#FF5722', lw=1.6, label='PSU T_j [°C]')
    if 'T_amb_C' in df_e.columns and df_e['T_amb_C'].notna().sum() > 0:
        ax2[0, 2].plot(t_ax, df_e['T_amb_C'].values[:N], color='grey', lw=1.2, ls='--', alpha=0.7, label='T_amb [°C]')
    _fmt(ax2[0, 2], 'Temperature [°C]', 'Junction Temperatures (simulation)')
    ax2[0, 2].legend(fontsize=8); _xax(ax2[0, 2])

    if 'pem_h2_flow_std_sccm' in df_e.columns and not is_synth and df_e['pem_h2_flow_std_sccm'].notna().sum() > 0:
        e_h2 = pd.to_numeric(df_e['pem_h2_flow_std_sccm'], errors='coerce').values[:N]
        ax2[1, 0].plot(t_ax, e_h2, color=C_EXP, lw=2.0, label='Measured')
    ax2[1, 0].plot(t_ax, df_s['H2_filt_sccm'].values[:N], color=C_SIM, lw=1.8, ls='--', label='Model — full system')
    if not df_gb.empty and not is_synth:
        ax2[1, 0].plot(t_ax, df_gb['H2_filt_sccm'].values[:N], color=C_GB_PEM, lw=1.6, ls=':', label='Model — electrolyzer only')
    _fmt(ax2[1, 0], 'H₂ Flow [sccm]', 'H₂ Production Rate')
    ax2[1, 0].legend(fontsize=8); _xax(ax2[1, 0])

    ax2[1, 1].plot(t_ax, df_s['T_stack_C'].values[:N], color='#9C27B0', lw=1.8, label='T_stack sim [°C]')
    if 'pem_T_psu_C' in df_e.columns and not is_synth and df_e['pem_T_psu_C'].notna().sum() > 0:
        ax2[1, 1].plot(t_ax, pd.to_numeric(df_e['pem_T_psu_C'], errors='coerce').values[:N],
                       color=C_EXP, lw=1.5, ls='--', alpha=0.7, label='T_PSU meas. [°C]')
    _fmt(ax2[1, 1], 'Temperature [°C]', 'Stack Temperature Warm-Up')
    ax2[1, 1].legend(fontsize=8); _xax(ax2[1, 1])

    eff_labels = ['Inverter\nDC→AC', 'L1→PSU\n(2-stage)', 'PSU→Cell', 'Cell→H₂\nLHV', 'Chain\nL1→H₂']
    eff_vals = [
        df_s.loc[active, 'eta_inv_pct'].median() if active.any() else 0,
        df_s.loc[active, 'eta_psu_pct'].median() if active.any() else 0,
        (df_s.loc[active, 'P_cell_W'] / df_s.loc[active, 'P_pem_in_W'].clip(lower=1) * 100).median() if active.any() else 0,
        (df_s.loc[active, 'P_lhv_W'] / df_s.loc[active, 'P_cell_W'].clip(lower=1) * 100).median() if active.any() else 0,
        df_s.loc[active, 'eff_L1_H2_pct'].median() if active.any() else 0,
    ]
    clrs = ['#2196F3', '#FF5722', '#9C27B0', '#4CAF50', '#E91E63']
    bars = ax2[1, 2].bar(eff_labels, eff_vals, color=clrs, alpha=0.85, edgecolor='white')
    for bar, val in zip(bars, eff_vals):
        ax2[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax2[1, 2].set_ylabel('Efficiency [%]')
    ax2[1, 2].set_title('Efficiency Cascade (median, active hours)', fontweight='bold')
    ax2[1, 2].set_ylim(0, 105); ax2[1, 2].grid(True, axis='y', alpha=0.2)
    ax2[1, 2].spines[['top','right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'fig2_v4.5_powerconditioning_{suffix}.png', dpi=150, bbox_inches='tight')
    plt.show()

    if is_synth:
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        ax3.step(t_ax, df_s['n_stacks_on'].values[:N], where='post', color='#E91E63', lw=2.5, label='Active Stacks')
        _fmt(ax3, 'Active Stacks [#]', f'Fig 3 — {prefix_title}Electrolyzer Staging Over Time  |  {day_key}', ylim=(-0.2, 3.5))
        ax3.set_yticks([0, 1, 2, 3])
        _xax(ax3)
        ax3.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig(f'fig3_v4.5_stacks_{suffix}.png', dpi=150, bbox_inches='tight')
        plt.show()
    else:
        fig3, ax3 = plt.subplots(figsize=(11, 6))
        i_range = np.linspace(0.001, 2.6, 320)

        T_family = [25, 40, 55, 70]
        cmap = ['#8ecae6', '#219ebc', '#fb8500', '#c1121f']
        for Tc, col in zip(T_family, cmap):
            V_pol = [pem_cell_voltage(i, Tc + 273.15)[0] for i in i_range]
            ax3.plot(i_range, V_pol, color=col, lw=2.2, label=f'Model @ {Tc} °C')

        ax3.axhline(V_thermoneutral, color='grey', ls=':', lw=1.5,
                    label=f'V_tn = {V_thermoneutral} V (thermoneutral, HHV)')
        ax3.axhline(E0_std, color='lightgrey', ls='--', lw=1.5,
                    label=f'E° = {E0_std} V (298 K, 1 bar)')

        if 'pem_cell_current_A' in df_e.columns and 'pem_cell_voltage_V' in df_e.columns:
            i_exp   = pd.to_numeric(df_e['pem_cell_current_A'], errors='coerce').values / A_CELL
            V_exp_c = pd.to_numeric(df_e['pem_cell_voltage_V'], errors='coerce').values / N_CELLS
            ok_e    = (~np.isnan(i_exp)) & (~np.isnan(V_exp_c)) & (i_exp > 0.01) & (V_exp_c > 0.5)
            if ok_e.sum() > 0:
                ax3.scatter(i_exp[ok_e], V_exp_c[ok_e], s=5, c='#1a1a2e', alpha=0.35,
                            label=f'Experimental ({day_key})', zorder=5)

        ax3.set_xlabel('Current Density i [A cm⁻²]')
        ax3.set_ylabel('Cell Voltage V_cell [V]')
        ax3.set_title(f'Fig 3 — {prefix_title}PEM Polarisation Curve — temperature family  |  {day_key}\n'
                      f'Arrhenius Butler-Volmer (García-Valverde 2012): hotter stack → lower voltage',
                      fontsize=11, fontweight='bold')
        ax3.set_ylim(1.2, 2.8)
        ax3.legend(fontsize=9, loc='upper left', ncol=2); ax3.grid(True, alpha=0.2)
        ax3.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        plt.savefig(f'fig3_v4.5_polarisation_{suffix}.png', dpi=150, bbox_inches='tight')
        plt.show()

    if not is_synth and 'pem_pressure_bar' in df_e.columns:
        t_h = _t_hours(df_exp, N)
        p_int = pd.to_numeric(df_e['pem_pressure_bar'], errors='coerce').values[:N]
        p_out = pd.to_numeric(df_e.get('pem_outlet_pressure_bar', pd.Series(np.zeros(N))),
                              errors='coerce').values[:N]
        act = df_s['P_cell_W'].values[:N] > 20 if 'P_cell_W' in df_s.columns else np.ones(N, bool)

        fig4, (axp, axo) = plt.subplots(1, 2, figsize=(16, 5))
        fig4.suptitle(f"Fig 4 — {prefix_title}Cathode / Outlet Pressure Validation  |  {day_key}",
                      fontsize=12, fontweight='bold')

        axp.plot(t_h, p_int, color=C_EXP, lw=1.6, label='Measured internal (cathode) pressure')
        axp.axhline(p_cat_bar, color=C_SIM, ls='--', lw=2.2,
                    label=f'Model (constant p_cat = {p_cat_bar} bar)')
        p_med = np.nanmedian(p_int[act]) if act.any() else np.nan
        p_pk = np.nanmax(p_int)
        if np.isfinite(p_med):
            axp.text(0.98, 0.06, f'measured median (active) = {p_med:.2f} bar\n'
                                 f'model = {p_cat_bar:.2f} bar   (Δ = {p_med - p_cat_bar:+.2f} bar)\n'
                                 f'startup transient peak = {p_pk:.0f} bar (off-scale)',
                     transform=axp.transAxes, ha='right', va='bottom', fontsize=9,
                     bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85))
        axp.set_ylim(max(0, (p_med if np.isfinite(p_med) else 13.8) - 5),
                     (p_med if np.isfinite(p_med) else 13.8) + 4)
        axp.set_ylabel('Pressure [bar]'); axp.set_xlabel('Time [h]')
        axp.set_title('Cathode (H₂-side) pressure — model vs measured', fontsize=10, fontweight='bold')
        axp.grid(True, alpha=0.2, ls='--'); axp.spines[['top', 'right']].set_visible(False)
        axp.legend(fontsize=9, loc='upper left')

        axo.plot(t_h, p_out, color='#2E75B6', lw=1.4, label='Measured outlet pressure')
        axo.axhline(p_an_bar, color=C_SIM, ls='--', lw=2.0, label=f'Model (anode p = {p_an_bar} bar)')
        o_med = np.nanmedian(p_out[act]) if act.any() else np.nan
        axo.set_ylim(-0.2, 3.0)
        if np.isfinite(o_med):
            axo.text(0.98, 0.94, f'measured median (active) = {o_med:.2f} bar',
                     transform=axo.transAxes, ha='right', va='top', fontsize=9,
                     bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85))
        axo.set_ylabel('Pressure [bar]'); axo.set_xlabel('Time [h]')
        axo.set_title('Outlet / delivery pressure (operating range)', fontsize=10, fontweight='bold')
        axo.grid(True, alpha=0.2, ls='--'); axo.spines[['top', 'right']].set_visible(False)
        axo.legend(fontsize=9, loc='upper left')

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(f'fig4_v4.5_pressure_{suffix}.png', dpi=150, bbox_inches='tight')
        plt.show()

    if not is_synth and 'drycol2_temp_K' in df_e.columns:
        t_h = _t_hours(df_exp, N)

        def _smooth(a, k=9):
            s = pd.Series(a).rolling(k, center=True, min_periods=1).median()
            return s.values

        T_stack_mod = df_s['T_stack_C'].values[:N] if 'T_stack_C' in df_s.columns else np.full(N, np.nan)
        T_psu = pd.to_numeric(df_e.get('pem_T_psu_C', pd.Series(np.full(N, np.nan))),
                              errors='coerce').values[:N]
        c1 = _smooth(_col_to_C(pd.to_numeric(df_e.get('drycol1_temp_C', pd.Series(np.full(N, np.nan))),
                                             errors='coerce').values[:N]))
        c2 = _smooth(_col_to_C(pd.to_numeric(df_e['drycol2_temp_K'], errors='coerce').values[:N]))

        fig5, (axm, axd) = plt.subplots(1, 2, figsize=(16, 5))
        fig5.suptitle(f"Fig 5 — {prefix_title}Thermal behaviour  |  {day_key}",
                      fontsize=12, fontweight='bold')

        axm.plot(t_h, T_stack_mod, color=C_SIM, lw=2.0, label='Model — stack temperature')
        axm.plot(t_h, T_psu, color=C_EXP, lw=1.4, alpha=0.8, label='Measured — PSU temperature')
        axm.axhline(T_OP_K - 273.15, color='grey', ls=':', lw=1.2,
                    label=f'Model operating T = {T_OP_K-273.15:.0f} °C')
        _mx = np.nanmax(np.concatenate([T_stack_mod[np.isfinite(T_stack_mod)],
                                        T_psu[np.isfinite(T_psu)], [60]]))
        axm.set_ylim(0, min(90, _mx * 1.1))
        axm.set_ylabel('Temperature [°C]'); axm.set_xlabel('Time [h]')
        axm.set_title('Electrolyzer stack — modelled (no stack sensor to validate)',
                      fontsize=10, fontweight='bold')
        axm.grid(True, alpha=0.2, ls='--'); axm.spines[['top', 'right']].set_visible(False)
        axm.legend(fontsize=9, loc='upper left')

        axd.plot(t_h, c1, color='#00B050', lw=1.5, alpha=0.9, label='Measured — drying column 1')
        axd.plot(t_h, c2, color='#C00000', lw=1.5, alpha=0.9, label='Measured — drying column 2')
        axd.axhline(100.0, color='grey', ls=':', lw=1.0, alpha=0.6, label='≈ TSA regeneration level')
        axd.set_ylabel('Temperature [°C]'); axd.set_xlabel('Time [h]')
        axd.set_title('PSA / TSA drying columns — measured (the H₂ dryer, NOT the stack)',
                      fontsize=10, fontweight='bold')
        axd.grid(True, alpha=0.2, ls='--'); axd.spines[['top', 'right']].set_visible(False)
        axd.legend(fontsize=9, loc='upper right')

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(f'fig5_v4.5_psa_columns_{suffix}.png', dpi=150, bbox_inches='tight')
        plt.show()

    print(f"\n  ✓  {day_key} complete.")
    return df_sim, df_exp, metrics

def make_campaign_summary(summary_metrics):
    """Whole-campaign comparison across all 6 days: pooled parity, per-day error,
    and total H₂ production (measured vs model). Prints pooled metrics too."""
    days   = [m['Day'] for m in summary_metrics if '_h2_meas' in m]
    if not days:
        return
    meas   = {m['Day']: np.asarray(m['_h2_meas'], float) for m in summary_metrics if '_h2_meas' in m}
    elec   = {m['Day']: np.asarray(m['_h2_elec'], float) for m in summary_metrics if '_h2_elec' in m}
    full   = {m['Day']: np.asarray(m['_h2_full'], float) for m in summary_metrics if '_h2_full' in m}

    all_m = np.concatenate([meas[d] for d in days])
    all_e = np.concatenate([elec[d] for d in days])
    all_f = np.concatenate([full[d] for d in days])

    def pooled(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        return nrmse(a[ok], b[ok]), r2_score(a[ok], b[ok])
    nr_e, r2_e = pooled(all_m, all_e)
    nr_f, r2_f = pooled(all_m, all_f)

    print("\n\n" + "=" * 88)
    print("  WHOLE-CAMPAIGN H₂ VALIDATION  (all 6 days pooled, forced-outage minutes excluded)")
    print("=" * 88)
    print(f"  Electrolyzer model (from measured power) : NRMSE = {nr_e:5.1f} %   R² = {r2_e:.3f}")
    print(f"  Full-system model  (solar → H₂)          : NRMSE = {nr_f:5.1f} %   R² = {r2_f:.3f}")
    tot_meas = {d: np.nansum(meas[d]) / 1000.0 for d in days}
    tot_elec = {d: np.nansum(elec[d]) / 1000.0 for d in days}
    print(f"\n  {'Day':<7} {'H₂ measured [NL]':>18} {'H₂ model [NL]':>15} {'error %':>9}")
    for d in days:
        err = (tot_elec[d] - tot_meas[d]) / tot_meas[d] * 100 if tot_meas[d] > 0 else np.nan
        print(f"  {d:<7} {tot_meas[d]:>18.0f} {tot_elec[d]:>15.0f} {err:>8.1f}%")
    tM, tE = sum(tot_meas.values()), sum(tot_elec.values())
    print(f"  {'TOTAL':<7} {tM:>18.0f} {tE:>15.0f} {(tE-tM)/tM*100:>8.1f}%")
    print("=" * 88)

    palette = {'Dec08': '#1f77b4', 'Dec10': '#17becf', 'Dec11': '#2ca02c',
               'Jun26': '#ff7f0e', 'Jun30': '#d62728', 'Jul01': '#9467bd'}
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Whole-Campaign Comparison — 6 days pooled  (H₂ flow)",
                 fontsize=13, fontweight='bold')

    hi = np.nanpercentile(all_m, 99.5)
    for d in days:
        ax[0].scatter(meas[d], elec[d], s=6, alpha=0.35, color=palette.get(d, 'grey'), label=d)
    ax[0].plot([0, hi], [0, hi], 'k--', lw=1.2, label='1:1')
    ax[0].set_xlim(0, hi); ax[0].set_ylim(0, hi)
    ax[0].set_xlabel('Measured H₂ [sccm]'); ax[0].set_ylabel('Model H₂ [sccm]')
    ax[0].set_title(f'Electrolyzer model vs measured\npooled R² = {r2_e:.3f}, NRMSE = {nr_e:.1f}%',
                    fontsize=10, fontweight='bold')
    ax[0].legend(fontsize=8, loc='upper left', ncol=2); ax[0].grid(True, alpha=0.2)
    ax[0].spines[['top', 'right']].set_visible(False)

    x = np.arange(len(days)); w = 0.38
    nr_full = [pooled(meas[d], full[d])[0] for d in days]
    nr_elec = [pooled(meas[d], elec[d])[0] for d in days]
    ax[1].bar(x - w/2, nr_full, w, color='#e94560', label='Full system (solar → H₂)')
    ax[1].bar(x + w/2, nr_elec, w, color='#2196F3', label='Electrolyzer (measured power)')
    ax[1].set_xticks(x); ax[1].set_xticklabels(days, rotation=30)
    ax[1].set_ylabel('H₂ NRMSE [%]'); ax[1].set_title('Per-day H₂ error', fontsize=10, fontweight='bold')
    ax[1].legend(fontsize=8); ax[1].grid(True, axis='y', alpha=0.2)
    ax[1].spines[['top', 'right']].set_visible(False)

    tm = [tot_meas[d] for d in days]; te = [tot_elec[d] for d in days]
    ax[2].bar(x - w/2, tm, w, color='#1a1a2e', label='Measured')
    ax[2].bar(x + w/2, te, w, color='#2196F3', label='Electrolyzer model')
    ax[2].set_xticks(x); ax[2].set_xticklabels(days, rotation=30)
    ax[2].set_ylabel('H₂ produced [NL]')
    ax[2].set_title(f'Total H₂ per day\ncampaign total: {tM:.0f} NL measured, {tE:.0f} NL model',
                    fontsize=10, fontweight='bold')
    ax[2].legend(fontsize=8); ax[2].grid(True, axis='y', alpha=0.2)
    ax[2].spines[['top', 'right']].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('fig6_v4.5_campaign_summary.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n  Saved fig6_v4.5_campaign_summary.png")

    frames = []
    for m in summary_metrics:
        if '_full_meas' not in m:
            continue
        frames.append(pd.DataFrame({
            'date':        m['Day'],
            'timestamp':   m['_full_ts'],
            'h2_measured': m['_full_meas'],
            'h2_physics_full': m['_full_model'],
            'h2_physics_elec': m['_full_elec'],
        }))
    if frames:
        out = pd.concat(frames, ignore_index=True)
        out.to_csv('physics_h2_by_day.csv', index=False)
        print(f"  Saved physics_h2_by_day.csv  ({len(out)} rows, {len(frames)} days)")

if __name__ == '__main__':
    print(f"\n[3] Loading combined experimental dataset from '{DATA_PATH}'...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"'{DATA_PATH}' not found.  Run the data-merge script first to "
            "generate PV_PEM_Combined_Dataset.xlsx in the same directory.")

    df_all = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
    print(f"    Loaded: {len(df_all)} rows × {len(df_all.columns)} columns")
    if 'date' in df_all.columns:
        print(f"    Days  : {df_all['date'].unique()}")

    summary_metrics = []
    global_pv_scale = PV_SCALE_INIT

    for day_key, config in DAY_CONFIGS.items():
        out = run_simulation_for_day(day_key, config, df_all)
        if out is not None:
            _, _, metrics = out
            summary_metrics.append(metrics)
            global_pv_scale = metrics.get('calibrated_pv_scale', global_pv_scale)

    if len(summary_metrics) > 0:
        print("\n\n" + "=" * 88)
        print(f"  SUMMARY METRICS TABLE (v4.5 Pure Physics)")
        print("=" * 88)
        print(f" {'Day':<8} | {'PV DC Power':<18} | {'H2 Flow (FULL Sim)':<20} | {'H2 (GB-PV)':<12} | {'H2 (GB-PEM)':<12}")
        print(f" {'':<8} | {'NRMSE':<8} {'R²':<9} | {'NRMSE':<8} {'R²':<11} | {'NRMSE':<12} | {'NRMSE':<12}")
        print("-" * 88)
        for m in summary_metrics:
            pv_nr = f"{m.get('PV_NRMSE', np.nan):.1f}%" if not np.isnan(m.get('PV_NRMSE', np.nan)) else "N/A"
            pv_r2 = f"{m.get('PV_R2', np.nan):.3f}" if not np.isnan(m.get('PV_R2', np.nan)) else "N/A"
            h2_nr = f"{m.get('H2_NRMSE', np.nan):.1f}%" if not np.isnan(m.get('H2_NRMSE', np.nan)) else "N/A"
            h2_r2 = f"{m.get('H2_R2', np.nan):.3f}" if not np.isnan(m.get('H2_R2', np.nan)) else "N/A"
            gb_pv = f"{m.get('H2_GB_PV_NRMSE', np.nan):.1f}%" if not np.isnan(m.get('H2_GB_PV_NRMSE', np.nan)) else "N/A"
            gb_pem= f"{m.get('H2_GB_PEM_NRMSE', np.nan):.1f}%" if not np.isnan(m.get('H2_GB_PEM_NRMSE', np.nan)) else "N/A"

            print(f" {m['Day']:<8} | {pv_nr:>6}    {pv_r2:>7}   | {h2_nr:>6}    {h2_r2:>9}   | {gb_pv:>10}   | {gb_pem:>10}")
        print("=" * 88)

        make_campaign_summary(summary_metrics)

    SHEET_NAME_SYNTH = 'Synthesized_Days'
    print(f"\n\n[4] Loading synthesized dataset from '{SHEET_NAME_SYNTH}'...")
    try:
        df_synth = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME_SYNTH)
        print(f"    Loaded: {len(df_synth)} rows × {len(df_synth.columns)} columns")

        if 'date' in df_synth.columns:
            synth_days = df_synth['date'].unique()
        else:
            df_synth['date'] = 'Synth_Day'
            synth_days = ['Synth_Day']

        print(f"    Synthesized Days  : {synth_days}")

        for day_key in synth_days:
            config = {"date_str": f"Synthesized {day_key}"}
            run_simulation_for_day(day_key, config, df_synth, is_synth=True, force_pv_scale=global_pv_scale)

        print("\nAll synthesized days processed. Figures saved as fig1–fig3_v4.5_synth_*.png")

    except ValueError:
        print(f"  [!] Sheet '{SHEET_NAME_SYNTH}' not found in the Excel file. Skipping synthesized data.")
    except Exception as e:
        print(f"  [!] Error processing synthesized data: {e}")
