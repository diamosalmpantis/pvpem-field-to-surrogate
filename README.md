# Code release — AC-Coupled PV–PEM Electrolysis

Modelling and machine-learning code accompanying:

> Almpantis et al., *AC-Coupled PV–PEM Electrolysis Under Real Solar Variability:
> Two-Season Field Characterisation and Multi-Fidelity Emulation.*

This repository contains the **Layer 2 (physics-based modelling)** and
**Layer 3 (neural surrogate)** code. The Layer 1 experimental data-analysis
scripts are not included, as they are specific to the private campaign dataset.

## Contents

```
codes/
├── 2_physics/
│   ├── physics_model.py          # Multiphysics grey-box plant model (PV → inverter → rectifier → PEM → H₂)
│   └── polarisation_pso_fit.py   # Particle-swarm calibration of the polarisation model
└── 3_machine_learning/
    ├── pinn_2stage.py            # Two-stage physics-informed surrogate (2-PINN, TensorFlow)
    └── pitan_temporal.py         # Physics-informed temporal attention network (PITAN, PyTorch)
```

## Data

The field campaign dataset (`PV_PEM_Combined_Dataset.xlsx`) is **not part of this
release**. The scripts therefore read the dataset from a configurable location
rather than a hardcoded path. Before running, set an environment variable pointing
at the folder that contains the dataset:

```bash
export PVPEM_DATA_DIR=/path/to/data   # Linux/macOS
set PVPEM_DATA_DIR=C:\path\to\data    # Windows (cmd)
$env:PVPEM_DATA_DIR="C:\path\to\data" # Windows (PowerShell)
```

If unset, the scripts default to their own directory. The code is provided as the
method of record; reproducing the results requires access to the dataset.

## Requirements

Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Note: `pinn_2stage.py` uses **TensorFlow/Keras**; `pitan_temporal.py` uses
**PyTorch**. Install only the framework you need if you are running one layer.

## License

Released under the MIT License — see [`LICENSE`](LICENSE). Copyright (c) 2026 Diamantis Almpantis.
