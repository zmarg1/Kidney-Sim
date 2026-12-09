# Kidney-Sim

## Description

**Kidney-Sim** is a Python model of blood flow in the rat kidney. It grows the renal arterial tree with the algorithm of Postnov et al. (2016), *Modeling of Kidney Hemodynamics: Probability-Based Topology of an Arterial Network*, and puts a single-nephron tubuloglomerular feedback (TGF) model at the end of every afferent arteriole.

## Setup

1. **Create a virtual environment** in the folder with these files:

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

2. **Install dependencies**:

```bash
pip install numpy scipy matplotlib tqdm pyvista
```

Requires Python 3.11+ (for `math.cbrt`).

**Data file:** `fig_xu_comp.py` reads Xu et al.'s tree, `RenalFullSimu/data/kirchhoff_p_in = 100.vtk`, included in this folder (source: [RenalFullSimu](https://github.com/Paddy-Xu/RenalFullSimu)).

## Files

| File | What it does |
|---|---|
| `trees.py` | Grows the arterial tree (ABT and KSABT models) |
| `nephron.py` | Single-nephron model (6 ODEs), with an optional myogenic response |
| `network.py` | Tree + nephrons as one ODE system; long runs saved in chunks to `results/` |
| `analysis.py` | Helpers shared by the scripts below |
| `verification.py` | Checks the code against Postnov et al.: tree structure, Murray's law, Figs 2, 7, 8, 9 |
| `validation.py` | Compares the full tree with rat measurements (Myers 1975, Källskog 1976) |
| `fig_*.py` | Make the paper figures (see below) |

## Usage

Run every command from the folder with these files. Paper figures go to `figures/`, simulation output to `results/`.

```bash
python verification.py      
python validation.py

python fig_tree_viz3d.py
python fig_xu_comp.py
python fig_pressure_osc.py
python fig_autoreg.py
```

**Saved runs:** the `results/` folder holds the finished simulations (`oscvsP_*` folders), so `fig_pressure_osc.py` and `fig_autoreg.py` only reload them and redraw the figures.

### Grow a tree yourself

```python
import trees
trees.LENGTH_RULE = "piece"
tree = trees.VascularTree(seed=0, model="KSABT", d_initial=530)
tree.grow_tree()
print(tree.count_arterioles())
```

## Authors and Acknowledgment

Developed by Zach Margulies (zmarg@gatech.edu). Based on Postnov et al. (2016) and data from Nordsletten et al. (2006).
