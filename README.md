# Kidney-Sim

## Description

**Kidney-Sim** is a Python implementation of the renal arterial tree algorithm from Postnov et al. (2016), *Modeling of Kidney Hemodynamics: Probability-Based Topology of an Arterial Network*. 

## Installation

1. **Clone the repository**:

```bash
    git clone https://github.com/zmarg1/Kidney-Sim.git
    cd Kidney-Sim
```

2. **Create a virtual environment**:

```bash
    python -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate
```

3. **Install dependencies**:

```bash
    pip install numpy matplotlib
```

Requires Python 3.11+ (for `math.cbrt`).

## Usage


Then run:

```bash
    python trees.py
```

For example, to grow a tree and view it:

```python
    Tree = VascularTree()
    Tree.grow_tree()
    print(Tree.count_arterioles())

    plot_tree_3d(Tree)
```

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

## Authors and Acknowledgment

Developed by Zach Margulies (zmarg@gatech.edu). Based on Postnov et al. (2016) and data from Nordsletten et al. (2006).