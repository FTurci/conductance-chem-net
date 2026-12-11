# RON: Resistance Of Networks

**Chemical Reaction Networks: Implementing a modularisation approach**

Final year MSci project (Mathematics and Physics), University of Bristol, 2026.
Supervisor: Dr. Francesco Turci. Project partner: Will Alston.

Full write-up: [`Final_Report.pdf`](Final_Report.pdf)

## Overview

Large chemical reaction networks (CRNs) are expensive to solve directly. This project implements a *modularisation* approach: a network that can be split into a linear chain of self-contained subnetworks is solved piece by piece, and the results are then combined. The theory follows the circuit-style framework of Raux, Goupil and Verley (*Phys. Rev. E* 112, 034112, 2025).

**RON** is a Python package, built on [SymPy](https://www.sympy.org/), that takes a stoichiometric matrix and returns algebraic expressions for the quantities that describe the network's non-equilibrium steady state, including the **total fundamental resistance (TFR)**.

## What the code does

RON is object oriented and is organised into three classes (in `myobjects.py`):

| Class | Purpose |
|---|---|
| `ModuleProperties` | Takes a stoichiometric matrix and the number of internal species, and calculates properties such as the cycle matrix, conservation laws, selection matrix and resistance matrices. Can also draw the network as a hypergraph. |
| `CombiningModules` | Serially connects two subnetworks (`ModuleProperties` or `CombiningModules` objects) and calculates the combined total fundamental resistance from the individual results. Combined networks can themselves be combined again. |
| `LoopingModuleRunner` | Builds a chain of N identical subnetworks and times how long the direct and the modular approach take to compute the TFR. |

## Key results

- **Correctness:** the total resistance matrices obtained by combining subnetworks were identical to those obtained by solving the full network directly.
- **Circuit analogy:** RON reproduced the familiar rules for resistors. Pathways in series give the sum of their resistances, and pathways in parallel give the sum of their reciprocal resistances.
- **Efficiency:** the direct approach scales very poorly. For a chain of six simple loops (network beta), the direct approach took about 2,073 s compared with about 0.27 s for the modular approach.
- **Scaling:** the modular approach's computation time scales approximately as N^n, where n rose from about 2.18 to 3.25 as the base subnetwork became larger and more complex.

## Stochastic simulations

Gillespie stochastic simulations were also run for this project. They were implemented by my project partner, Will Alston, within the same repository.

## Repository contents

> Edit this section so it matches the files in your repo.

- `myobjects.py`: the RON classes
- `notebook example.ipynb`: a tutorial on using `ModuleProperties` and `CombiningModules`
- `looping example`: notebook that runs the efficiency tests and produces the timing plots
- `Final_Report.pdf`: the project report

## Getting started

Requires Python 3 and Jupyter, plus SymPy and the other libraries imported at the top of `myobjects.py`.

```python
from myobjects import ModuleProperties, CombiningModules
from sympy import Matrix

# Stoichiometric matrix (rows: species, columns: reactions)
SM = Matrix([[-1, 0, -1, -1, 0],
             [ 1,-1,  0,  0, 0],
             [ 0, 1,  1,  0,-1],
             [ 0, 0,  0,  1, 0],
             [ 0, 0,  0,  0, 1]])

net = ModuleProperties(SM, 3, ["A", "B", "C", "D", "E"])
net.calculate_fundamental_resistance_matrix()
```

Combine two subnetworks that share an external species:

```python
combined = CombiningModules(net_alpha, net_beta)
combined.calculate_fundamental_resistance_matrix()
```

See `notebook example.ipynb` for a full walkthrough.

## Future work

- Extend the combining method to modules connected in parallel.
- Build a package that automatically splits a single network into modules.
- Run the modular approach more efficiently by adding each subnetwork to the previous result, instead of restarting the clock for each chain length.

## Acknowledgements

Thanks to Dr. Francesco Turci for supervision, and to Will Alston for collaboration on the code and the stochastic simulations.
