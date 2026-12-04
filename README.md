## Superconductivity on graphs

This repository contains Python code for solving the Bogoliubov–de Gennes (BdG) equations on various graphs, including fractal lattices, Cayley trees, and regular hyperbolic lattices, and for calculating relevant physical quantities, such as the superfluid density.

### Related publications

The code in this repository was used to obtain results presented in the following articles:

1. **Strong enhancement of superconductivity on finitely ramified fractal lattices**  
   https://doi.org/10.1088/1361-648x/ae649f

2. **Superconductivity in hyperbolic spaces: Cayley trees, hyperbolic continuum, and BCS theory**  
   https://doi.org/10.1103/9m8q-6tyk  
   Plotting functions are available in `hyperbolic lattices/article plots/cayley_plots.py`.

3. **Superconductivity in hyperbolic spaces: Regular hyperbolic lattices and Ginzburg-Landau theory**  
   https://doi.org/10.1103/5glz-t49h
   Plotting functions are available in `hyperbolic lattices/article plots/ginzburg_plots.py`.

### External libraries

The code uses the following Python packages: NumPy, SciPy, Matplotlib, NetworkX, and Hypertiling.

The [Hypertiling](https://pypi.org/project/hypertiling/) package is used to construct regular hyperbolic lattices.

A LaTeX installation is additionally required to reproduce figures using LaTeX text rendering.
