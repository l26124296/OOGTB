# CanGraduate

CanGraduate is a multifunctional and portable app built with Python. It offers several features for research in condensed matter physics and material science. 

## Features

- **Lattice Generation**: 
  - Conventional translational method based on lattice vectors.
  - de Bruijn's multigrid method for generating quasicrystal lattices.

- **Static State Solver**:
  - Eigenvalue computation, local density of states, Chern marker, and structure factor analysis.

- **Hofstadter's Butterfly**:
  - Magnetic field pumping in two different ways.

- **Transmission**:
  - Powerful GUI tool for energy and channel-resolved transmission and current visualization.

To launch the app, run the `run.bat` file.

---

## Lattice Generator

### Usage:
1. **Select the lattice generation mode** (choose between conventional or quasicrystal lattice).

---

## Hamiltonian Model

1. **Import Lattice Structure** from the Lattice Generator tab.
2. **Define the hopping strength** for each edge type. You can also decorate the system with:
   - A uniform magnetic field
   - Onsite potential (multiple modes supported)
3. **Press "Construct"** to build the Hamiltonian matrix, then click **"Solve H"** to obtain the eigenvalues and eigenvectors.
4. **Define the "Occupied" energy range** for analysis (refer to the eigenvalue distribution in the right panel).
5. **Analyze the system** and enjoy observing your desired physical properties.

---

## Hofstadter's Butterfly

1. **Define Lattice Structure**: Import from the Lattice Generator tab or load from a file.
2. **Define Model Parameters**: Set hopping strength and onsite potential.
3. **Setup Magnetic Field Scan**: 
   - Specify min, max, and steps for field scanning.
   - Alternatively, scan a path in phase space (for 2D mode).
4. **Press "Run Calculation"**.
5. The result will be saved as an `.npz` file for quick review.

---

## Transport

1. **Define Model**: (Include geometry, hopping strength, and onsite potential.) You can directly copy from the Hamiltonian tab. Ensure that you have pressed **"Construct and Solve H"** before using the Sync button.
2. **Define Leads**: 
   - Click sites in the GUI to define your leads.
   - Selected sites are treated as drain/source contacts to a 1D wire or wide-band limit reservoir.
3. **Setup Lead Parameters**: Choose between wide-band limit or 1D chain hopping.
4. **Energy Scan Setup**: Define energy scanning parameters, then press **"Calculate Green's Function"**.
5. **Open Transmission Analyzer**: 
   - Set up source current (inhomogeneous/injected current).
6. **Transmission as a Function of Energy**: 
   - View the transmission in the bottom-right panel.
   - Click on a specific energy point to observe the current flow.

---

## Preparing

More features coming soon!

---
