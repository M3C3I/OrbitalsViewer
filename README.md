# Hydrogen-Like Orbital Viewer

Interactive toy for visualizing **hydrogen-like atomic orbitals** in 3D/2D, exporting STL meshes, and animating **real QM superpositions** of two eigenstates.

It uses analytical hydrogenic wavefunctions (`ψₙₗₘ`) for a one-electron ion with nuclear charge Z (H, He⁺, Li²⁺, … up to Z = 118).

---

## Features

- **All 118 elements** selectable from a dropdown (used as nuclear charge Z)
- **Four visualization modes**
  - **Mode A** – 3D isosurface (shape only)
  - **Mode B** – 3D isosurface colored by |ψ|²
  - **Mode C** – 2D |ψ|² slice through the z = 0 plane
  - **Mode D** – 1D radial probability: 4π r² |Rₙₗ(r)|²
- **STL export** (Modes A/B)
  - Normal: just the orbital shell
  - “Channels mode”: a solid cube with the orbital region hollowed out
- **Real QM superposition animation**
  - Pick two states (n,l,m) and (n₂,l₂,m₂)
  - Animate |(ψ₁ + e⁻ⁱτ ψ₂)/√2|² as τ runs 0 → 2π
  - Adjustable animation speed
- Dark theme (black background, white axes, tiny nucleus drawn to physical scale)

---

## Requirements

- Python 3.10+ (3.12 is fine)
- Python packages:
  - `numpy`
  - `scipy`
  - `matplotlib`
  - `scikit-image`
- Tkinter (for the GUI)
  - On Ubuntu: `sudo apt install python3-tk`

Quick install (pip):

```bash
pip install numpy scipy matplotlib scikit-image
# plus tkinter via your OS package manager if needed
```

## Running

Clone the repo and run:

    python3 orbital_viewer.py

(Replace `orbital_viewer.py` with the actual filename if different.)

A Tkinter window should open.

---

## Using the GUI

- **Element** – choose Z (H, He, Li, … Og)
- **Ground-state config & subshells**
  - Click a subshell to auto-fill `n` and `l` (m is set to 0)
- **n, l, m** – define the main orbital (**state 1**)
- **Iso level** – controls the isosurface threshold (0–1). Lower = larger surface.
- **Mode**
  - **A**: 3D isosurface (shape only)
  - **B**: 3D isosurface colored by |ψ|²
  - **C**: 2D |ψ|² slice at z = 0
  - **D**: 1D radial probability 4π r² |R(r)|²
- **Channels mode (checkbox)**  
  - Affects **STL export only**:
    - OFF → STL is just the orbital shell
    - ON → STL is a solid cube with the orbital region hollowed out as channels
- **Plot orbital** – renders the selected mode
- **Export STL (Modes A/B)** – writes a binary STL file
- **Superposition animation**
  - Set **state 2**: `n₂`, `l₂`, `m₂`
  - Choose **animation speed**
  - Click **Animate superposition (real QM)**  
    → shows time-dependent |(ψ₁ + e⁻ⁱτ ψ₂)/√2|² as τ goes 0 → 2π
