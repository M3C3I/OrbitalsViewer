#!/usr/bin/env python3
"""
Hydrogen-like orbital viewer (3D/2D/1D) using matplotlib + Tkinter GUI,
with STL export for 3D isosurfaces (Modes A & B). Includes an "invert"
option that, for STL export, creates a solid cube with the orbital region
hollowed out as channels (i.e., high-probability space is void).

Modes:
- Mode A: Shape only (3D isosurface, single color)
- Mode B: Probability-colored surface (3D isosurface, color = |ψ|² on surface)
- Mode C: 2D slice (|ψ|² heatmap in z=0 plane)
- Mode D: Radial probability (1D plot of 4π r² |R_nl(r)|² vs r)
- Mode E: 2D phase slice (arg(ψ) in z=0 plane, shows phase structure & nodes)

Other features:
- Periodic table: 118 elements (Z, symbol, name)
- Hydrogenic orbitals ψ_nlm(r, θ, φ)
- Tkinter GUI:
    * Element dropdown
    * Ground-state electron configuration (Aufbau)
    * Ground-state subshell list (occupied subshells)
    * Orbital presets (classic 1s, 2s, 2p, 3d)
    * n, l, m controls
    * "Suggest valence orbital" button
    * Iso-level slider (used in 3D modes A & B and in superposition animation)
    * "Invert probability" checkbox:
        - 3D preview always shows the true orbital surface
        - STL export with invert ON builds a solid cube with that orbital
          cut out as channels (voids) inside.
    * Iso info label: approx % of probability enclosed (3D modes)
    * Physics info label: hydrogenic energy, ⟨r⟩ and (for superpositions)
      an estimate of the real physical beat period T = 2πħ/ΔE.
    * Mode dropdown (A, B, C, D, E)
    * "Export STL" button for 3D modes (A/B)

Superposition features (real QM):
- Second state (n₂, l₂, m₂) for superposition
- Animation speed slider
- "Animate superposition (real QM)" button
- Shows | (ψ₁ + e^{-i τ} ψ₂)/√2 |² as a 3D isosurface while τ runs 0→2π
- Uses hydrogenic energies to estimate the actual beat period in seconds

Dark theme:
- Black background
- White axes, ticks, labels
- White nucleus in 3D modes
"""

import math
from dataclasses import dataclass
import struct
from typing import Tuple

import numpy as np
from scipy.special import genlaguerre, sph_harm

import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Try to import scikit-image for marching cubes
try:
    from skimage.measure import marching_cubes
    HAVE_SKIMAGE = True
except ImportError:
    HAVE_SKIMAGE = False


# ---------------------------------------------------------------------------
# Periodic table data
# ---------------------------------------------------------------------------

from dataclasses import dataclass

@dataclass
class ElementInfo:
    Z: int
    symbol: str
    name: str


ELEMENTS = [
    ElementInfo(1, "H", "Hydrogen"),
    ElementInfo(2, "He", "Helium"),
    ElementInfo(3, "Li", "Lithium"),
    ElementInfo(4, "Be", "Beryllium"),
    ElementInfo(5, "B", "Boron"),
    ElementInfo(6, "C", "Carbon"),
    ElementInfo(7, "N", "Nitrogen"),
    ElementInfo(8, "O", "Oxygen"),
    ElementInfo(9, "F", "Fluorine"),
    ElementInfo(10, "Ne", "Neon"),
    ElementInfo(11, "Na", "Sodium"),
    ElementInfo(12, "Mg", "Magnesium"),
    ElementInfo(13, "Al", "Aluminum"),
    ElementInfo(14, "Si", "Silicon"),
    ElementInfo(15, "P", "Phosphorus"),
    ElementInfo(16, "S", "Sulfur"),
    ElementInfo(17, "Cl", "Chlorine"),
    ElementInfo(18, "Ar", "Argon"),
    ElementInfo(19, "K", "Potassium"),
    ElementInfo(20, "Ca", "Calcium"),
    ElementInfo(21, "Sc", "Scandium"),
    ElementInfo(22, "Ti", "Titanium"),
    ElementInfo(23, "V", "Vanadium"),
    ElementInfo(24, "Cr", "Chromium"),
    ElementInfo(25, "Mn", "Manganese"),
    ElementInfo(26, "Fe", "Iron"),
    ElementInfo(27, "Co", "Cobalt"),
    ElementInfo(28, "Ni", "Nickel"),
    ElementInfo(29, "Cu", "Copper"),
    ElementInfo(30, "Zn", "Zinc"),
    ElementInfo(31, "Ga", "Gallium"),
    ElementInfo(32, "Ge", "Germanium"),
    ElementInfo(33, "As", "Arsenic"),
    ElementInfo(34, "Se", "Selenium"),
    ElementInfo(35, "Br", "Bromine"),
    ElementInfo(36, "Kr", "Krypton"),
    ElementInfo(37, "Rb", "Rubidium"),
    ElementInfo(38, "Sr", "Strontium"),
    ElementInfo(39, "Y", "Yttrium"),
    ElementInfo(40, "Zr", "Zirconium"),
    ElementInfo(41, "Nb", "Niobium"),
    ElementInfo(42, "Mo", "Molybdenum"),
    ElementInfo(43, "Tc", "Technetium"),
    ElementInfo(44, "Ru", "Ruthenium"),
    ElementInfo(45, "Rh", "Rhodium"),
    ElementInfo(46, "Pd", "Palladium"),
    ElementInfo(47, "Ag", "Silver"),
    ElementInfo(48, "Cd", "Cadmium"),
    ElementInfo(49, "In", "Indium"),
    ElementInfo(50, "Sn", "Tin"),
    ElementInfo(51, "Sb", "Antimony"),
    ElementInfo(52, "Te", "Tellurium"),
    ElementInfo(53, "I", "Iodine"),
    ElementInfo(54, "Xe", "Xenon"),
    ElementInfo(55, "Cs", "Cesium"),
    ElementInfo(56, "Ba", "Barium"),
    ElementInfo(57, "La", "Lanthanum"),
    ElementInfo(58, "Ce", "Cerium"),
    ElementInfo(59, "Pr", "Praseodymium"),
    ElementInfo(60, "Nd", "Neodymium"),
    ElementInfo(61, "Pm", "Promethium"),
    ElementInfo(62, "Sm", "Samarium"),
    ElementInfo(63, "Eu", "Europium"),
    ElementInfo(64, "Gd", "Gadolinium"),
    ElementInfo(65, "Tb", "Terbium"),
    ElementInfo(66, "Dy", "Dysprosium"),
    ElementInfo(67, "Ho", "Holmium"),
    ElementInfo(68, "Er", "Erbium"),
    ElementInfo(69, "Tm", "Thulium"),
    ElementInfo(70, "Yb", "Ytterbium"),
    ElementInfo(71, "Lu", "Lutetium"),
    ElementInfo(72, "Hf", "Hafnium"),
    ElementInfo(73, "Ta", "Tantalum"),
    ElementInfo(74, "W", "Tungsten"),
    ElementInfo(75, "Re", "Rhenium"),
    ElementInfo(76, "Os", "Osmium"),
    ElementInfo(77, "Ir", "Iridium"),
    ElementInfo(78, "Pt", "Platinum"),
    ElementInfo(79, "Au", "Gold"),
    ElementInfo(80, "Hg", "Mercury"),
    ElementInfo(81, "Tl", "Thallium"),
    ElementInfo(82, "Pb", "Lead"),
    ElementInfo(83, "Bi", "Bismuth"),
    ElementInfo(84, "Po", "Polonium"),
    ElementInfo(85, "At", "Astatine"),
    ElementInfo(86, "Rn", "Radon"),
    ElementInfo(87, "Fr", "Francium"),
    ElementInfo(88, "Ra", "Radium"),
    ElementInfo(89, "Ac", "Actinium"),
    ElementInfo(90, "Th", "Thorium"),
    ElementInfo(91, "Pa", "Protactinium"),
    ElementInfo(92, "U", "Uranium"),
    ElementInfo(93, "Np", "Neptunium"),
    ElementInfo(94, "Pu", "Plutonium"),
    ElementInfo(95, "Am", "Americium"),
    ElementInfo(96, "Cm", "Curium"),
    ElementInfo(97, "Bk", "Berkelium"),
    ElementInfo(98, "Cf", "Californium"),
    ElementInfo(99, "Es", "Einsteinium"),
    ElementInfo(100, "Fm", "Fermium"),
    ElementInfo(101, "Md", "Mendelevium"),
    ElementInfo(102, "No", "Nobelium"),
    ElementInfo(103, "Lr", "Lawrencium"),
    ElementInfo(104, "Rf", "Rutherfordium"),
    ElementInfo(105, "Db", "Dubnium"),
    ElementInfo(106, "Sg", "Seaborgium"),
    ElementInfo(107, "Bh", "Bohrium"),
    ElementInfo(108, "Hs", "Hassium"),
    ElementInfo(109, "Mt", "Meitnerium"),
    ElementInfo(110, "Ds", "Darmstadtium"),
    ElementInfo(111, "Rg", "Roentgenium"),
    ElementInfo(112, "Cn", "Copernicium"),
    ElementInfo(113, "Nh", "Nihonium"),
    ElementInfo(114, "Fl", "Flerovium"),
    ElementInfo(115, "Mc", "Moscovium"),
    ElementInfo(116, "Lv", "Livermorium"),
    ElementInfo(117, "Ts", "Tennessine"),
    ElementInfo(118, "Og", "Oganesson"),
]

ELEMENTS_BY_Z = {e.Z: e for e in ELEMENTS}
ELEMENTS_BY_SYMBOL = {e.symbol.upper(): e for e in ELEMENTS}
ELEMENTS_BY_NAME = {e.name.lower(): e for e in ELEMENTS}


def get_element_info(key: int | str) -> ElementInfo:
    """Look up an element by atomic number, symbol, or name."""
    if isinstance(key, int):
        if key in ELEMENTS_BY_Z:
            return ELEMENTS_BY_Z[key]
        raise ValueError(f"No element with atomic number {key}.")

    s = str(key).strip()
    if s.isdigit():
        z = int(s)
        if z in ELEMENTS_BY_Z:
            return ELEMENTS_BY_Z[z]
        raise ValueError(f"No element with atomic number {z}.")

    e = ELEMENTS_BY_SYMBOL.get(s.upper())
    if e is not None:
        return e

    e = ELEMENTS_BY_NAME.get(s.lower())
    if e is not None:
        return e

    raise ValueError(f"Could not interpret '{key}' as an element.")


# ---------------------------------------------------------------------------
# Nuclear radius (approximate) in Bohr radii
# ---------------------------------------------------------------------------

def nuclear_radius_bohr(Z: int) -> float:
    """
    Approximate nuclear radius in Bohr radii using
    R ≈ r0 * A^(1/3), with r0 ≈ 1.2 fm, A ≈ 2Z (very rough).
    1 fm ≈ 1.8897e-5 a0.
    """
    if Z <= 0:
        return 0.0
    if Z == 1:
        A = 1
    elif Z == 2:
        A = 4
    else:
        A = int(2.0 * Z)
    r0_fm = 1.2
    fm_to_bohr = 1.8897e-5
    return r0_fm * fm_to_bohr * (A ** (1.0 / 3.0))


# ---------------------------------------------------------------------------
# Valence orbital heuristic (for the "Suggest valence" button)
# ---------------------------------------------------------------------------

def suggest_valence_quantum_numbers(Z: int):
    """
    Rough heuristic for a "valence" orbital for element with atomic
    number Z. Returns (n, l, m, description), e.g. (2, 1, 0, "2p").
    """
    if 1 <= Z <= 2:
        n, l = 1, 0   # 1s
    elif 3 <= Z <= 4:
        n, l = 2, 0   # 2s
    elif 5 <= Z <= 10:
        n, l = 2, 1   # 2p
    elif 11 <= Z <= 12:
        n, l = 3, 0   # 3s
    elif 13 <= Z <= 18:
        n, l = 3, 1   # 3p
    elif 19 <= Z <= 20:
        n, l = 4, 0   # 4s
    elif 21 <= Z <= 30:
        n, l = 3, 2   # 3d
    elif 31 <= Z <= 36:
        n, l = 4, 1   # 4p
    elif 37 <= Z <= 38:
        n, l = 5, 0   # 5s
    elif 39 <= Z <= 48:
        n, l = 4, 2   # 4d
    elif 49 <= Z <= 54:
        n, l = 5, 1   # 5p
    elif 55 <= Z <= 56:
        n, l = 6, 0   # 6s
    elif Z == 57:
        n, l = 5, 2   # 5d (La)
    elif 58 <= Z <= 71:
        n, l = 4, 3   # 4f
    elif 72 <= Z <= 80:
        n, l = 5, 2   # 5d
    elif 81 <= Z <= 86:
        n, l = 6, 1   # 6p
    elif 87 <= Z <= 88:
        n, l = 7, 0   # 7s
    elif Z == 89:
        n, l = 6, 2   # 6d (Ac)
    elif 90 <= Z <= 103:
        n, l = 5, 3   # 5f
    elif 104 <= Z <= 112:
        n, l = 6, 2   # 6d
    elif 113 <= Z <= 118:
        n, l = 7, 1   # 7p
    else:
        n, l = 1, 0   # fallback

    m = 0  # default orientation
    subshell_letters = "spdfghijk"
    subshell = subshell_letters[l] if l < len(subshell_letters) else "?"
    desc = f"{n}{subshell}"
    return n, l, m, desc


# ---------------------------------------------------------------------------
# Ground-state electron configuration (Aufbau) generator
# ---------------------------------------------------------------------------

def build_electron_configuration(Z: int):
    """
    Simple Aufbau filling (no special-case exceptions like Cr, Cu, etc).
    Returns a list of (n, l, occupancy) subshells whose total electrons = Z.
    """
    # Order of subshell filling (n, l)
    order = [
        (1, 0),
        (2, 0), (2, 1),
        (3, 0), (3, 1),
        (4, 0), (3, 2),
        (4, 1),
        (5, 0), (4, 2),
        (5, 1),
        (6, 0), (4, 3),
        (5, 2),
        (6, 1),
        (7, 0), (5, 3),
        (6, 2),
        (7, 1),
    ]

    remaining = Z
    config = []
    for n, l in order:
        if remaining <= 0:
            break
        cap = 2 * (2 * l + 1)   # subshell capacity = 2(2l+1)
        occ = min(cap, remaining)
        if occ > 0:
            config.append((n, l, occ))
        remaining -= occ
    return config


# ---------------------------------------------------------------------------
# Hydrogenic radial function, energy, expectation values, and orbital grid
# ---------------------------------------------------------------------------

def hydrogenic_radial_function(n: int, l: int, Z_nuc: int, r: np.ndarray) -> np.ndarray:
    """
    Radial part R_{n,l}(r) of the hydrogen-like wavefunction in atomic units.
    """
    if not (0 <= l < n):
        raise ValueError("Radial: quantum numbers must satisfy 0 <= l < n.")

    rho = 2.0 * Z_nuc * r / n
    laguerre_poly = genlaguerre(n - l - 1, 2 * l + 1)
    prefactor = math.sqrt(
        (2.0 * Z_nuc / n) ** 3
        * math.factorial(n - l - 1)
        / (2.0 * n * math.factorial(n + l))
    )
    radial = prefactor * np.exp(-rho / 2.0) * (rho**l) * laguerre_poly(rho)
    return radial


def hydrogenic_energy_eV(Z: int, n: int) -> float:
    """
    Exact non-relativistic hydrogenic energy (no reduced-mass or fine-structure
    corrections), in eV:

        E_n = -13.605693 eV * Z² / n²
    """
    if n <= 0:
        raise ValueError("Principal quantum number n must be >= 1.")
    RY_EV = 13.605693  # Rydberg constant in eV (approx)
    return -RY_EV * (Z ** 2) / (n ** 2)


def hydrogenic_expectation_r_bohr(Z: int, n: int, l: int) -> float:
    """
    Analytic hydrogenic expectation value <r> in Bohr radii:

        <r> = (a0 / (2Z)) * (3 n² - l(l + 1))

    in atomic units where a0 = 1.
    """
    if n <= 0 or l < 0 or l >= n:
        raise ValueError("Invalid quantum numbers for <r>.")
    return (3.0 * (n ** 2) - l * (l + 1)) / (2.0 * Z)


def pretty_time_scale(seconds: float) -> str:
    """
    Format a time in seconds into a human-friendly string with SI prefixes.
    """
    if seconds <= 0 or math.isnan(seconds) or math.isinf(seconds):
        return "N/A"

    # Use sub-second prefixes commonly relevant for atomic physics
    units = [
        (1e-18, "as"),  # attoseconds
        (1e-15, "fs"),
        (1e-12, "ps"),
        (1e-9, "ns"),
        (1e-6, "µs"),
        (1e-3, "ms"),
        (1.0, "s"),
    ]
    for scale, suffix in units:
        if seconds < 1000 * scale:
            value = seconds / scale
            if value < 0.01:
                return f"{seconds:.2e} s"
            return f"{value:.3g} {suffix}"
    # Bigger than ~1000 s
    return f"{seconds:.3g} s"


def hydrogenic_orbital_grid(
    n: int,
    l: int,
    m: int,
    Z_nuc: int = 1,
    grid_size: int = 60,
    r_max: float = 20.0,
):
    """
    Compute ψ_nlm and |ψ|^2 on a 3D Cartesian grid for a hydrogen-like atom.

    Returns:
        x   : 1D array of coordinate values
        P   : 3D array of |ψ|^2
        psi : 3D complex array of ψ
    """
    if not (0 <= l < n):
        raise ValueError("Quantum numbers must satisfy 0 <= l < n.")
    if abs(m) > l:
        raise ValueError("|m| must be <= l.")

    # Cartesian grid
    x = np.linspace(-r_max, r_max, grid_size)
    X, Y, Zc = np.meshgrid(x, x, x, indexing="ij")

    # Spherical coordinates
    r = np.sqrt(X**2 + Y**2 + Zc**2)
    theta = np.zeros_like(r)
    nonzero = r > 1e-12
    theta[nonzero] = np.arccos(Zc[nonzero] / r[nonzero])
    phi = np.arctan2(Y, X)

    # Radial part R_{n,l}(r)
    radial = hydrogenic_radial_function(n, l, Z_nuc, r)

    # Angular part Y_l^m(θ, φ)
    angular = sph_harm(m, l, phi, theta)  # signature: (m, l, φ, θ)

    psi = radial * angular
    prob_density = np.abs(psi) ** 2

    return x, prob_density, psi


# ---------------------------------------------------------------------------
# Isosurface geometry helper (shared by plotting + STL + animation)
# ---------------------------------------------------------------------------

def compute_isosurface_geometry(
    x: np.ndarray,
    P_field: np.ndarray,
    iso_level: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute marching-cubes isosurface geometry for a scalar volume P_field.

    Args:
        x: 1D coordinate array (len N).
        P_field: 3D volume (shape (N,N,N)), typically normalized to [0,1].
        iso_level: level between 0 and 1 in that field.

    Returns:
        verts_xyz: (V,3) array of vertices in physical coordinates.
        faces: (F,3) int array of triangle indices into verts_xyz.
        verts_idx: (V,3) array of vertex positions in index space (z,y,x).
    """
    if not HAVE_SKIMAGE:
        raise RuntimeError(
            "scikit-image is not installed. Install with:\n"
            "  python3 -m pip install --user scikit-image"
        )

    # marching_cubes expects (z, y, x)
    volume = np.transpose(P_field, (2, 1, 0))

    verts_idx, faces, normals, values = marching_cubes(volume=volume, level=iso_level)

    N = len(x)
    x_min, x_max = x[0], x[-1]
    if N > 1:
        dx = (x_max - x_min) / (N - 1)
    else:
        dx = 1.0

    # verts_idx are in (z, y, x) index space; convert to real coords
    Xv = x_min + verts_idx[:, 2] * dx
    Yv = x_min + verts_idx[:, 1] * dx
    Zv = x_min + verts_idx[:, 0] * dx
    verts_xyz = np.column_stack((Xv, Yv, Zv))

    return verts_xyz, faces, verts_idx


# ---------------------------------------------------------------------------
# STL export
# ---------------------------------------------------------------------------

def write_binary_stl(
    filename: str,
    verts_xyz: np.ndarray,
    faces: np.ndarray,
    header_comment: str = "",
):
    """
    Write a binary STL file from vertices and faces.

    Normals are written as zero; most viewers can recalculate them.
    """
    with open(filename, "wb") as f:
        header_bytes = header_comment.encode("ascii", errors="replace")[:80]
        header_bytes = header_bytes.ljust(80, b" ")
        f.write(header_bytes)

        n_faces = faces.shape[0]
        f.write(struct.pack("<I", n_faces))

        # Write each triangle
        for i0, i1, i2 in faces:
            # normal vector (nx, ny, nz) – here set to 0,0,0
            f.write(struct.pack("<3f", 0.0, 0.0, 0.0))

            for idx in (i0, i1, i2):
                vx, vy, vz = verts_xyz[idx]
                f.write(struct.pack("<3f", float(vx), float(vy), float(vz)))

            # attribute byte count
            f.write(struct.pack("<H", 0))


def export_orbital_stl(
    filename: str,
    element_key: int | str,
    n: int,
    l: int,
    m: int,
    iso_level: float,
    grid_size: int = 70,
    r_max: float = 15.0,
    invert: bool = False,
):
    """
    Compute the hydrogen-like orbital isosurface and export as binary STL.

    If invert=False:
        - STL contains just the orbital isosurface shell.

    If invert=True:
        - STL contains the orbital isosurface shell PLUS a bounding cube
          [−r_max, +r_max]^3. This represents a solid cube with the orbital
          region hollowed out as channels (voids) inside.
    """
    element = get_element_info(element_key)

    if not (0 <= l < n):
        raise ValueError("Quantum numbers must satisfy 0 <= l < n.")
    if abs(m) > l:
        raise ValueError("|m| must be <= l.")
    if not (0.0 < iso_level < 1.0):
        raise ValueError("iso_level must be between 0 and 1.")

    x, P, psi = hydrogenic_orbital_grid(
        n=n,
        l=l,
        m=m,
        Z_nuc=element.Z,
        grid_size=grid_size,
        r_max=r_max,
    )

    P_max = float(P.max())
    if P_max <= 0.0:
        raise RuntimeError("Probability density is zero everywhere; cannot build isosurface.")

    P_norm = P / P_max

    # Always build geometry from the true probability field (no fake 1-P inversion).
    verts_orb, faces_orb, _ = compute_isosurface_geometry(x, P_norm, iso_level)

    if invert:
        # Build a bounding cube over the same coordinate range [x[0], x[-1]].
        xmin, xmax = x[0], x[-1]
        ymin, ymax = xmin, xmax
        zmin, zmax = xmin, xmax

        cube_verts = np.array(
            [
                [xmin, ymin, zmin],
                [xmax, ymin, zmin],
                [xmax, ymax, zmin],
                [xmin, ymax, zmin],
                [xmin, ymin, zmax],
                [xmax, ymin, zmax],
                [xmax, ymax, zmax],
                [xmin, ymax, zmax],
            ],
            dtype=float,
        )

        cube_faces = np.array(
            [
                [0, 1, 2], [0, 2, 3],  # bottom
                [4, 5, 6], [4, 6, 7],  # top
                [0, 1, 5], [0, 5, 4],  # front
                [2, 3, 7], [2, 7, 6],  # back
                [1, 2, 6], [1, 6, 5],  # right
                [3, 0, 4], [3, 4, 7],  # left
            ],
            dtype=int,
        )

        offset = verts_orb.shape[0]
        faces_cube = cube_faces + offset

        verts_all = np.vstack([verts_orb, cube_verts])
        faces_all = np.vstack([faces_orb, faces_cube])
    else:
        verts_all, faces_all = verts_orb, faces_orb

    inv_tag = "invert=1" if invert else "invert=0"
    header = f"{element.symbol} Z={element.Z}, n={n}, l={l}, m={m}, iso={iso_level:.3f}, {inv_tag}"
    write_binary_stl(filename, verts_all, faces_all, header_comment=header)


# ---------------------------------------------------------------------------
# 3D isosurface plot (Modes A & B)
# ---------------------------------------------------------------------------

def plot_orbital_surface(
    x,
    prob_density,
    psi,
    element: ElementInfo,
    n: int,
    l: int,
    m: int,
    iso_level: float = 0.1,
    mode: str = "A",
    block: bool = True,
    invert: bool = False,  # kept for API consistency; no field inversion here
):
    """
    Plot a 3D isosurface ("shell") of |ψ|^2 using marching_cubes.

    - iso_level: 0 < iso_level < 1
      Isosurface at P_norm = iso_level, where P_norm = |ψ|² / max(|ψ|²).

    - mode:
        "A": Shape only (single color, constant alpha)
        "B": Probability-colored surface (color encodes |ψ|² on surface)

    Returns:
        frac_inside (float or None): approximate fraction of total *electron
        probability* in the region where |ψ|² ≥ iso_level * max(|ψ|²).
    """
    if not HAVE_SKIMAGE:
        raise RuntimeError(
            "scikit-image is not installed. Install with:\n"
            "  python3 -m pip install --user scikit-image"
        )

    if not (0.0 < iso_level < 1.0):
        raise ValueError("iso_level must be between 0 and 1 (exclusive).")

    P = prob_density
    P_max = float(P.max())
    if P_max <= 0.0:
        raise RuntimeError("Probability density is zero everywhere; cannot build isosurface.")

    P_norm = P / P_max

    # --- Approximate "how much probability is in the high-prob region?" ---
    frac_inside = None
    try:
        dx_grid = x[1] - x[0] if len(x) > 1 else 1.0
        dV = dx_grid ** 3
        P_total = float(np.sum(P) * dV)
        cut = iso_level * P_max  # threshold in true P
        mask = P >= cut
        P_inside = float(np.sum(P[mask]) * dV)
        frac_inside = P_inside / P_total if P_total > 0 else 0.0
        print(
            f"[3D] Iso level {iso_level:.3f} => |ψ|² = {iso_level:.1%} of max, "
            f"region |ψ|² ≥ that encloses ~{frac_inside*100:.1f}% of total probability (approx)."
        )
    except Exception:
        pass

    # Geometry from true probability field
    verts_xyz, faces, verts_idx = compute_isosurface_geometry(x, P_norm, iso_level)

    # Colors
    if mode == "A":
        # Mode A: Shape only – single cyan-ish color, constant alpha
        face_color = np.array([0.3, 0.8, 1.0, 0.5])  # RGBA
        colors = np.repeat(face_color[np.newaxis, :], faces.shape[0], axis=0)
    else:
        # Mode B: Probability-colored surface – color encodes *actual* |ψ|²
        P_vol = np.transpose(P_norm, (2, 1, 0))  # (z, y, x) of normalized P
        zi = np.clip(np.rint(verts_idx[:, 0]).astype(int), 0, P_vol.shape[0] - 1)
        yi = np.clip(np.rint(verts_idx[:, 1]).astype(int), 0, P_vol.shape[1] - 1)
        xi = np.clip(np.rint(verts_idx[:, 2]).astype(int), 0, P_vol.shape[2] - 1)
        P_vert = P_vol[zi, yi, xi]

        face_vals_raw = P_vert[faces].mean(axis=1)
        maxP = face_vals_raw.max()
        if maxP <= 0:
            vals_norm = face_vals_raw
        else:
            vals_norm = face_vals_raw / maxP  # 0..1

        cmap = plt.get_cmap("viridis")
        colors = cmap(vals_norm)
        # Constant alpha
        colors[:, 3] = 0.6

    fig = plt.figure(figsize=(7, 7))
    # --- Dark theme background ---
    fig.patch.set_facecolor("black")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("black")

    # Dark panes, subtle grid
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.set_pane_color((0, 0, 0, 1))
            axis._axinfo["grid"]["color"] = (0.3, 0.3, 0.3, 0.3)
        except Exception:
            pass

    # Axis labels, ticks, title in white
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.zaxis.label.set_color("white")
    ax.tick_params(colors="white")

    mesh = Poly3DCollection(verts_xyz[faces])
    mesh.set_facecolor(colors)
    mesh.set_edgecolor("none")
    ax.add_collection3d(mesh)

    # Nucleus: draw to physical scale in Bohr radii (tiny), in white for visibility.
    r_phys = nuclear_radius_bohr(element.Z)
    print(f"[3D] Nucleus for Z={element.Z}: physical radius ~ {r_phys:.3e} a0")

    if r_phys > 0.0:
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 15)
        xs = r_phys * np.outer(np.cos(u), np.sin(v))
        ys = r_phys * np.outer(np.sin(u), np.sin(v))
        zs = r_phys * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(xs, ys, zs, color="white", alpha=0.9)

    # Set equal aspect ratio
    x_min_v, x_max_v = verts_xyz[:, 0].min(), verts_xyz[:, 0].max()
    y_min_v, y_max_v = verts_xyz[:, 1].min(), verts_xyz[:, 1].max()
    z_min_v, z_max_v = verts_xyz[:, 2].min(), verts_xyz[:, 2].max()

    max_range = max(
        x_max_v - x_min_v,
        y_max_v - y_min_v,
        z_max_v - z_min_v,
    ) / 2.0

    mid_x = 0.5 * (x_max_v + x_min_v)
    mid_y = 0.5 * (y_max_v + y_min_v)
    mid_z = 0.5 * (z_max_v + z_min_v)

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    ax.set_xlabel("x (a₀)")
    ax.set_ylabel("y (a₀)")
    ax.set_zlabel("z (a₀)")

    mode_name = "Shape only" if mode == "A" else "Probability-colored surface"
    title = f"{element.symbol} (Z={element.Z}) – n={n}, l={l}, m={m} – {mode_name}"
    ax.set_title(title, color="white")

    plt.tight_layout()
    plt.show(block=block)

    return frac_inside


# ---------------------------------------------------------------------------
# Mode C – 2D slice (|ψ|² in z=0 plane)
# ---------------------------------------------------------------------------

def plot_slice_2d(
    x,
    prob_density,
    element: ElementInfo,
    n: int,
    l: int,
    m: int,
    block: bool = True,
):
    """
    Plot a 2D heatmap of |ψ|² in the z=0 plane (Mode C).
    """
    P = prob_density
    N = P.shape[2]
    z_index = N // 2  # slice closest to z=0
    P_slice = P[:, :, z_index]  # shape (Nx, Ny)

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")

    # Heatmap of |ψ|²
    extent = [x[0], x[-1], x[0], x[-1]]
    im = ax.imshow(
        P_slice.T,
        extent=extent,
        origin="lower",
        cmap="inferno",
        aspect="equal",
    )

    ax.set_xlabel("x (a₀)", color="white")
    ax.set_ylabel("y (a₀)", color="white")
    ax.tick_params(colors="white")

    title = f"{element.symbol} (Z={element.Z}) – n={n}, l={l}, m={m}\n|ψ|² slice in z=0 plane"
    ax.set_title(title, color="white")

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="white")
    for label in cbar.ax.get_yticklabels():
        label.set_color("white")

    plt.tight_layout()
    plt.show(block=block)


# ---------------------------------------------------------------------------
# Mode E – 2D phase slice: arg(ψ) in z=0 plane
# ---------------------------------------------------------------------------

def plot_phase_slice_2d(
    x,
    psi,
    element: ElementInfo,
    n: int,
    l: int,
    m: int,
    block: bool = True,
):
    """
    Plot arg(ψ) (the complex phase) in the z=0 plane.

    This is helpful for visualizing:
      - regions where the wavefunction changes sign,
      - the azimuthal dependence for m != 0,
      - phase structure relevant to interference and superpositions.
    """
    N = psi.shape[2]
    z_index = N // 2
    psi_slice = psi[:, :, z_index]

    phase = np.angle(psi_slice)  # -π..π

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")

    extent = [x[0], x[-1], x[0], x[-1]]
    im = ax.imshow(
        phase.T,
        extent=extent,
        origin="lower",
        cmap="twilight",  # cyclic colormap, good for phase
        aspect="equal",
        vmin=-math.pi,
        vmax=math.pi,
    )

    ax.set_xlabel("x (a₀)", color="white")
    ax.set_ylabel("y (a₀)", color="white")
    ax.tick_params(colors="white")

    title = (
        f"{element.symbol} (Z={element.Z}) – n={n}, l={l}, m={m}\n"
        "Phase arg(ψ) slice in z=0 plane"
    )
    ax.set_title(title, color="white")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Phase arg(ψ)", color="white")
    cbar.ax.tick_params(colors="white")
    for label in cbar.ax.get_yticklabels():
        label.set_color("white")

    # Optionally mark branch cut at -π/π
    plt.tight_layout()
    plt.show(block=block)


# ---------------------------------------------------------------------------
# Mode D – Radial probability 4π r² |R_nl(r)|²
# ---------------------------------------------------------------------------

def plot_radial_distribution(
    n: int,
    l: int,
    Z_nuc: int,
    r_max: float = 20.0,
    num_points: int = 1000,
    block: bool = True,
):
    """
    Plot the radial probability distribution: 4π r² |R_nl(r)|² vs r.
    This is valid for any l, but is easiest to interpret for s-orbitals (l=0).
    """
    r = np.linspace(0, r_max, num_points)
    R = hydrogenic_radial_function(n, l, Z_nuc, r)
    P_r = 4.0 * math.pi * (np.abs(R) ** 2) * (r ** 2)

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")

    ax.plot(r, P_r, color="white")
    ax.set_xlabel("r (a₀)", color="white")
    ax.set_ylabel("Radial probability density  4π r² |R(r)|² (arb. units)", color="white")
    ax.tick_params(colors="white")
    ax.yaxis.label.set_color("white")

    title = f"Radial probability distribution – n={n}, l={l}, Z={Z_nuc}"
    ax.set_title(title, color="white")

    plt.tight_layout()
    plt.show(block=block)


# ---------------------------------------------------------------------------
# Extra: choose r_max for animation (Z-aware zoom)
# ---------------------------------------------------------------------------

def choose_r_max(Z: int, n1: int, n2: int) -> float:
    """
    Choose a spatial window r_max (in Bohr) adapted to Z and the larger n.

    Orbital size scale ~ a0 n^2 / Z. We pick
        r_scale ~ C * n_max^2 / Z
    then clamp to [r_min, r_max_cap] so:
      - higher-Z (more compact) ions are zoomed in,
      - we don't blow up to huge windows for small Z.
    """
    n_max = max(n1, n2)
    C = 5.0
    r_scale = C * (n_max ** 2) / max(Z, 1)
    r_min = 5.0
    r_max_cap = 15.0
    r = max(r_min, r_scale)
    r = min(r, r_max_cap)
    return r


# ---------------------------------------------------------------------------
# Real QM superposition animation
# ---------------------------------------------------------------------------

def animate_superposition(
    element: ElementInfo,
    n1: int,
    l1: int,
    m1: int,
    n2: int,
    l2: int,
    m2: int,
    iso_level: float = 0.1,
    grid_size: int = 40,
    speed_factor: float = 5.0,
    surface_mode: str = "B",
):
    """
    Animate a *real* QM superposition of two hydrogenic eigenstates:

        ψ(t) = (ψ₁ + e^{-i τ} ψ₂) / √2

    where τ is a dimensionless phase that we sweep from 0 → 2π. In an actual
    hydrogenic system, τ would correspond to τ = (E₂ - E₁) t / ħ. Here we treat
    τ as the time parameter directly (i.e., we choose units so ΔE/ħ = 1).

    We visualize |ψ(t)|² as a 3D isosurface at each τ.

    surface_mode:
        "A" -> single-color surface (shape only)
        "B" -> probability-colored surface (like Mode B)
    speed_factor: how fast frames update (larger = faster animation on screen).
    """
    if not HAVE_SKIMAGE:
        raise RuntimeError(
            "scikit-image is required for 3D animation (marching_cubes).\n"
            "Install with: python3 -m pip install --user scikit-image"
        )
    if not (0.0 < iso_level < 1.0):
        raise ValueError("iso_level must be between 0 and 1.")

    # Choose r_max based on Z and the bigger n so higher-Z ions are zoomed in
    r_max = choose_r_max(element.Z, n1, n2)

    # Precompute eigenstates on same grid
    x, P1, psi1 = hydrogenic_orbital_grid(
        n=n1, l=l1, m=m1, Z_nuc=element.Z, grid_size=grid_size, r_max=r_max
    )
    _, P2, psi2 = hydrogenic_orbital_grid(
        n=n2, l=l2, m=m2, Z_nuc=element.Z, grid_size=grid_size, r_max=r_max
    )

    # Approximate discrete normalization so amplitudes are comparable
    norm1 = np.sqrt(np.sum(P1))
    norm2 = np.sqrt(np.sum(P2))
    psi1n = psi1 / (norm1 + 1e-15)
    psi2n = psi2 / (norm2 + 1e-15)

    # Setup figure
    fig = plt.figure(figsize=(7, 7))
    fig.patch.set_facecolor("black")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("black")

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.set_pane_color((0, 0, 0, 1))
            axis._axinfo["grid"]["color"] = (0.3, 0.3, 0.3, 0.3)
        except Exception:
            pass
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.zaxis.label.set_color("white")
    ax.tick_params(colors="white")

    ax.set_xlim(-r_max, r_max)
    ax.set_ylim(-r_max, r_max)
    ax.set_zlim(-r_max, r_max)
    ax.set_xlabel("x (a₀)")
    ax.set_ylabel("y (a₀)")
    ax.set_zlabel("z (a₀)")

    # Nucleus
    r_nuc = nuclear_radius_bohr(element.Z)
    if r_nuc > 0.0:
        u = np.linspace(0, 2 * np.pi, 24)
        v = np.linspace(0, np.pi, 12)
        xs = r_nuc * np.outer(np.cos(u), np.sin(v))
        ys = r_nuc * np.outer(np.sin(u), np.sin(v))
        zs = r_nuc * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(xs, ys, zs, color="white", alpha=0.9)

    # Container for current mesh
    mesh_container = {"mesh": None}

    # Frames and timing
    num_frames = 160
    speed_factor = max(0.5, min(speed_factor, 20.0))
    base_interval_ms = 120.0
    interval_ms = base_interval_ms / speed_factor

    surface_mode = surface_mode.upper()

    def update(frame):
        # Dimensionless phase τ from 0 → 2π
        tau = 2.0 * math.pi * frame / num_frames

        # True QM superposition
        psi_t = (psi1n + psi2n * np.exp(-1j * tau)) / math.sqrt(2.0)
        P_t = np.abs(psi_t) ** 2

        P_max = float(P_t.max())
        if P_max <= 0.0:
            return []

        P_norm = P_t / P_max

        verts_xyz, faces, verts_idx = compute_isosurface_geometry(x, P_norm, iso_level)

        if mesh_container["mesh"] is not None:
            try:
                mesh_container["mesh"].remove()
            except Exception:
                pass

        mesh = Poly3DCollection(verts_xyz[faces])

        if surface_mode == "A":
            # Shape-only cyan
            face_color = np.array([0.3, 0.8, 1.0, 0.5])
            colors = np.repeat(face_color[np.newaxis, :], faces.shape[0], axis=0)
        else:
            # Probability-colored surface, based on P_norm at surface
            P_vol = np.transpose(P_norm, (2, 1, 0))  # z,y,x
            zi = np.clip(np.rint(verts_idx[:, 0]).astype(int), 0, P_vol.shape[0] - 1)
            yi = np.clip(np.rint(verts_idx[:, 1]).astype(int), 0, P_vol.shape[1] - 1)
            xi = np.clip(np.rint(verts_idx[:, 2]).astype(int), 0, P_vol.shape[2] - 1)
            P_vert = P_vol[zi, yi, xi]
            face_vals = P_vert[faces].mean(axis=1)
            maxP = face_vals.max()
            vals_norm = face_vals / maxP if maxP > 0 else face_vals
            cmap = plt.get_cmap("plasma")
            colors = cmap(vals_norm)
            colors[:, 3] = 0.6

        mesh.set_facecolor(colors)
        mesh.set_edgecolor("none")
        ax.add_collection3d(mesh)
        mesh_container["mesh"] = mesh

        ax.set_title(
            f"{element.symbol} (Z={element.Z}) – superposition\n"
            f"(n,l,m)=({n1},{l1},{m1}) & ({n2},{l2},{m2}),  τ = ΔE·t/ħ ≈ {tau:.2f}",
            color="white",
        )
        return [mesh]

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=num_frames,
        interval=interval_ms,
        blit=False,
        repeat=True,
    )
    animate_superposition._anim = anim  # keep reference

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Public helper – route to the right mode
# ---------------------------------------------------------------------------

def show_orbital_for_element(
    element_key: int | str,
    n: int,
    l: int,
    m: int,
    grid_size: int = 60,
    r_max: float = 15.0,
    iso_level: float = 0.1,
    mode: str = "A",
    block: bool = True,
    invert: bool = False,
):
    """
    Compute and display a hydrogen-like orbital for a given element, in the
    selected mode.

    element_key: atomic number, symbol, or name (e.g. 1, 'H', 'hydrogen')
    n, l, m: quantum numbers
    iso_level: fraction of max |ψ|^2 for the surface (0–1); used in 3D modes
    mode:
        "A" -> 3D shape-only isosurface
        "B" -> 3D probability-colored isosurface
        "C" -> 2D slice of |ψ|² at z=0
        "D" -> 1D radial probability 4π r² |R|² vs r
        "E" -> 2D phase map arg(ψ) at z=0
    invert:
        If True, this only affects STL export (solid-with-channels). The
        on-screen 3D preview always shows the true orbital surface.
    """
    element = get_element_info(element_key)

    mode = mode.upper()
    if mode in ("A", "B", "C", "E"):
        # Need full 3D grid
        x, P, psi = hydrogenic_orbital_grid(
            n=n,
            l=l,
            m=m,
            Z_nuc=element.Z,
            grid_size=grid_size,
            r_max=r_max,
        )
        if mode in ("A", "B"):
            frac_inside = plot_orbital_surface(
                x,
                P,
                psi,
                element=element,
                n=n,
                l=l,
                m=m,
                iso_level=iso_level,
                mode=mode,
                block=block,
                invert=invert,  # currently only used for labeling / consistency
            )
            return frac_inside
        elif mode == "C":
            # Mode C – 2D slice of probability
            plot_slice_2d(
                x,
                P,
                element=element,
                n=n,
                l=l,
                m=m,
                block=block,
            )
            return None
        else:
            # Mode E – 2D phase slice
            plot_phase_slice_2d(
                x,
                psi,
                element=element,
                n=n,
                l=l,
                m=m,
                block=block,
            )
            return None
    elif mode == "D":
        # Mode D – radial; no need for 3D grid
        plot_radial_distribution(
            n=n,
            l=l,
            Z_nuc=element.Z,
            r_max=r_max,
            num_points=1000,
            block=block,
        )
        return None
    else:
        # Fallback to Mode A
        x, P, psi = hydrogenic_orbital_grid(
            n=n,
            l=l,
            m=m,
            Z_nuc=element.Z,
            grid_size=grid_size,
            r_max=r_max,
        )
        frac_inside = plot_orbital_surface(
            x,
            P,
            psi,
            element=element,
            n=n,
            l=l,
            m=m,
            iso_level=iso_level,
            mode="A",
            block=block,
            invert=invert,
        )
        return frac_inside


# ---------------------------------------------------------------------------
# Tkinter GUI
# ---------------------------------------------------------------------------

def launch_gui():
    try:
        import tkinter as tk
        from tkinter import ttk, messagebox, filedialog
    except ImportError:
        print("Tkinter is not installed. Install with: sudo apt install python3-tk")
        # Fallback: just show a default orbital
        show_orbital_for_element("H", n=2, l=1, m=0)
        return

    root = tk.Tk()
    root.title("Hydrogen-like Orbital Viewer (3D/2D/1D, STL, Channels, Superposition)")

    # Element dropdown values like: "H (1) Hydrogen"
    element_labels = [f"{e.symbol} ({e.Z}) {e.name}" for e in ELEMENTS]

    tk.Label(root, text="Element:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
    element_var = tk.StringVar(value=element_labels[0])
    element_combo = ttk.Combobox(
        root,
        textvariable=element_var,
        values=element_labels,
        state="readonly",
        width=25,
    )
    element_combo.grid(row=0, column=1, sticky="ew", padx=5, pady=5)

    # Ground-state configuration display
    config_text_var = tk.StringVar()
    tk.Label(root, text="Ground-state configuration (Aufbau):").grid(
        row=1, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 0)
    )
    config_label = tk.Label(
        root,
        textvariable=config_text_var,
        wraplength=400,
        justify="left",
        fg="darkgreen",
    )
    config_label.grid(row=2, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 5))

    tk.Label(root, text="Ground-state subshells (occupied, click to set n,l):").grid(
        row=3, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 0)
    )
    config_listbox = tk.Listbox(root, height=6, exportselection=False)
    config_listbox.grid(row=4, column=0, columnspan=2, sticky="nsew", padx=5, pady=(0, 5))

    # Quantum numbers for state 1
    tk.Label(root, text="n:").grid(row=5, column=0, sticky="w", padx=5, pady=5)
    n_var = tk.StringVar(value="2")
    n_spin = tk.Spinbox(root, from_=1, to=10, textvariable=n_var, width=5)
    n_spin.grid(row=5, column=1, sticky="w", padx=5, pady=5)

    tk.Label(root, text="l:").grid(row=6, column=0, sticky="w", padx=5, pady=5)
    l_var = tk.StringVar(value="1")
    l_spin = tk.Spinbox(root, from_=0, to=9, textvariable=l_var, width=5)
    l_spin.grid(row=6, column=1, sticky="w", padx=5, pady=5)

    tk.Label(root, text="m:").grid(row=7, column=0, sticky="w", padx=5, pady=5)
    m_var = tk.StringVar(value="0")
    m_spin = tk.Spinbox(root, from_=-9, to=9, textvariable=m_var, width=5)
    m_spin.grid(row=7, column=1, sticky="w", padx=5, pady=5)

    # Iso-level slider for density (used in modes A & B and in animation)
    tk.Label(root, text="Iso level (fraction of max |ψ|²) [3D modes]:").grid(
        row=8, column=0, sticky="w", padx=5, pady=5
    )
    iso_var = tk.DoubleVar(value=0.1)
    iso_scale = tk.Scale(
        root,
        from_=0.005,          # allow very low iso levels
        to=0.5,
        resolution=0.005,     # finer steps
        orient="horizontal",
        variable=iso_var,
        length=200,
    )
    iso_scale.grid(row=8, column=1, sticky="ew", padx=5, pady=5)

    # Preset orbital selection
    tk.Label(root, text="Orbital preset:").grid(row=9, column=0, sticky="w", padx=5, pady=5)
    preset_var = tk.StringVar()
    preset_options = [
        "Custom (use n,l,m)",
        "Classic 1s (n=1, l=0, m=0)",
        "Classic 2s (n=2, l=0, m=0)",
        "Classic 2p (n=2, l=1, m=0)",
        "Classic 3d (n=3, l=2, m=0)",
    ]
    preset_var.set(preset_options[0])
    preset_combo = ttk.Combobox(
        root,
        textvariable=preset_var,
        values=preset_options,
        state="readonly",
        width=40,
    )
    preset_combo.grid(row=9, column=1, sticky="ew", padx=5, pady=5)

    # Mode selection dropdown
    tk.Label(root, text="Mode:").grid(row=10, column=0, sticky="w", padx=5, pady=5)
    mode_var = tk.StringVar()
    mode_options = [
        "Mode A: 3D shape only (isosurface)",
        "Mode B: 3D probability-colored surface",
        "Mode C: 2D slice of |ψ|² (z=0 plane)",
        "Mode D: 1D radial probability 4π r² |R|²",
        "Mode E: 2D phase of ψ (z=0 plane)",
    ]
    mode_var.set(mode_options[0])
    mode_combo = ttk.Combobox(
        root,
        textvariable=mode_var,
        values=mode_options,
        state="readonly",
        width=40,
    )
    mode_combo.grid(row=10, column=1, sticky="ew", padx=5, pady=5)

    # Invert probability checkbox (controls STL "channels mode")
    invert_var = tk.BooleanVar(value=False)
    invert_cb = tk.Checkbutton(
        root,
        text="Channels mode for STL: treat high-prob region as hollow inside a solid cube",
        variable=invert_var,
        anchor="w",
        justify="left",
        wraplength=380,
    )
    invert_cb.grid(row=11, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 5))

    # Iso info label: shows approximate probability fraction (for 3D modes)
    iso_info_var = tk.StringVar(value="")
    iso_info_label = tk.Label(
        root,
        textvariable=iso_info_var,
        fg="purple",
        wraplength=400,
        justify="left",
    )
    iso_info_label.grid(row=12, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 5))

    # Physics info label: energy, <r>, superposition beat period, etc.
    physics_info_var = tk.StringVar(value="")
    physics_info_label = tk.Label(
        root,
        textvariable=physics_info_var,
        fg="brown",
        wraplength=400,
        justify="left",
    )
    physics_info_label.grid(row=13, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 5))

    # Label to show what was suggested / picked
    suggest_label = tk.Label(root, text="", fg="blue")
    suggest_label.grid(row=14, column=0, columnspan=2, sticky="w", padx=5, pady=5)

    subshell_letters = "spdfghijk"

    def update_configuration_display():
        """Update ground-state config text + listbox when element changes."""
        sel = element_var.get()
        symbol = sel.split()[0]  # "H" from "H (1) Hydrogen"
        element = get_element_info(symbol)
        cfg = build_electron_configuration(element.Z)

        # Text line like "1s2 2s2 2p6 ..."
        parts = []
        for n_cfg, l_cfg, occ in cfg:
            letter = subshell_letters[l_cfg] if l_cfg < len(subshell_letters) else "?"
            parts.append(f"{n_cfg}{letter}{occ}")
        config_text_var.set(" ".join(parts))

        # Listbox items like "2p  (6 e-)"
        config_listbox.delete(0, "end")
        for n_cfg, l_cfg, occ in cfg:
            letter = subshell_letters[l_cfg] if l_cfg < len(subshell_letters) else "?"
            config_listbox.insert("end", f"{n_cfg}{letter}  ({occ} e-)")

        # Store the raw data so we can map selection -> n,l
        config_listbox.subshells = cfg

    def on_listbox_select(event):
        """When user clicks a subshell, set n,l (m=0) to that orbital."""
        if not hasattr(config_listbox, "subshells"):
            return
        sel = config_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx < 0 or idx >= len(config_listbox.subshells):
            return
        n_sel, l_sel, occ = config_listbox.subshells[idx]
        n_var.set(str(n_sel))
        l_var.set(str(l_sel))
        m_var.set("0")
        suggest_label.config(
        text=f"From ground state: n={n_sel}, l={l_sel}, m=0 (subshell with {occ} e-)"
        )
        iso_info_var.set("")
        physics_info_var.set("")
        preset_var.set(preset_options[0])  # back to Custom

    def on_suggest():
        """Suggest a likely valence orbital for the selected element."""
        try:
            sel = element_var.get()
            symbol = sel.split()[0]
            element = get_element_info(symbol)
            n_s, l_s, m_s, desc = suggest_valence_quantum_numbers(element.Z)

            n_var.set(str(n_s))
            l_var.set(str(l_s))
            m_var.set(str(m_s))

            suggest_label.config(
                text=f"Suggested valence: {desc} (n={n_s}, l={l_s}, m={m_s})"
            )
            iso_info_var.set("")
            physics_info_var.set("")
            preset_var.set(preset_options[0])  # back to Custom
        except Exception as exc:
            suggest_label.config(text="")
            iso_info_var.set("")
            physics_info_var.set("")
            messagebox.showerror("Error", str(exc))

    def on_preset_change(event=None):
        """When user picks a preset, set n,l,m accordingly."""
        label = preset_var.get().strip()
        if label.startswith("Custom"):
            # Do nothing; user will set n,l,m manually
            return

        # Default values
        n_p, l_p, m_p = 1, 0, 0

        if "1s" in label:
            n_p, l_p, m_p = 1, 0, 0
        elif "2s" in label:
            n_p, l_p, m_p = 2, 0, 0
        elif "2p" in label:
            n_p, l_p, m_p = 2, 1, 0
        elif "3d" in label:
            n_p, l_p, m_p = 3, 2, 0

        n_var.set(str(n_p))
        l_var.set(str(l_p))
        m_var.set(str(m_p))
        suggest_label.config(
            text=f"Preset selected: n={n_p}, l={l_p}, m={m_p}"
        )
        iso_info_var.set("")
        physics_info_var.set("")

    def mode_code_from_label(label: str) -> str:
        """Extract 'A', 'B', 'C', 'D', or 'E' from the mode label string."""
        label = label.strip()
        if label.startswith("Mode A"):
            return "A"
        if label.startswith("Mode B"):
            return "B"
        if label.startswith("Mode C"):
            return "C"
        if label.startswith("Mode D"):
            return "D"
        if label.startswith("Mode E"):
            return "E"
        return "A"

    def current_element_symbol() -> str:
        sel = element_var.get()
        symbol = sel.split()[0]
        return symbol

    def update_physics_info_for_state(symbol: str, n: int, l: int, m: int):
        """Compute and display hydrogenic energy and <r> for a single eigenstate."""
        try:
            element = get_element_info(symbol)
            E = hydrogenic_energy_eV(element.Z, n)
            r_exp = hydrogenic_expectation_r_bohr(element.Z, n, l)
            # Convert <r> to Å using a0 ≈ 0.529 Å
            a0_angstrom = 0.529177
            r_ang = r_exp * a0_angstrom
            physics_info_var.set(
                f"Hydrogenic eigenstate (ignoring reduced mass / fine-structure):\n"
                f"E_n ≈ {E:.3f} eV  (Z={element.Z}, n={n})\n"
                f"⟨r⟩ ≈ {r_exp:.2f} a₀ ≈ {r_ang:.2f} Å  (analytic hydrogenic value)"
            )
        except Exception:
            # If something goes wrong, don't crash the GUI
            physics_info_var.set("")

    def on_plot():
        """Read GUI values and plot the chosen orbital."""
        try:
            symbol = current_element_symbol()

            n = int(n_var.get())
            l = int(l_var.get())
            m = int(m_var.get())
            iso_level = float(iso_var.get())
            mode_label = mode_var.get()
            mode_code = mode_code_from_label(mode_label)
            invert_flag = bool(invert_var.get())

            if not (0 <= l < n):
                raise ValueError("Quantum numbers must satisfy 0 <= l < n.")
            if abs(m) > l:
                raise ValueError("|m| must be <= l.")
            if mode_code in ("A", "B"):
                if not (0.0 < iso_level < 1.0):
                    raise ValueError("Iso level must be between 0 and 1 for 3D modes.")

            frac_inside = show_orbital_for_element(
                symbol,
                n=n,
                l=l,
                m=m,
                grid_size=70,
                r_max=15.0,
                iso_level=iso_level,
                mode=mode_code,
                block=False,  # don't block the GUI
                invert=invert_flag,
            )

            # Update probability iso info text
            if mode_code in ("A", "B"):
                if frac_inside is not None:
                    base_text = (
                        f"[{mode_label}] Iso {iso_level:.3f}: region where |ψ|² ≥ {iso_level:.1%} "
                        f"of its max contains ~{frac_inside*100:.1f}% of the electron probability (approx)."
                    )
                else:
                    base_text = (
                        f"[{mode_label}] Iso {iso_level:.3f}: couldn't estimate probability fraction."
                    )
                if invert_flag:
                    base_text += (
                        "  (Channels mode ON: STL export will create a solid cube with this "
                        "high-prob region hollowed out as internal channels.)"
                    )
                iso_info_var.set(base_text)
            elif mode_code == "C":
                iso_info_var.set(
                    "[Mode C] Showing a 2D slice of |ψ|² in the z=0 plane. "
                    "Iso level slider and channels mode do not apply in this mode."
                )
            elif mode_code == "E":
                iso_info_var.set(
                    "[Mode E] Showing the complex phase arg(ψ) in the z=0 plane. "
                    "Regions where the color jumps by π mark sign changes / nodes of the wavefunction."
                )
            else:  # mode D
                iso_info_var.set(
                    "[Mode D] Showing radial probability 4π r² |R(r)|² vs r. "
                    "Iso level slider and channels mode do not apply in this mode."
                )

            # Update physics info (energy and <r>) for the selected eigenstate
            update_physics_info_for_state(symbol, n, l, m)

        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def on_export_stl():
        """Export the current 3D isosurface as a binary STL file."""
        try:
            symbol = current_element_symbol()
            n = int(n_var.get())
            l = int(l_var.get())
            m = int(m_var.get())
            iso_level = float(iso_var.get())
            mode_label = mode_var.get()
            mode_code = mode_code_from_label(mode_label)
            invert_flag = bool(invert_var.get())

            if mode_code not in ("A", "B"):
                raise ValueError("STL export is only available for 3D modes A and B.")

            if not HAVE_SKIMAGE:
                raise RuntimeError(
                    "scikit-image is required for STL export (marching_cubes). "
                    "Install with: python3 -m pip install --user scikit-image"
                )

            if not (0.0 < iso_level < 1.0):
                raise ValueError("Iso level must be between 0 and 1 for STL export.")

            # Ask user for filename
            inv_suffix = "_channels" if invert_flag else ""
            default_name = f"{symbol}_n{n}_l{l}_m{m}_iso{iso_level:.3f}{inv_suffix}.stl"
            filename = filedialog.asksaveasfilename(
                defaultextension=".stl",
                filetypes=[("STL files", "*.stl"), ("All files", "*.*")],
                initialfile=default_name,
                title="Save isosurface as STL",
            )
            if not filename:
                return  # user cancelled

            export_orbital_stl(
                filename=filename,
                element_key=symbol,
                n=n,
                l=l,
                m=m,
                iso_level=iso_level,
                grid_size=70,
                r_max=15.0,
                invert=invert_flag,
            )

            if invert_flag:
                msg = (
                    "STL file saved.\n\n"
                    "Channels mode was ON, so this STL represents a solid cube "
                    "with the high-probability orbital region hollowed out as internal channels."
                )
            else:
                msg = "STL file saved.\n\nThis STL is just the orbital shell itself."
            messagebox.showinfo("STL Export", f"{msg}\n\n{filename}")

        except Exception as exc:
            messagebox.showerror("STL Export Error", str(exc))

    # ---------- NEW: superposition state 2 and animation controls ----------

    tk.Label(root, text="Superposition state 2 (for animation):").grid(
        row=16, column=0, sticky="w", padx=5, pady=(10, 0)
    )

    # Labels for n2, l2, m2 line
    frame_n2 = tk.Frame(root)
    frame_n2.grid(row=17, column=0, columnspan=2, sticky="w", padx=5, pady=2)
    tk.Label(frame_n2, text="n₂:").grid(row=0, column=0, padx=(0, 2))
    tk.Label(frame_n2, text="l₂:").grid(row=0, column=2, padx=(10, 2))
    tk.Label(frame_n2, text="m₂:").grid(row=0, column=4, padx=(10, 2))

    n2_var = tk.StringVar(value="3")
    l2_var = tk.StringVar(value="2")
    m2_var = tk.StringVar(value="0")

    tk.Spinbox(frame_n2, from_=1, to=10, textvariable=n2_var, width=4).grid(
        row=0, column=1, padx=(0, 0)
    )
    tk.Spinbox(frame_n2, from_=0, to=9, textvariable=l2_var, width=4).grid(
        row=0, column=3, padx=(0, 0)
    )
    tk.Spinbox(frame_n2, from_=-9, to=9, textvariable=m2_var, width=4).grid(
        row=0, column=5, padx=(0, 0)
    )

    tk.Label(root, text="Animation speed (1=slow, 10=fast):").grid(
        row=18, column=0, sticky="w", padx=5, pady=5
    )
    speed_var = tk.DoubleVar(value=5.0)
    tk.Scale(
        root,
        from_=1.0,
        to=10.0,
        resolution=0.5,
        orient="horizontal",
        variable=speed_var,
        length=200,
    ).grid(row=18, column=1, sticky="ew", padx=5, pady=5)

    def on_animate_superposition():
        """Animate real QM superposition between (n,l,m) and (n₂,l₂,m₂)."""
        try:
            symbol = current_element_symbol()
            element = get_element_info(symbol)

            n1 = int(n_var.get())
            l1 = int(l_var.get())
            m1 = int(m_var.get())
            n2 = int(n2_var.get())
            l2 = int(l2_var.get())
            m2 = int(m2_var.get())
            iso_level = float(iso_var.get())
            speed = float(speed_var.get())
            mode_label = mode_var.get()
            mode_code = mode_code_from_label(mode_label)  # only A/B used for surface style

            if not (0 <= l1 < n1):
                raise ValueError("For state 1: quantum numbers must satisfy 0 <= l₁ < n₁.")
            if abs(m1) > l1:
                raise ValueError("For state 1: |m₁| must be <= l₁.")
            if not (0 <= l2 < n2):
                raise ValueError("For state 2: quantum numbers must satisfy 0 <= l₂ < n₂.")
            if abs(m2) > l2:
                raise ValueError("For state 2: |m₂| must be <= l₂.")
            if not (0.0 < iso_level < 1.0):
                raise ValueError("Iso level must be between 0 and 1 for animation.")

            if n1 == n2 and l1 == l2 and m1 == m2:
                iso_info_var.set(
                    "Superposition of identical states: |ψ|² is time-independent "
                    "(physically correct). You can still run the animation, but "
                    "you won't see any change."
                )

            surface_mode = "A" if mode_code == "A" else "B"

            # Compute and display physical beat period based on ΔE
            try:
                E1 = hydrogenic_energy_eV(element.Z, n1)
                E2 = hydrogenic_energy_eV(element.Z, n2)
                dE = abs(E2 - E1)  # in eV
                if dE > 0.0:
                    # T = 2π ħ / ΔE
                    hbar_ev_s = 6.582119569e-16  # eV·s
                    T = 2.0 * math.pi * hbar_ev_s / dE
                    T_str = pretty_time_scale(T)
                    physics_info_var.set(
                        f"Superposition of hydrogenic levels n₁={n1}, n₂={n2}:\n"
                        f"E₁ ≈ {E1:.3f} eV,  E₂ ≈ {E2:.3f} eV,  ΔE ≈ {dE:.3f} eV\n"
                        f"Quantum beat period T = 2πħ/ΔE ≈ {T_str}\n"
                        "(Animation uses a dimensionless phase τ ∈ [0, 2π]; one full loop in τ\n"
                        "corresponds to one physical beat period T for this ΔE.)"
                    )
                else:
                    physics_info_var.set(
                        "n₁ and n₂ have the same hydrogenic energy (degenerate levels), "
                        "so there is no time-dependent beating in |ψ|²."
                    )
            except Exception:
                physics_info_var.set("")

            animate_superposition(
                element,
                n1, l1, m1,
                n2, l2, m2,
                iso_level=iso_level,
                grid_size=40,
                speed_factor=speed,
                surface_mode=surface_mode,
            )
            iso_info_var.set(
                "Animating true QM superposition: ψ(t) = (ψ₁ + e^{-i τ} ψ₂)/√2 with τ ∈ [0, 2π].\n"
                "This is |ψ|² evolving in time, not a simple geometric morph. Iso level is shared with modes A/B."
            )
        except Exception as exc:
            messagebox.showerror("Animation Error", str(exc))

    # ------------------------------------------------------------------#
    # Buttons
    # ------------------------------------------------------------------#

    suggest_btn = ttk.Button(root, text="Suggest valence orbital", command=on_suggest)
    suggest_btn.grid(row=15, column=0, columnspan=2, pady=5)

    plot_btn = ttk.Button(root, text="Plot orbital", command=on_plot)
    plot_btn.grid(row=19, column=0, columnspan=1, pady=10, padx=5, sticky="e")

    export_btn = ttk.Button(root, text="Export STL (3D modes A/B)", command=on_export_stl)
    export_btn.grid(row=19, column=1, columnspan=1, pady=10, padx=5, sticky="w")

    anim_btn = ttk.Button(root, text="Animate superposition (real QM)", command=on_animate_superposition)
    anim_btn.grid(row=20, column=0, columnspan=2, pady=10)

    # Hook up events
    element_combo.bind("<<ComboboxSelected>>", lambda e: update_configuration_display())
    config_listbox.bind("<<ListboxSelect>>", on_listbox_select)
    preset_combo.bind("<<ComboboxSelected>>", on_preset_change)

    root.columnconfigure(1, weight=1)

    # Initialize config for the default element
    update_configuration_display()

    root.mainloop()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    launch_gui()
