"""
Jarvis-style dashboard: a central holographic display surrounded by
dashboard chrome (top bar, system panel, event log, bottom status bar,
grid, glow). The central display can show:
  - "demo": the original 4-ring generic hologram
  - "atom": a real Bohr-model atom — correct number of electron shells
    and electrons per shell for whatever element was requested
  - "solar_system": the sun + planets, reusing the same orbit engine
  - "shape": wireframe models (sphere, cube, torus, Eiffel Tower, DNA...)
  - "network": constellation of Aurora's own subsystems
  - "molecule": ball-and-stick molecule models (Lab Mode)
  - "graph": 2D math function plots, y = f(x) (Lab Mode)
  - "physics": simple animated physics sims — pendulum, projectile (Lab Mode)
  - "satellite": a body orbiting Earth (Lab Mode)

HOLOGRAM EFFECTS (v3): projector beam with rising particles, sweeping scan
band, chromatic-ghost + glitch flicker, materialize shockwave, electron
comet trails + wobbling nucleus, real sun/planet sizes + Saturn ring +
asteroid belt + planet name labels, network data packets and cross-links,
particle-core hero orb, readout panel, rotating HUD reticle, live voice waveform.

EDITABLE: point to select the next orbit/shell, pinch + move to reshape
it (vertical = radius, horizontal = spin speed).

FULLSCREEN: launches fullscreen by default. Press F11 to toggle back to
a windowed view, ESC to quit.
"""

import math
import os
import random
import time
import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, FULLSCREEN
from OpenGL.GL import *
from OpenGL.GLU import gluPerspective, gluProject, gluNewQuadric, gluSphere
from collections import deque
import threading

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

from jarvis_ui import earth_renderer

COLOR_LISTENING = (0.1, 1.0, 0.9)
COLOR_SPEAKING = (0.2, 1.0, 0.3)

THEMES = [
    (0.1, 0.6, 1.0),
    (0.8, 0.2, 1.0),
    (1.0, 0.55, 0.05),
    (1.0, 0.2, 0.4),
]

FLASH_COLORS = {
    "thumbs_up": (0.2, 1.0, 0.3),
    "thumbs_down": (1.0, 0.15, 0.15),
    "rock_sign": (0.8, 0.1, 1.0),
    "ok_sign": (0.2, 0.9, 1.0),
    "peace": (1.0, 1.0, 1.0),
    "throw": (1.0, 0.7, 0.1),
    "point": (1.0, 1.0, 1.0),
}

# Projector-beam particles: (angle, radial fraction, rise speed, phase)
_beam_rng = random.Random(11)
BEAM_PARTICLES = [
    (_beam_rng.uniform(0, 6.283), _beam_rng.uniform(0.15, 1.0),
     _beam_rng.uniform(0.08, 0.22), _beam_rng.random())
    for _ in range(45)
]

# Asteroid belt dots: (angle deg, radius, shade) — sits between Mars and Jupiter
_belt_rng = random.Random(23)
ASTEROIDS = [
    (_belt_rng.uniform(0, 360), _belt_rng.uniform(1.26, 1.40), _belt_rng.uniform(0.5, 1.0))
    for _ in range(80)
]

# Dim unrelated background stars for Astronomy Mode's constellation view —
# fixed seed so the same faint scatter appears every time, not new random
# noise each render.
_const_bg_rng = random.Random(99)
CONSTELLATION_BG_STARS = [
    (_const_bg_rng.uniform(-1.6, 1.6), _const_bg_rng.uniform(-1.6, 1.6), _const_bg_rng.uniform(0.3, 0.7))
    for _ in range(60)
]

def _sphere_dir(i, n):
    """i-th of n evenly spread unit vectors on a sphere (Fibonacci lattice)."""
    y = 1 - 2 * (i + 0.5) / n
    r = math.sqrt(max(0.0, 1 - y * y))
    th = math.pi * (3 - math.sqrt(5)) * i
    return math.cos(th) * r, y, math.sin(th) * r


def _build_core_arrays():
    """Static numpy data for the hero particle orb: a shell of points on a
    sphere plus dust that drifts outward. Built once, animated per frame."""
    rng = random.Random(5)
    n, m = 520, 160
    return {
        "dirs": np.array([_sphere_dir(i, n) for i in range(n)], dtype=np.float32),
        "shell": np.array([rng.choice((0.9, 1.0, 1.0, 1.1)) + rng.uniform(-0.04, 0.04) for _ in range(n)], dtype=np.float32),
        "phase": np.array([rng.uniform(0, 6.283) for _ in range(n)], dtype=np.float32),
        "speed": np.array([rng.uniform(0.8, 2.2) for _ in range(n)], dtype=np.float32),
        "ddirs": np.array([_sphere_dir(rng.randrange(1000), 1000) for _ in range(m)], dtype=np.float32),
        "dphase": np.array([rng.uniform(0, 1) for _ in range(m)], dtype=np.float32),
        "dspeed": np.array([rng.uniform(0.06, 0.16) for _ in range(m)], dtype=np.float32),
    }


CORE = _build_core_arrays()

HINTS = [
    'Try: "Aurora, show the Eiffel Tower"   F11 fullscreen   ESC quit',
    'Try: "Aurora, show me the solar system"   ESC quit',
    'Try: "Aurora, weather in Tokyo"   F11 fullscreen',
    'Try: "Aurora, set a timer for 5 minutes"',
    'Try: "Aurora, call mom on WhatsApp"',
    'Try: "Aurora, open Instagram on my phone"',
    'Try: "Aurora, lab mode" for molecules, graphs, physics sims',
    'Gesture: point to select an orbit, pinch to reshape it',
]

DEFAULT_ORBITS = [
    {"radius": 1.6, "tilt": 0, "speed": 35, "electrons": [0]},
    {"radius": 1.3, "tilt": 90, "speed": -50, "electrons": [60]},
    {"radius": 1.0, "tilt": 45, "speed": 70, "electrons": [120]},
    {"radius": 0.7, "tilt": -45, "speed": -90, "electrons": [200]},
]

# Full periodic table (atomic number, symbol, name). Electron shells are
# generated generically via fill_shells() below (simplified 2-8-8-18-18-32
# Bohr-model rule) rather than hand-written per element — accurate enough
# for a stylized hologram, and it means every one of the 118 elements
# works, not just a hand-picked subset.
PERIODIC_TABLE = [
    (1, "H", "hydrogen"), (2, "He", "helium"), (3, "Li", "lithium"),
    (4, "Be", "beryllium"), (5, "B", "boron"), (6, "C", "carbon"),
    (7, "N", "nitrogen"), (8, "O", "oxygen"), (9, "F", "fluorine"),
    (10, "Ne", "neon"), (11, "Na", "sodium"), (12, "Mg", "magnesium"),
    (13, "Al", "aluminum"), (14, "Si", "silicon"), (15, "P", "phosphorus"),
    (16, "S", "sulfur"), (17, "Cl", "chlorine"), (18, "Ar", "argon"),
    (19, "K", "potassium"), (20, "Ca", "calcium"), (21, "Sc", "scandium"),
    (22, "Ti", "titanium"), (23, "V", "vanadium"), (24, "Cr", "chromium"),
    (25, "Mn", "manganese"), (26, "Fe", "iron"), (27, "Co", "cobalt"),
    (28, "Ni", "nickel"), (29, "Cu", "copper"), (30, "Zn", "zinc"),
    (31, "Ga", "gallium"), (32, "Ge", "germanium"), (33, "As", "arsenic"),
    (34, "Se", "selenium"), (35, "Br", "bromine"), (36, "Kr", "krypton"),
    (37, "Rb", "rubidium"), (38, "Sr", "strontium"), (39, "Y", "yttrium"),
    (40, "Zr", "zirconium"), (41, "Nb", "niobium"), (42, "Mo", "molybdenum"),
    (43, "Tc", "technetium"), (44, "Ru", "ruthenium"), (45, "Rh", "rhodium"),
    (46, "Pd", "palladium"), (47, "Ag", "silver"), (48, "Cd", "cadmium"),
    (49, "In", "indium"), (50, "Sn", "tin"), (51, "Sb", "antimony"),
    (52, "Te", "tellurium"), (53, "I", "iodine"), (54, "Xe", "xenon"),
    (55, "Cs", "cesium"), (56, "Ba", "barium"), (57, "La", "lanthanum"),
    (58, "Ce", "cerium"), (59, "Pr", "praseodymium"), (60, "Nd", "neodymium"),
    (61, "Pm", "promethium"), (62, "Sm", "samarium"), (63, "Eu", "europium"),
    (64, "Gd", "gadolinium"), (65, "Tb", "terbium"), (66, "Dy", "dysprosium"),
    (67, "Ho", "holmium"), (68, "Er", "erbium"), (69, "Tm", "thulium"),
    (70, "Yb", "ytterbium"), (71, "Lu", "lutetium"), (72, "Hf", "hafnium"),
    (73, "Ta", "tantalum"), (74, "W", "tungsten"), (75, "Re", "rhenium"),
    (76, "Os", "osmium"), (77, "Ir", "iridium"), (78, "Pt", "platinum"),
    (79, "Au", "gold"), (80, "Hg", "mercury"), (81, "Tl", "thallium"),
    (82, "Pb", "lead"), (83, "Bi", "bismuth"), (84, "Po", "polonium"),
    (85, "At", "astatine"), (86, "Rn", "radon"), (87, "Fr", "francium"),
    (88, "Ra", "radium"), (89, "Ac", "actinium"), (90, "Th", "thorium"),
    (91, "Pa", "protactinium"), (92, "U", "uranium"), (93, "Np", "neptunium"),
    (94, "Pu", "plutonium"), (95, "Am", "americium"), (96, "Cm", "curium"),
    (97, "Bk", "berkelium"), (98, "Cf", "californium"), (99, "Es", "einsteinium"),
    (100, "Fm", "fermium"), (101, "Md", "mendelevium"), (102, "No", "nobelium"),
    (103, "Lr", "lawrencium"), (104, "Rf", "rutherfordium"), (105, "Db", "dubnium"),
    (106, "Sg", "seaborgium"), (107, "Bh", "bohrium"), (108, "Hs", "hassium"),
    (109, "Mt", "meitnerium"), (110, "Ds", "darmstadtium"), (111, "Rg", "roentgenium"),
    (112, "Cn", "copernicium"), (113, "Nh", "nihonium"), (114, "Fl", "flerovium"),
    (115, "Mc", "moscovium"), (116, "Lv", "livermorium"), (117, "Ts", "tennessine"),
    (118, "Og", "oganesson"),
]

ELEMENTS = {name: (symbol, atomic_number) for atomic_number, symbol, name in PERIODIC_TABLE}

# Precise most-common-isotope neutron counts for the elements people ask
# about most often; everything else falls back to an approximation (the
# real neutron:proton ratio drifts from ~1:1 for light elements toward
# ~1.5:1 for heavy ones — close enough for a stylized nucleus, and the
# nucleon-cluster render is capped/representative past ~40 particles
# anyway, so exact precision there wouldn't be visible even if hand-typed).
NEUTRONS = {
    "hydrogen": 0, "helium": 2, "lithium": 4, "beryllium": 5, "boron": 6,
    "carbon": 6, "nitrogen": 7, "oxygen": 8, "fluorine": 10, "neon": 10,
    "sodium": 12, "magnesium": 12, "aluminum": 14, "silicon": 14,
    "phosphorus": 16, "sulfur": 16, "chlorine": 18, "argon": 22,
    "potassium": 20, "calcium": 20, "iron": 30, "copper": 35, "gold": 118,
    "silver": 61, "lead": 125, "uranium": 146, "mercury": 121, "tin": 69,
    "platinum": 117, "titanium": 26, "zinc": 35, "nickel": 31, "tungsten": 110,
}


def _approx_neutrons(protons):
    if protons <= 20:
        return protons
    ratio = 1.0 + 0.5 * min(1.0, (protons - 20) / 80)
    return round(protons * ratio)


# Reverse lookup so a custom proton count that happens to match a real
# element can be labeled with its name/symbol.
ATOMIC_NUMBER_TO_ELEMENT = {
    atomic_number: (symbol, name) for atomic_number, symbol, name in PERIODIC_TABLE
}

# Simplified shell capacities (2-8-8-18-18-32 rule) used to build electron
# shells for ANY electron count, not just the known elements above — this
# is what lets custom/edited "elements" work.
SHELL_CAPACITIES = [2, 8, 8, 18, 18, 32]


def fill_shells(electron_count):
    shells = []
    remaining = max(0, electron_count)
    for cap in SHELL_CAPACITIES:
        if remaining <= 0:
            break
        take = min(cap, remaining)
        shells.append(take)
        remaining -= take
    if remaining > 0:
        shells.append(remaining)
    return shells

PLANETS = [
    ("Mercury", 0.55, 140), ("Venus", 0.75, 100), ("Earth", 0.95, 80),
    ("Mars", 1.15, 65), ("Jupiter", 1.5, 40), ("Saturn", 1.8, 30),
    ("Uranus", 2.05, -22), ("Neptune", 2.3, 18),
]

# Roughly true-to-life planet colors, so the solar system reads as eight
# distinct worlds instead of eight identically-tinted rings — previously
# every planet rendered in the same flat "sunlight" orange regardless of
# which one it was.
PLANET_COLORS = {
    "Mercury": (0.65, 0.62, 0.58), "Venus": (0.85, 0.75, 0.45),
    "Earth": (0.35, 0.6, 1.0), "Mars": (0.9, 0.4, 0.25),
    "Jupiter": (0.85, 0.65, 0.4), "Saturn": (0.85, 0.75, 0.55),
    "Uranus": (0.55, 0.85, 0.9), "Neptune": (0.3, 0.45, 0.95),
}

# Visual (not to-scale) planet sizes — gas giants read as bigger worlds.
PLANET_SIZES = {
    "Mercury": 0.045, "Venus": 0.07, "Earth": 0.075, "Mars": 0.055,
    "Jupiter": 0.14, "Saturn": 0.115, "Uranus": 0.09, "Neptune": 0.088,
}

# Cycled palette for exoplanets (real curated ones and procedurally
# generated ones alike) — no real color data exists for most of these,
# so a consistent varied palette at least keeps each planet visually
# distinct rather than one flat tint.
EXOPLANET_PALETTE = [
    (0.9, 0.5, 0.4), (0.4, 0.75, 0.9), (0.85, 0.8, 0.4), (0.6, 0.45, 0.95),
    (0.45, 0.9, 0.6), (0.95, 0.55, 0.75), (0.5, 0.6, 0.95), (0.85, 0.65, 0.35),
]

# Network/constellation view: Aurora's own subsystems as connected nodes,
# scattered organically (seeded random, not a perfect circle/sphere) so
# it reads as a real node-graph rather than a geometric primitive.
NETWORK_NODE_LABELS = [
    "Voice Engine", "Face Recognition", "Hand Gestures", "Weather System",
    "Atom Models", "Solar Systems", "Shape Library", "System Control",
    "Web Search", "Event Log",
]


def _build_network_nodes():
    rng = random.Random(42)  # fixed seed - same layout every run
    nodes = []
    for label in NETWORK_NODE_LABELS:
        theta = rng.uniform(0, 2 * math.pi)
        phi = rng.uniform(0.3, math.pi - 0.3)  # avoid poles for a less spherical, scattered look
        radius = rng.uniform(1.3, 2.6)
        x = radius * math.sin(phi) * math.cos(theta)
        y = radius * math.cos(phi)
        z = radius * math.sin(phi) * math.sin(theta)
        drift_phase = rng.uniform(0, 2 * math.pi)
        nodes.append({"label": label, "pos": (x, y, z), "drift_phase": drift_phase})
    return nodes


def _build_network_edges(nodes, neighbors=2):
    """Each node links to its nearest few neighbors — turns the hub-and-
    spoke star into a real node graph."""
    edges = set()
    for i, a in enumerate(nodes):
        dists = sorted((math.dist(a["pos"], b["pos"]), j) for j, b in enumerate(nodes) if j != i)
        for _, j in dists[:neighbors]:
            edges.add((min(i, j), max(i, j)))
    return sorted(edges)

# Curated real star systems with their actual (approximate) known planet
# counts/naming. Anything NOT in this list still works — see
# _generate_procedural_system — so "every star system" is handled either
# with real data (for well-known ones) or a consistent generated layout
# (for anything else, including made-up names).
STAR_SYSTEMS = {
    "trappist-1": [(f"TRAPPIST-1{c}", 0.5 + i * 0.28, 90 - i * 10) for i, c in enumerate("bcdefgh")],
    "kepler-90": [(f"Kepler-90{c}", 0.5 + i * 0.28, 100 - i * 10) for i, c in enumerate("bcdefghi")],
    "proxima centauri": [("Proxima b", 0.6, 70), ("Proxima c", 1.3, -30), ("Proxima d", 0.4, 130)],
    "alpha centauri": [("Alpha Centauri Bb", 0.6, 85)],
    "55 cancri": [(f"55 Cancri {c}", 0.5 + i * 0.3, 95 - i * 12) for i, c in enumerate("bcdef")],
    "gliese 581": [(f"Gliese 581{c}", 0.5 + i * 0.3, 90 - i * 10) for i, c in enumerate("bcde")],
    "upsilon andromedae": [(f"Upsilon Andromedae {c}", 0.5 + i * 0.32, 80 - i * 12) for i, c in enumerate("bcd")],
    "hd 10180": [(f"HD 10180 {c}", 0.5 + i * 0.26, 100 - i * 9) for i, c in enumerate("bcdefgh")],
}


def _generate_procedural_system(name):
    """Deterministic 'fake' star system for any name not in the curated
    list above — same name always generates the same layout, so it feels
    consistent rather than random each time."""
    seed = sum(ord(c) for c in name) if name else 42
    rng = random.Random(seed)
    count = rng.randint(2, 6)
    planets = []
    for i in range(count):
        radius = 0.5 + i * 0.32 + rng.uniform(-0.04, 0.04)
        speed = rng.uniform(20, 130) * rng.choice([1, -1])
        planets.append((f"{name.title()} {chr(ord('b') + i)}", radius, speed))
    return planets

# Real chemistry shell naming convention (K, L, M, N, O, P, Q for shells
# 1-7) — used for the atom display's shell composition readout.
SHELL_NAMES = ["K", "L", "M", "N", "O", "P", "Q"]

# Distinct color per electron shell so the atom reads as layered structure
# rather than flat same-colored rings.
SHELL_COLORS = [
    (0.3, 0.65, 1.0), (0.3, 1.0, 0.6), (1.0, 0.65, 0.25),
    (0.8, 0.35, 1.0), (1.0, 0.35, 0.5), (0.35, 1.0, 1.0), (1.0, 0.9, 0.3),
]

SHAPES = {"sphere", "cube", "torus", "pyramid", "cylinder", "eiffel tower", "skyscraper", "dna"}

# Alternate phrasings that map onto one of the models above — these are
# stylized representations, not architecturally distinct per building, so
# well-known skyscrapers all render as the generic skyscraper model with
# their own label, rather than needing bespoke geometry for each one.
SHAPE_ALIASES = {
    "eiffel": "eiffel tower",
    "tower eiffel": "eiffel tower",
    "burj khalifa": "skyscraper",
    "empire state building": "skyscraper",
    "empire state": "skyscraper",
    "building": "skyscraper",
    "tower block": "skyscraper",
    "world trade center": "skyscraper",
    "one world trade center": "skyscraper",
    "double helix": "dna",
    "helix": "dna",
    "dna strand": "dna",
    "dna helix": "dna",
}

# ---- Lab Mode: molecules -------------------------------------------------

# Roughly CPK-convention element colors/radii for ball-and-stick molecules.
ATOM_COLORS = {
    "H": (0.9, 0.9, 0.9), "C": (0.35, 0.35, 0.38), "O": (1.0, 0.2, 0.2),
    "N": (0.25, 0.35, 1.0), "S": (1.0, 0.85, 0.2), "Cl": (0.2, 0.9, 0.3),
    "P": (1.0, 0.55, 0.0),
}
ATOM_RADII = {
    "H": 0.09, "C": 0.14, "O": 0.13, "N": 0.13, "S": 0.16, "Cl": 0.16, "P": 0.15,
}

# Each molecule: atoms as (element, x, y, z) in a small local coordinate
# space, plus a bonds list of (index_i, index_j). Geometry is stylized
# (roughly right bond angles), not lab-precise.
MOLECULES = {
    "water": {
        "atoms": [("O", 0.0, 0.0, 0.0), ("H", 0.76, 0.59, 0.0), ("H", -0.76, 0.59, 0.0)],
        "bonds": [(0, 1), (0, 2)],
    },
    "methane": {
        "atoms": [("C", 0.0, 0.0, 0.0), ("H", 0.63, 0.63, 0.63), ("H", -0.63, -0.63, 0.63),
                  ("H", -0.63, 0.63, -0.63), ("H", 0.63, -0.63, -0.63)],
        "bonds": [(0, 1), (0, 2), (0, 3), (0, 4)],
    },
    "carbon dioxide": {
        "atoms": [("C", 0.0, 0.0, 0.0), ("O", 1.16, 0.0, 0.0), ("O", -1.16, 0.0, 0.0)],
        "bonds": [(0, 1), (0, 2)],
    },
    "ammonia": {
        "atoms": [("N", 0.0, 0.0, 0.0), ("H", 0.94, 0.35, 0.0),
                  ("H", -0.47, 0.35, 0.81), ("H", -0.47, 0.35, -0.81)],
        "bonds": [(0, 1), (0, 2), (0, 3)],
    },
    "oxygen": {"atoms": [("O", -0.6, 0.0, 0.0), ("O", 0.6, 0.0, 0.0)], "bonds": [(0, 1)]},
    "nitrogen": {"atoms": [("N", -0.55, 0.0, 0.0), ("N", 0.55, 0.0, 0.0)], "bonds": [(0, 1)]},
    "hydrogen gas": {"atoms": [("H", -0.37, 0.0, 0.0), ("H", 0.37, 0.0, 0.0)], "bonds": [(0, 1)]},
    "benzene": {
        "atoms": (
            [("C", 1.4 * math.cos(math.radians(i * 60)), 1.4 * math.sin(math.radians(i * 60)), 0.0)
             for i in range(6)] +
            [("H", 2.5 * math.cos(math.radians(i * 60)), 2.5 * math.sin(math.radians(i * 60)), 0.0)
             for i in range(6)]
        ),
        "bonds": [(i, (i + 1) % 6) for i in range(6)] + [(i, i + 6) for i in range(6)],
    },
}

MOLECULE_ALIASES = {
    "co2": "carbon dioxide", "h2o": "water", "ch4": "methane", "nh3": "ammonia",
    "o2": "oxygen", "n2": "nitrogen", "h2": "hydrogen gas", "c6h6": "benzene",
    "water molecule": "water", "methane molecule": "methane",
}

# ---- Astronomy Mode: constellations ---------------------------------------
# Stylized stick-figure star patterns, not astrometrically precise —
# recognizable shapes in a local 2D coordinate space (roughly -1..1),
# each star as (name, x, y, size) with size standing in for brightness
# (bigger = brighter), plus an edge list of index pairs for the classic
# connecting lines people learn the pattern by.
CONSTELLATIONS = {
    "orion": {
        "stars": [
            ("Betelgeuse", -0.55, 1.0, 0.12), ("Bellatrix", 0.55, 0.9, 0.10),
            ("Mintaka", -0.25, 0.05, 0.08), ("Alnilam", 0.0, -0.02, 0.09),
            ("Alnitak", 0.25, -0.08, 0.08), ("Saiph", -0.4, -1.05, 0.09),
            ("Rigel", 0.5, -1.1, 0.12),
        ],
        "edges": [(0, 1), (0, 2), (1, 4), (2, 3), (3, 4), (2, 5), (4, 6)],
    },
    "ursa major": {
        "stars": [
            ("Dubhe", -0.9, 0.8, 0.10), ("Merak", -0.9, 0.3, 0.09),
            ("Phecda", -0.4, 0.1, 0.08), ("Megrez", -0.3, 0.5, 0.07),
            ("Alioth", 0.2, 0.55, 0.09), ("Mizar", 0.6, 0.65, 0.09),
            ("Alkaid", 1.0, 0.85, 0.09),
        ],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5), (5, 6)],
    },
    "ursa minor": {
        "stars": [
            ("Polaris", -0.9, 0.9, 0.11), ("Yildun", -0.6, 0.6, 0.06),
            ("Epsilon UMi", -0.35, 0.35, 0.06), ("Zeta UMi", -0.05, 0.15, 0.07),
            ("Kochab", 0.5, 0.1, 0.09), ("Pherkad", 0.75, 0.3, 0.08),
        ],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 3)],
    },
    "cassiopeia": {
        "stars": [
            ("Segin", -1.0, 0.0, 0.08), ("Ruchbah", -0.5, 0.55, 0.08),
            ("Gamma Cas", 0.0, 0.0, 0.09), ("Schedar", 0.5, 0.55, 0.09),
            ("Caph", 1.0, 0.1, 0.08),
        ],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4)],
    },
    "leo": {
        "stars": [
            ("Regulus", -0.8, -0.6, 0.11), ("Algieba", -0.6, 0.2, 0.09),
            ("Adhafera", -0.3, 0.6, 0.07), ("Zosma", 0.3, 0.5, 0.08),
            ("Chertan", 0.4, 0.1, 0.07), ("Denebola", 0.9, -0.3, 0.09),
        ],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 0)],
    },
    "scorpius": {
        "stars": [
            ("Beta Sco", -1.0, 0.8, 0.08), ("Delta Sco", -0.6, 0.6, 0.08),
            ("Antares", -0.2, 0.3, 0.12), ("Tau Sco", 0.1, 0.0, 0.07),
            ("Epsilon Sco", 0.4, -0.3, 0.08), ("Mu Sco", 0.6, -0.6, 0.07),
            ("Zeta Sco", 0.7, -0.9, 0.07), ("Shaula", 0.5, -1.2, 0.09),
        ],
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)],
    },
    "cygnus": {
        "stars": [
            ("Deneb", 0.0, 1.0, 0.11), ("Sadr", 0.0, 0.2, 0.09),
            ("Albireo", 0.0, -1.0, 0.08), ("Gienah", -0.7, 0.4, 0.08),
            ("Delta Cygni", 0.7, 0.5, 0.08),
        ],
        "edges": [(0, 1), (1, 2), (3, 1), (1, 4)],
    },
    "gemini": {
        "stars": [
            ("Castor", -0.3, 1.0, 0.10), ("Pollux", 0.3, 1.0, 0.10),
            ("Wasat", -0.3, 0.0, 0.06), ("Alhena", 0.35, -0.1, 0.07),
            ("Castor Foot", -0.5, -1.0, 0.06), ("Pollux Foot", 0.5, -1.0, 0.06),
        ],
        "edges": [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)],
    },
    "crux": {
        "stars": [
            ("Gacrux", 0.0, 1.0, 0.10), ("Acrux", 0.0, -1.0, 0.11),
            ("Mimosa", -0.8, -0.25, 0.09), ("Delta Crucis", 0.8, 0.05, 0.08),
        ],
        "edges": [(0, 1), (2, 3)],
    },
}

CONSTELLATION_ALIASES = {
    "big dipper": "ursa major", "the big dipper": "ursa major", "plough": "ursa major",
    "the plough": "ursa major", "great bear": "ursa major",
    "little dipper": "ursa minor", "the little dipper": "ursa minor", "little bear": "ursa minor",
    "southern cross": "crux", "the southern cross": "crux",
    "northern cross": "cygnus", "the northern cross": "cygnus",
    "scorpio": "scorpius", "the scorpion": "scorpius",
    "the twins": "gemini", "the hunter": "orion", "the lion": "leo",
    "cassiopeia's chair": "cassiopeia",
}

# ---- Lab Mode: math graphs -------------------------------------------------
# Deliberately restricted eval environment (empty __builtins__, whitelist
# of math names only) for plotting "y = <expr>" from speech — not
# bulletproof sandboxing, but there's no untrusted network input here,
# only the local user's own spoken request.
GRAPH_SAFE_NAMES = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "sqrt": lambda v: math.sqrt(abs(v)),
    "abs": abs, "exp": math.exp,
    "log": lambda v: math.log(abs(v)) if v else 0.0,
    "pi": math.pi, "e": math.e,
}

# Stylized (not cartographically precise) US state layout, normalized 0..1
# so it can be scaled into any panel size. Good enough to be immediately
# recognizable as "a US map" with the right state glowing, which is the
# actual goal here rather than GIS-grade accuracy.
US_STATE_POSITIONS = {
    "washington": (0.10, 0.08), "oregon": (0.09, 0.20), "california": (0.08, 0.42),
    "nevada": (0.16, 0.35), "idaho": (0.20, 0.18), "montana": (0.28, 0.10),
    "wyoming": (0.28, 0.25), "utah": (0.22, 0.38), "colorado": (0.32, 0.38),
    "arizona": (0.20, 0.55), "new mexico": (0.30, 0.55),
    "north dakota": (0.38, 0.10), "south dakota": (0.38, 0.22), "nebraska": (0.38, 0.32),
    "kansas": (0.40, 0.42), "oklahoma": (0.42, 0.55), "texas": (0.40, 0.70),
    "minnesota": (0.48, 0.12), "iowa": (0.48, 0.28), "missouri": (0.48, 0.42),
    "arkansas": (0.48, 0.55), "louisiana": (0.48, 0.70),
    "wisconsin": (0.54, 0.18), "illinois": (0.55, 0.32), "michigan": (0.60, 0.20),
    "indiana": (0.58, 0.32), "ohio": (0.62, 0.30), "kentucky": (0.58, 0.42),
    "tennessee": (0.56, 0.48), "mississippi": (0.52, 0.62), "alabama": (0.56, 0.62),
    "florida": (0.66, 0.85), "georgia": (0.62, 0.62), "south carolina": (0.66, 0.58),
    "north carolina": (0.68, 0.52), "virginia": (0.70, 0.44), "west virginia": (0.66, 0.40),
    "maryland": (0.72, 0.42), "delaware": (0.75, 0.42), "pennsylvania": (0.70, 0.32),
    "new jersey": (0.75, 0.36), "new york": (0.72, 0.22), "connecticut": (0.78, 0.28),
    "rhode island": (0.80, 0.28), "massachusetts": (0.79, 0.24), "vermont": (0.76, 0.16),
    "new hampshire": (0.78, 0.16), "maine": (0.82, 0.08),
    "alaska": (0.04, 0.90), "hawaii": (0.14, 0.92),
    "district of columbia": (0.715, 0.435),
}

US_STATE_ABBREV = {
    "washington": "WA", "oregon": "OR", "california": "CA", "nevada": "NV",
    "idaho": "ID", "montana": "MT", "wyoming": "WY", "utah": "UT",
    "colorado": "CO", "arizona": "AZ", "new mexico": "NM", "north dakota": "ND",
    "south dakota": "SD", "nebraska": "NE", "kansas": "KS", "oklahoma": "OK",
    "texas": "TX", "minnesota": "MN", "iowa": "IA", "missouri": "MO",
    "arkansas": "AR", "louisiana": "LA", "wisconsin": "WI", "illinois": "IL",
    "michigan": "MI", "indiana": "IN", "ohio": "OH", "kentucky": "KY",
    "tennessee": "TN", "mississippi": "MS", "alabama": "AL", "florida": "FL",
    "georgia": "GA", "south carolina": "SC", "north carolina": "NC",
    "virginia": "VA", "west virginia": "WV", "maryland": "MD", "delaware": "DE",
    "pennsylvania": "PA", "new jersey": "NJ", "new york": "NY", "connecticut": "CT",
    "rhode island": "RI", "massachusetts": "MA", "vermont": "VT",
    "new hampshire": "NH", "maine": "ME", "alaska": "AK", "hawaii": "HI",
    "district of columbia": "DC",
}

MOLECULE_BOND_ORDER = {"carbon dioxide": 2, "oxygen": 2, "nitrogen": 3}

RADIUS_MIN, RADIUS_MAX = 0.35, 2.6
SPEED_MIN, SPEED_MAX = -180, 180


class Hologram:
    def __init__(self, fullscreen=True, windowed_size=(1200, 800)):
        pygame.init()
        if not pygame.mixer.get_init():
            pygame.mixer.init()  # init on the main thread — doing this from
                                  # the background voice thread caused
                                  # intermittent crashes
        self.windowed_size = windowed_size
        self.fullscreen = fullscreen
        self._set_display_mode(fullscreen)

        # Optional real background image instead of the procedural
        # starfield/nebula. Drop a "background.jpg" (or .jpeg/.png) into
        # the project root — next to main.py, not inside jarvis_ui/ —
        # and it's used automatically. Nothing to configure if you don't
        # add one; the procedural background is used as-is.
        self.background_texture = None
        self._load_background_image()

        font_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts")

        def _bundled(filename, size):
            path = os.path.join(font_dir, filename)
            if os.path.exists(path):
                try:
                    return pygame.font.Font(path, size)
                except Exception:
                    return None
            return None

        font_candidates = ["bahnschrift", "agencyfb", "eurostile", "consolas"]

        def _pick_font(size, bold=False):
            for name in font_candidates:
                try:
                    f = pygame.font.SysFont(name, size, bold=bold)
                    if f:
                        return f
                except Exception:
                    continue
            return None

        try:
            self.font = _bundled("Rajdhani-Medium.ttf", 18) or _pick_font(16)
            self.font_small = _bundled("Rajdhani-Regular.ttf", 15) or _pick_font(13)
            self.font_big = _bundled("Rajdhani-SemiBold.ttf", 26) or _pick_font(28, bold=True)
            self.font_huge = _bundled("Rajdhani-SemiBold.ttf", 52) or _pick_font(54, bold=True)
            self.font_wordmark = _bundled("Orbitron-Bold.ttf", 32) or self.font_big
        except Exception:
            self.font = self.font_big = self.font_small = self.font_huge = None
            self.font_wordmark = None

        # Twinkling starfield — same seed every run, so it's not distracting
        # random noise each frame, just a fixed field of stars that twinkle.
        _star_rng = random.Random(7)
        self.stars = [
            (_star_rng.random(), _star_rng.random(), _star_rng.uniform(0, 6.28), _star_rng.choice([1, 1, 1, 2]))
            for _ in range(90)
        ]

        self.rotation_x = 0.0
        self.rotation_y = 0.0
        self.roll = 0.0
        self.translate_x = 0.0
        self.translate_y = 0.0
        self.zoom = 1.0
        self.brightness = 1.0

        self.pulse_phase = 0.0
        self.sweep_phase = 0.0
        self.scanline_phase = 0.0
        self.elapsed = 0.0
        self._glitch = 0.0         # seconds of glitch flicker remaining
        self._glitch_timer = 5.0   # countdown to the next glitch

        self.flash_color = (1.0, 1.0, 1.0)
        self.flash_intensity = 0.0

        self.theme_index = 2  # amber — the orange 'energy core' look
        self._theme_prev_color = THEMES[2]
        self._theme_transition_start = -999.0  # already-complete, no transition on first frame
        self._theme_transition_duration = 0.6
        self.state = "idle"

        self.mode = "empty"
        self.mode_label = "STANDBY — SAY \"AURORA\""
        self.shape_name = "sphere"
        self.network_nodes = []
        self.network_edges = []
        self._network_label_positions = []  # (screen_x, screen_y, label, accent) computed each frame
        self._planet_label_positions = []   # (screen_x, screen_y, label, color) computed each frame
        self.orbits = []
        self.selected_index = None
        self.protons = 1
        self.neutrons = 0
        self.electron_count = 1
        self.shell_summary = ""
        self.current_element_z = 1
        self.current_star_index = 0

        # Lab Mode state: molecule ball-and-stick data, math graph sample
        # points + source expression, and simple physics sim state.
        self.molecule_data = None
        self.molecule_orders = []
        self.graph_points = []
        self.graph_expr = ""
        self.physics_type = None
        self.physics_state = {}

        # Astronomy Mode: constellation stick-figure data + the name for
        # labeling, and screen-projected star label positions computed
        # fresh each frame (same pattern as _planet_label_positions).
        self.constellation_data = None
        self.constellation_name = ""
        self._star_label_positions = []

        # Arduino/IoT Mode: latest telemetry dict + per-field sparkline
        # history, set from main.py's loop via update_telemetry(). Aurora
        # itself doesn't own the serial/wifi connection (that's
        # jarvis_ui.telemetry.TelemetryReader) — this is just the display.
        self.telemetry_label = ""
        self.telemetry_data = {}
        self.telemetry_history = {}
        self.telemetry_connected = False
        self.telemetry_last_update = 0.0

        self.hud_lines = []
        self.event_log = deque(maxlen=6)
        self._event_log_lock = threading.Lock()
        self.overlays = []          # callables(theme_color) drawn above the dashboard
        self.event_listeners = []   # callables(text) notified on every log_event
        self.key_handlers = {}      # pygame key -> callable(), added by optional features
        self.hidden_panels = ()     # adaptive interface hides "system" / "log" / "readout"
        self.quiet_alerts = False   # True while presenting: monitor alerts stay silent
        self._last_time = time.time()
        self._fps = 0.0
        self.should_quit = False

        # Materialize transition: whenever content changes, it grows in
        # from nothing rather than snapping instantly into place.
        self._materialize_start = 0.0
        self._materialize_duration = 0.45

        # Sparkline history for the system panel (CPU% over the last
        # ~20 seconds), sampled once per frame in update().
        self.cpu_history = deque([0.0] * 40, maxlen=40)

        self.docked = False       # True -> hologram shifts left, widget panel gets the right side
        self._dock_shift = 0.0    # smoothed offset, eases toward the docked/undocked target
        self.weather = None       # dict set by show_weather(), or None
        self.map_highlight = None # US state key, drawn instead of the weather icon when set
        self.info_card = None     # {"question": str, "answer": str} for general Q&A, or None

        if PSUTIL_AVAILABLE:
            psutil.cpu_percent(interval=None)  # first call always returns 0.0 — prime it now

        # The constellation/nebula view is the polished "hero" display,
        # so it's what greets you on launch instead of a bare breathing
        # circle — you shouldn't have to ask for it first.
        self.load_network()

    # ---- display mode / fullscreen -----------------------------------------

    def _set_display_mode(self, fullscreen):
        if fullscreen:
            info = pygame.display.Info()
            self.width, self.height = info.current_w, info.current_h
            flags = DOUBLEBUF | OPENGL | FULLSCREEN
        else:
            self.width, self.height = self.windowed_size
            flags = DOUBLEBUF | OPENGL

        try:
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
        except Exception:
            pass  # MSAA unsupported on this GPU/driver — fine, just less smooth

        try:
            pygame.display.set_mode((self.width, self.height), flags, vsync=1)
        except Exception:
            pygame.display.set_mode((self.width, self.height), flags)
        pygame.display.set_caption("AURORA")
        self._init_gl_state()

    def _init_gl_state(self):
        self._text_cache, self._gl_lists, self._compiling = {}, {}, False
        glClearColor(0.01, 0.02, 0.045, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LINE_SMOOTH)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        try:
            glEnable(GL_MULTISAMPLE)
        except Exception:
            pass

        try:
            glEnable(GL_FOG)
            glFogi(GL_FOG_MODE, GL_LINEAR)
            glFogfv(GL_FOG_COLOR, (0.01, 0.02, 0.045, 1.0))
            glFogf(GL_FOG_START, 4.0)
            glFogf(GL_FOG_END, 11.0)
            glHint(GL_FOG_HINT, GL_NICEST)
        except Exception:
            pass

        glViewport(0, 0, self.width, self.height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, (self.width / self.height), 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(0.0, 0.0, -6)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self._set_display_mode(self.fullscreen)
        self.background_texture = None          # GL textures die with the old context
        self._load_background_image()

    def process_events(self):
        """Pump pygame's event queue — MUST be called every frame, or
        Windows will mark the window 'Not Responding' even while it's
        rendering fine. Also handles F11 (toggle fullscreen), ESC/window
        close (quit)."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.should_quit = True
            elif event.type == pygame.KEYDOWN:
                if event.key in getattr(self, "key_handlers", {}):
                    self.key_handlers[event.key]()
                elif event.key == pygame.K_F11:
                    self.toggle_fullscreen()
                elif event.key == pygame.K_ESCAPE:
                    self.should_quit = True

    # ---- external control API -------------------------------------------

    def set_state(self, state):
        self.state = state

    def apply_zoom_delta(self, delta, sensitivity=4.0):
        self.zoom = max(0.4, min(3.0, self.zoom + delta * sensitivity))

    def apply_roll_delta(self, delta_deg, sensitivity=1.0):
        self.roll = (self.roll + delta_deg * sensitivity) % 360

    def apply_pan_delta(self, dx, dy, sensitivity=6.0):
        self.translate_x = max(-3.0, min(3.0, self.translate_x + dx * sensitivity))
        self.translate_y = max(-2.0, min(2.0, self.translate_y - dy * sensitivity))

    def trigger_flash(self, gesture_name, intensity=1.0):
        self.flash_color = FLASH_COLORS.get(gesture_name, (1.0, 1.0, 1.0))
        self.flash_intensity = intensity

    def _start_theme_transition(self):
        self._theme_prev_color = self._current_theme_color()
        self._theme_transition_start = self.elapsed

    def cycle_theme(self, direction=1):
        self._start_theme_transition()
        self.theme_index = (self.theme_index + direction) % len(THEMES)

    def set_theme_index(self, index):
        self._start_theme_transition()
        self.theme_index = index % len(THEMES)

    def _current_theme_color(self):
        """Eased blend from whatever the theme was before the last
        change toward the new one, instead of an instant color snap."""
        target = THEMES[self.theme_index]
        t = min(1.0, (self.elapsed - self._theme_transition_start) / self._theme_transition_duration)
        if t >= 1.0:
            return target
        ease = 1 - (1 - t) ** 3
        return tuple(self._theme_prev_color[i] + (target[i] - self._theme_prev_color[i]) * ease for i in range(3))

    def adjust_brightness(self, delta):
        self.brightness = max(0.4, min(1.8, self.brightness + delta))

    def set_hud_lines(self, lines):
        self.hud_lines = lines

    def log_event(self, text):
        with self._event_log_lock:
            self.event_log.appendleft(f"{time.strftime('%H:%M:%S')}  {text}")
        for fn in self.event_listeners:
            try:
                fn(text)
            except Exception:
                pass

    # ---- docking (make room for a side widget) -----------------------------

    def dock_left(self):
        self.docked = True

    def undock(self):
        self.docked = False

    def show_weather(self, data):
        """data: dict with keys location, temp_c, condition, description,
        humidity, wind_kph, updated_at, and optionally 'state' (a US state
        name key into US_STATE_POSITIONS) to show a map instead of the
        generic weather icon. Automatically docks the hologram left."""
        self.weather = data
        state = data.get("state")
        self.map_highlight = state if state in US_STATE_POSITIONS else None
        self.dock_left()
        self._trigger_materialize()

    def hide_weather(self):
        self.weather = None
        self.map_highlight = None
        self.undock()

    def show_info_card(self, question, answer):
        """General Q&A gets a visual readout too, not just speech —
        this is the fallback for anything that doesn't match one of the
        specialized displays (atom, shape, weather, etc.)."""
        self.hide_weather()
        self.mode = "info"
        self.mode_label = "RESPONSE"
        self.info_card = {"question": question, "answer": answer}
        self.orbits = []
        self.selected_index = None
        self._trigger_materialize()

    def hide_info_card(self):
        self.info_card = None

    def _trigger_materialize(self):
        self._materialize_start = self.elapsed

    # ---- content: atom / solar system / demo ------------------------------

    def load_atom(self, element_query):
        """Rebuild the display as a Bohr-model atom for the requested
        element. Returns (symbol, name) on success, or None if the
        element wasn't recognized."""
        key = element_query.strip().lower()
        match = ELEMENTS.get(key)
        if not match:
            for name, (symbol, atomic_number) in ELEMENTS.items():
                if symbol.lower() == key:
                    match = (symbol, atomic_number)
                    key = name
                    break
        if not match:
            return None

        symbol, atomic_number = match
        self.hide_weather()
        self.protons = atomic_number
        self.neutrons = NEUTRONS.get(key, _approx_neutrons(atomic_number))
        self.electron_count = atomic_number
        self.current_element_z = atomic_number
        self._rebuild_atom_orbits()
        self.mode = "atom"
        self.mode_label = f"{key.upper()} ({symbol}) — {self.protons}p {self.neutrons}n {self.electron_count}e"
        self._trigger_materialize()
        return symbol, key

    def next_element(self):
        self.current_element_z = self.current_element_z % 118 + 1
        symbol, name = ATOMIC_NUMBER_TO_ELEMENT[self.current_element_z]
        self.load_atom(name)
        return symbol, name, self.current_element_z

    def previous_element(self):
        self.current_element_z = (self.current_element_z - 2) % 118 + 1
        symbol, name = ATOMIC_NUMBER_TO_ELEMENT[self.current_element_z]
        self.load_atom(name)
        return symbol, name, self.current_element_z

    # ---- particle editing: build custom elements ---------------------------

    def _rebuild_atom_orbits(self):
        shells = fill_shells(self.electron_count)
        new_orbits = []
        base_radius = 0.55
        for i, count in enumerate(shells):
            radius = base_radius + i * 0.45
            tilt = (i * 35) % 180 - 60
            speed = (50 - i * 12) * (1 if i % 2 == 0 else -1)
            phases = [j * (360 / count) for j in range(count)] if count else []
            new_orbits.append({"radius": radius, "tilt": tilt, "speed": speed, "electrons": phases, "shell": i})
        self.orbits = new_orbits
        self.selected_index = None

        shell_parts = [f"{SHELL_NAMES[i] if i < len(SHELL_NAMES) else i+1}:{c}e" for i, c in enumerate(shells)]
        self.shell_summary = "  ".join(shell_parts)

    def _update_custom_label(self):
        known = ATOMIC_NUMBER_TO_ELEMENT.get(self.protons)
        if known:
            symbol, name = known
            base = f"{name.upper()} ({symbol})"
        else:
            base = "CUSTOM ELEMENT"
        charge = self.protons - self.electron_count
        charge_str = f"  charge {charge:+d}" if charge != 0 else ""
        self.mode_label = f"{base} — {self.protons}p {self.neutrons}n {self.electron_count}e{charge_str}"

    def _ensure_atom_mode(self):
        if self.mode != "atom":
            self.mode = "atom"
            self._rebuild_atom_orbits()

    def add_protons(self, n=1):
        """Adding/removing protons changes the element itself, and keeps
        the atom neutral by default (electrons follow along)."""
        self._ensure_atom_mode()
        self.protons = max(1, self.protons + n)
        self.electron_count = max(0, self.electron_count + n)
        self._rebuild_atom_orbits()
        self._update_custom_label()

    def add_neutrons(self, n=1):
        """Neutrons don't affect electron shells — just the isotope."""
        self._ensure_atom_mode()
        self.neutrons = max(0, self.neutrons + n)
        self._update_custom_label()

    def add_electrons(self, n=1):
        """Electrons alone (protons unchanged) creates an ion."""
        self._ensure_atom_mode()
        self.electron_count = max(0, self.electron_count + n)
        self._rebuild_atom_orbits()
        self._update_custom_label()

    def load_solar_system(self):
        self.hide_weather()
        new_orbits = []
        for name, radius, speed in PLANETS:
            new_orbits.append({
                "radius": radius, "tilt": 2, "speed": speed, "electrons": [0],
                "label": name, "color": PLANET_COLORS.get(name, (1.0, 0.8, 0.5)),
                "size": PLANET_SIZES.get(name, 0.07),
            })
        self.orbits = new_orbits
        self.selected_index = None
        self.mode = "solar_system"
        self.mode_label = "SOLAR SYSTEM"
        self._trigger_materialize()

    def load_star_system(self, name):
        """Any star system, real or not: curated real data for well-known
        ones (TRAPPIST-1, Kepler-90, etc.), a consistent generated layout
        for anything else. Reuses the solar-system rendering style."""
        self.hide_weather()
        key = name.strip().lower()
        if key in STAR_SYSTEMS:
            planets = STAR_SYSTEMS[key]
            label = key.title()
            generated = False
        else:
            planets = _generate_procedural_system(key)
            label = key.title() if key else "Unknown"
            generated = True

        key_list = list(STAR_SYSTEMS.keys())
        if key in STAR_SYSTEMS:
            self.current_star_index = key_list.index(key)

        new_orbits = []
        for i, (pname, radius, speed) in enumerate(planets):
            new_orbits.append({
                "radius": radius, "tilt": 2, "speed": speed, "electrons": [0], "label": pname,
                "color": EXOPLANET_PALETTE[i % len(EXOPLANET_PALETTE)],
                "size": 0.055 + 0.018 * (i % 4),
            })
        self.orbits = new_orbits
        self.selected_index = None
        self.mode = "solar_system"
        self.mode_label = f"{label.upper()} SYSTEM" + (" (est.)" if generated else "")
        self._trigger_materialize()
        return label, len(planets), generated

    def next_star_system(self):
        keys = list(STAR_SYSTEMS.keys())
        self.current_star_index = (self.current_star_index + 1) % len(keys)
        return self.load_star_system(keys[self.current_star_index])

    def previous_star_system(self):
        keys = list(STAR_SYSTEMS.keys())
        self.current_star_index = (self.current_star_index - 1) % len(keys)
        return self.load_star_system(keys[self.current_star_index])

    def load_demo(self):
        self.hide_weather()
        self.orbits = [dict(o) for o in DEFAULT_ORBITS]
        self.selected_index = None
        self.mode = "demo"
        self.mode_label = "DEMO DISPLAY"
        self._trigger_materialize()

    def load_network(self):
        """Constellation/node-graph view — Aurora's own subsystems shown
        as connected glowing nodes scattered in 3D space, each with a
        real screen-projected text label."""
        self.hide_weather()
        self.network_nodes = _build_network_nodes()
        self.network_edges = _build_network_edges(self.network_nodes)
        self.orbits = []
        self.selected_index = None
        self.mode = "network"
        self.mode_label = "SYSTEM NETWORK"
        self._trigger_materialize()

    def load_shape(self, shape_name):
        """Switch to a generic wireframe primitive (sphere, cube, torus,
        pyramid, cylinder) instead of the orbit/atom display."""
        if shape_name not in SHAPES:
            return False
        self.hide_weather()
        self.mode = "shape"
        self.shape_name = shape_name
        self.mode_label = f"{shape_name.upper()} MODEL"
        self.selected_index = None
        self._trigger_materialize()
        return True

    # ---- Lab Mode: molecules ------------------------------------------------

    def load_molecule(self, name):
        """Ball-and-stick molecule model. Returns True on success, False
        if the molecule name isn't in MOLECULES."""
        key = name.strip().lower()
        data = MOLECULES.get(key)
        if not data:
            return False
        self.hide_weather()
        self.molecule_data = data
        self.molecule_orders = ([2 if i % 2 == 0 else 1 for i in range(6)] + [1] * 6 if key == "benzene"
                                else [MOLECULE_BOND_ORDER.get(key, 1)] * len(data["bonds"]))
        self.orbits = []
        self.selected_index = None
        self.mode = "molecule"
        self.mode_label = f"{key.upper()} MOLECULE"
        self._trigger_materialize()
        return True

    # ---- Lab Mode: math graphs -----------------------------------------------

    def _eval_graph_expr(self, expr, x):
        env = dict(GRAPH_SAFE_NAMES)
        env["x"] = x
        try:
            return eval(expr, {"__builtins__": {}}, env)
        except Exception:
            return None

    def load_math_graph(self, expr):
        """Samples y = f(x) for x in [-6, 6] and stores plot points.
        Returns True on success, False if the expression never produced
        a usable numeric value."""
        clean_expr = expr.replace("^", "**").strip()
        if not clean_expr:
            return False
        points = []
        samples = 161
        for i in range(samples):
            x = -6.0 + i * (12.0 / (samples - 1))
            y = self._eval_graph_expr(clean_expr, x)
            if not isinstance(y, (int, float)) or isinstance(y, bool):
                continue
            if math.isnan(y) or math.isinf(y):
                continue
            points.append((x * 0.3, max(-3.0, min(3.0, y * 0.3)), 0.0))
        if len(points) < 2:
            return False
        self.hide_weather()
        self.graph_points = points
        self.graph_expr = clean_expr
        self.orbits = []
        self.selected_index = None
        self.mode = "graph"
        self.mode_label = f"GRAPH: y = {clean_expr}"
        self._trigger_materialize()
        return True

    # ---- Lab Mode: physics simulations ---------------------------------------

    def load_physics_sim(self, kind):
        """kind: 'pendulum' or 'projectile'."""
        self.hide_weather()
        self.orbits = []
        self.selected_index = None
        self.mode = "physics"
        self.physics_type = kind
        if kind == "pendulum":
            self.physics_state = {"theta": math.radians(65), "omega": 0.0, "length": 1.5, "trail": []}
            self.mode_label = "PHYSICS SIM: PENDULUM"
        elif kind == "projectile":
            self.physics_state = {"x": -2.2, "y": 0.0, "vx": 2.4, "vy": 3.2, "trail": []}
            self.mode_label = "PHYSICS SIM: PROJECTILE"
        else:
            self.physics_state = {}
            self.mode_label = "PHYSICS SIM"
        self._trigger_materialize()

    def _step_physics(self, dt):
        st = self.physics_state
        if self.physics_type == "pendulum" and st:
            g, length = 9.8, st["length"]
            alpha = -(g / length) * math.sin(st["theta"]) - 0.15 * st["omega"]
            st["omega"] += alpha * dt
            st["theta"] += st["omega"] * dt
            bob = (length * math.sin(st["theta"]), 1.6 - length * math.cos(st["theta"]), 0.0)
            st["trail"].append(bob)
            if len(st["trail"]) > 60:
                st["trail"].pop(0)
        elif self.physics_type == "projectile" and st:
            gravity = 4.0
            st["x"] += st["vx"] * dt
            st["y"] += st["vy"] * dt
            st["vy"] -= gravity * dt
            st["trail"].append((st["x"], st["y"], 0.0))
            if len(st["trail"]) > 220:
                st["trail"].pop(0)
            if st["y"] < -1.6 or abs(st["x"]) > 3.5:
                st["x"], st["y"] = -2.2, 0.0
                st["vx"] = random.uniform(2.0, 3.0)
                st["vy"] = random.uniform(2.6, 3.8)
                st["trail"] = []

    # ---- Lab Mode: satellites -------------------------------------------------

    def load_satellite(self, name="ISS"):
        """A small body orbiting an Earth-like core. Reuses the generic
        orbit engine (same one used for the solar system)."""
        self.hide_weather()
        self.orbits = [{
            "radius": 1.3, "tilt": 8, "speed": 90, "electrons": [0],
            "label": name, "color": (0.85, 0.85, 0.92), "size": 0.045,
        }]
        self.selected_index = None
        self.mode = "satellite"
        self.mode_label = f"{name.upper()} — EARTH ORBIT"
        self._trigger_materialize()

    # ---- Astronomy Mode: constellations ---------------------------------------

    def load_constellation(self, name):
        """Star-map view of a named constellation. Returns True on
        success, False if the name isn't in CONSTELLATIONS."""
        key = name.strip().lower()
        data = CONSTELLATIONS.get(key)
        if not data:
            return False
        self.hide_weather()
        self.constellation_data = data
        self.constellation_name = key
        self.orbits = []
        self.selected_index = None
        self.mode = "constellation"
        self.mode_label = f"{key.upper()} — STAR MAP"
        self._trigger_materialize()
        return True

    # ---- Arduino/IoT Mode: telemetry -------------------------------------------

    def show_telemetry(self, label):
        """Switches to the telemetry dashboard for a device labeled
        `label` (e.g. "Mars station"). Actual data arrives via repeated
        calls to update_telemetry() from main.py's loop."""
        self.hide_weather()
        self.mode = "telemetry"
        self.telemetry_label = label
        self.mode_label = f"{label.upper()} TELEMETRY"
        self.telemetry_data = {}
        self.telemetry_history = {}
        self.telemetry_connected = False
        self.telemetry_last_update = 0.0
        self.orbits = []
        self.selected_index = None
        self._trigger_materialize()

    def hide_telemetry(self):
        if self.mode == "telemetry":
            self.mode = "empty"
            self.mode_label = 'STANDBY — SAY "AURORA"'

    def update_telemetry(self, data, connected):
        """Called every frame with the reader's latest dict — a no-op
        unless telemetry is actually on screen. Numeric fields feed a
        capped rolling history for the little sparklines."""
        if self.mode != "telemetry":
            return
        self.telemetry_connected = connected
        if connected and isinstance(data, dict) and data:
            self.telemetry_data = data
            self.telemetry_last_update = time.time()
            for key, value in data.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    hist = self.telemetry_history.setdefault(key, deque(maxlen=40))
                    hist.append(value)

    # ---- orbit editing -----------------------------------------------------

    def select_orbit(self, index):
        """Select a specific orbit/shell by 0-based index. Returns True on
        success, False if the index is out of range."""
        if 0 <= index < len(self.orbits):
            self.selected_index = index
            return True
        return False

    def deselect_orbit(self):
        self.selected_index = None

    def select_next_orbit(self):
        if self.selected_index is None:
            self.selected_index = 0
        else:
            self.selected_index += 1
            if self.selected_index >= len(self.orbits):
                self.selected_index = None

    def edit_selected_orbit(self, pitch_norm, yaw_norm, dt, rate=2.0):
        if self.selected_index is None or self.selected_index >= len(self.orbits):
            return
        orbit = self.orbits[self.selected_index]
        orbit["radius"] = max(RADIUS_MIN, min(RADIUS_MAX, orbit["radius"] - pitch_norm * rate * dt * 2.0))
        orbit["speed"] = max(SPEED_MIN, min(SPEED_MAX, orbit["speed"] + yaw_norm * rate * dt * 60.0))

    def reset_orbits(self):
        self.load_demo()

    # ---- per-frame update --------------------------------------------------

    def update(self, yaw_norm, pitch_norm, pinch_amount, target_dt=1 / 60):
        target_y = yaw_norm * 90
        target_x = pitch_norm * 60
        if yaw_norm == 0 and pitch_norm == 0 and not pinch_amount:   # no hand: slow idle sway
            target_y = 14 * math.sin(self.elapsed * 0.35)
            target_x = 6 * math.sin(self.elapsed * 0.27)
        self.rotation_y += (target_y - self.rotation_y) * 0.15
        self.rotation_x += (target_x - self.rotation_x) * 0.15

        self.pulse_phase += target_dt * (4 + pinch_amount * 6)
        self.sweep_phase += target_dt * 60
        self.scanline_phase += target_dt * 40
        self.elapsed += target_dt

        # occasional short glitch flicker — makes it feel like a projection
        self._glitch_timer -= target_dt
        if self._glitch_timer <= 0:
            self._glitch = 0.12
            self._glitch_timer = random.uniform(4.0, 9.0)
        elif self._glitch > 0:
            self._glitch = max(0.0, self._glitch - target_dt)

        dock_target = -2.4 if self.docked else 0.0
        self._dock_shift += (dock_target - self._dock_shift) * 0.08

        for orbit in self.orbits:
            delta = orbit["speed"] * target_dt
            orbit["electrons"] = [(p + delta) % 360 for p in orbit["electrons"]]

        if self.mode == "physics":
            self._step_physics(target_dt)

        if self.flash_intensity > 0:
            self.flash_intensity = max(0.0, self.flash_intensity - target_dt * 2.0)

        now = time.time()
        frame_dt = now - self._last_time
        self._last_time = now
        if frame_dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / frame_dt)

    # ---- 3D drawing helpers --------------------------------------------------

    def _cached_list(self, key, build):
        """Compile build() into a GL display list once; return its id."""
        lid = self._gl_lists.get(key)
        if lid is None:
            lid = glGenLists(1)
            glNewList(lid, GL_COMPILE)
            self._compiling = True
            try:
                build()
            finally:
                self._compiling = False
                glEndList()
            self._gl_lists[key] = lid
        return lid

    def _draw_ring(self, radius, segments=64):
        def build():
            glBegin(GL_LINE_LOOP)
            for i in range(segments):
                theta = 2.0 * math.pi * i / segments
                glVertex3f(math.cos(theta), math.sin(theta), 0.0)
            glEnd()
        if self._compiling:                      # nested inside another display list: draw directly
            glPushMatrix(); glScalef(radius, radius, 1.0); build(); glPopMatrix()
            return
        glPushMatrix()
        glScalef(radius, radius, 1.0)
        glCallList(self._cached_list(("ring", segments), build))
        glPopMatrix()

    def _draw_ring_xz(self, radius, segments=64):
        """Horizontal ring (lies flat in the XZ plane)."""
        glBegin(GL_LINE_LOOP)
        for i in range(segments):
            theta = 2.0 * math.pi * i / segments
            glVertex3f(radius * math.cos(theta), 0.0, radius * math.sin(theta))
        glEnd()

    def _draw_wireframe_sphere(self, radius, lat_count=5, lon_count=6, segments=48):
        # Latitude rings: horizontal circles at different heights
        for i in range(1, lat_count + 1):
            phi = math.radians(-75 + i * (150 / (lat_count + 1)))
            y = radius * math.sin(phi)
            r = radius * math.cos(phi)
            glPushMatrix()
            glTranslatef(0, y, 0)
            self._draw_ring(r, segments)
            glPopMatrix()
        # Longitude great circles: vertical circles through the poles,
        # rotated around Y at even intervals
        for i in range(lon_count):
            azimuth = 180.0 * i / lon_count
            glPushMatrix()
            glRotatef(azimuth, 0, 1, 0)
            glBegin(GL_LINE_LOOP)
            for j in range(segments):
                theta = 2.0 * math.pi * j / segments
                glVertex3f(radius * math.cos(theta), radius * math.sin(theta), 0.0)
            glEnd()
            glPopMatrix()

    def _draw_wireframe_cube(self, size):
        s = size
        verts = [
            (-s, -s, -s), (s, -s, -s), (s, s, -s), (-s, s, -s),
            (-s, -s, s), (s, -s, s), (s, s, s), (-s, s, s),
        ]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)]
        glBegin(GL_LINES)
        for a, b in edges:
            glVertex3f(*verts[a]); glVertex3f(*verts[b])
        glEnd()

    def _draw_wireframe_torus(self, major_r, minor_r, major_segments=16, minor_segments=12):
        for i in range(major_segments):
            theta = 2.0 * math.pi * i / major_segments
            cx, cz = major_r * math.cos(theta), major_r * math.sin(theta)
            glPushMatrix()
            glTranslatef(cx, 0, cz)
            glRotatef(math.degrees(theta) + 90, 0, 1, 0)
            glBegin(GL_LINE_LOOP)
            for j in range(minor_segments):
                phi = 2.0 * math.pi * j / minor_segments
                glVertex3f(minor_r * math.cos(phi), minor_r * math.sin(phi), 0.0)
            glEnd()
            glPopMatrix()

    def _draw_wireframe_pyramid(self, size):
        apex = (0, size, 0)
        base = [(-size, -size, -size), (size, -size, -size),
                 (size, -size, size), (-size, -size, size)]
        glBegin(GL_LINE_LOOP)
        for v in base:
            glVertex3f(*v)
        glEnd()
        glBegin(GL_LINES)
        for v in base:
            glVertex3f(*apex); glVertex3f(*v)
        glEnd()

    def _draw_wireframe_cylinder(self, radius, height, segments=32):
        glPushMatrix()
        glTranslatef(0, height / 2, 0)
        self._draw_ring(radius, segments)
        glPopMatrix()
        glPushMatrix()
        glTranslatef(0, -height / 2, 0)
        self._draw_ring(radius, segments)
        glPopMatrix()
        glBegin(GL_LINES)
        for i in range(8):
            theta = 2.0 * math.pi * i / 8
            x, z = radius * math.cos(theta), radius * math.sin(theta)
            glVertex3f(x, height / 2, z)
            glVertex3f(x, -height / 2, z)
        glEnd()

    def _draw_eiffel_tower(self, size=1.4):
        """Tapering 4-legged lattice tower with platforms and diagonal
        bracing at each stage, narrowing to a spike — a stylized, not
        architecturally exact, Eiffel Tower silhouette."""
        levels = [
            (size * 0.9, 0.0), (size * 0.45, size * 0.9),
            (size * 0.18, size * 1.5), (0.0, size * 2.0),
        ]

        def corners(half_w, y):
            return [(half_w, y, half_w), (half_w, y, -half_w),
                    (-half_w, y, -half_w), (-half_w, y, half_w)]

        for i in range(len(levels) - 1):
            w0, y0 = levels[i]
            w1, y1 = levels[i + 1]
            c0, c1 = corners(w0, y0), corners(w1, y1)

            glBegin(GL_LINES)
            for j in range(4):
                glVertex3f(*c0[j]); glVertex3f(*c1[j])
                glVertex3f(*c0[j]); glVertex3f(*c1[(j + 1) % 4])  # diagonal bracing
            glEnd()

            if w1 > 0.001:
                glBegin(GL_LINE_LOOP)
                for c in c1:
                    glVertex3f(*c)
                glEnd()

        glBegin(GL_LINES)
        glVertex3f(0, size * 2.0, 0)
        glVertex3f(0, size * 2.35, 0)
        glEnd()

    def _draw_skyscraper(self, size=1.4):
        """Tall rectangular tower with floor lines, a setback top section,
        and a spire — a stylized generic skyscraper silhouette."""
        hw = size * 0.42
        height = size * 2.2
        body_top = height * 0.8

        bottom = [(hw, 0, hw), (hw, 0, -hw), (-hw, 0, -hw), (-hw, 0, hw)]
        top = [(hw, body_top, hw), (hw, body_top, -hw), (-hw, body_top, -hw), (-hw, body_top, hw)]

        glBegin(GL_LINES)
        for j in range(4):
            glVertex3f(*bottom[j]); glVertex3f(*top[j])
        glEnd()
        for verts in (bottom, top):
            glBegin(GL_LINE_LOOP)
            for v in verts:
                glVertex3f(*v)
            glEnd()

        floors = 8
        for f in range(1, floors):
            fy = body_top * f / floors
            glBegin(GL_LINE_LOOP)
            glVertex3f(hw, fy, hw); glVertex3f(hw, fy, -hw)
            glVertex3f(-hw, fy, -hw); glVertex3f(-hw, fy, hw)
            glEnd()

        top2_hw = hw * 0.55
        top2 = [(top2_hw, height, top2_hw), (top2_hw, height, -top2_hw),
                (-top2_hw, height, -top2_hw), (-top2_hw, height, top2_hw)]
        glBegin(GL_LINES)
        for j in range(4):
            glVertex3f(*top[j]); glVertex3f(*top2[j])
        glEnd()
        glBegin(GL_LINE_LOOP)
        for v in top2:
            glVertex3f(*v)
        glEnd()

        glBegin(GL_LINES)
        glVertex3f(0, height, 0)
        glVertex3f(0, height * 1.15, 0)
        glEnd()

    def _draw_dna_helix(self, height=2.4, radius=0.5, turns=3, rungs=22):
        """Two intertwined helical strands with connecting rungs — a
        stylized double-helix, not a biologically accurate base-pair
        model, but immediately recognizable as DNA."""
        segments_per_turn = 20
        total_segments = int(turns * segments_per_turn)
        strand1, strand2 = [], []

        for i in range(total_segments + 1):
            frac = i / total_segments
            y = -height / 2 + frac * height
            angle = frac * turns * 2 * math.pi
            strand1.append((radius * math.cos(angle), y, radius * math.sin(angle)))
            strand2.append((radius * math.cos(angle + math.pi), y, radius * math.sin(angle + math.pi)))

        for strand in (strand1, strand2):
            glBegin(GL_LINE_STRIP)
            for p in strand:
                glVertex3f(*p)
            glEnd()

        step = max(1, total_segments // rungs)
        glBegin(GL_LINES)
        for i in range(0, total_segments + 1, step):
            glVertex3f(*strand1[i])
            glVertex3f(*strand2[i])
        glEnd()

    def _draw_shape(self, name):
        glCallList(self._cached_list(("shape", name), lambda: self._draw_shape_immediate(name)))

    def _draw_shape_immediate(self, name):
        if name == "sphere":
            self._draw_wireframe_sphere(1.5)
        elif name == "cube":
            self._draw_wireframe_cube(1.1)
        elif name == "torus":
            self._draw_wireframe_torus(1.2, 0.5)
        elif name == "pyramid":
            self._draw_wireframe_pyramid(1.3)
        elif name == "cylinder":
            self._draw_wireframe_cylinder(1.0, 2.0)
        elif name == "eiffel tower":
            self._draw_eiffel_tower()
        elif name == "skyscraper":
            self._draw_skyscraper()
        elif name == "dna":
            self._draw_dna_helix()

    def _draw_shape_layers(self, color, brightness):
        """Holographic wireframe: red/blue chromatic ghosts + soft additive
        bloom underneath, then the crisp main outline on top."""
        r, g, b = color[0] * brightness, color[1] * brightness, color[2] * brightness
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)

        off = 0.014 + 0.006 * math.sin(self.elapsed * 2.0)
        for dx, (cr, cg, cb) in ((-off, (1.0, 0.25, 0.35)), (off, (0.25, 0.45, 1.0))):
            glPushMatrix()
            glTranslatef(dx, 0, 0)
            glLineWidth(1.6)
            glColor4f(cr, cg, cb, 0.18)
            self._draw_shape(self.shape_name)
            glPopMatrix()

        for i in (3, 2):
            glLineWidth(i * 2.2)
            glColor4f(r, g, b, 0.10 / i)
            self._draw_shape(self.shape_name)

        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(2.0)
        glColor4f(r, g, b, 0.95)
        self._draw_shape(self.shape_name)

    # ---- Lab Mode drawing -----------------------------------------------------

    def _draw_molecule(self, brightness):
        data = self.molecule_data
        if not data:
            return
        atoms, bonds = data["atoms"], data["bonds"]

        orders = getattr(self, "molecule_orders", [])
        glLineWidth(3.0)
        glColor4f(0.85 * brightness, 0.85 * brightness, 0.9 * brightness, 0.9)
        glBegin(GL_LINES)
        for n, (i, j) in enumerate(bonds):
            _, ax, ay, az = atoms[i]
            _, bx, by, bz = atoms[j]
            px, py = by - ay, -(bx - ax)
            ln = math.hypot(px, py)
            px, py = (px / ln, py / ln) if ln > 1e-6 else (1.0, 0.0)
            order = orders[n] if n < len(orders) else 1
            for off in {1: (0,), 2: (-1, 1), 3: (-1.6, 0, 1.6)}.get(order, (0,)):
                o = 0.035 * off
                glVertex3f(ax + px * o, ay + py * o, az)
                glVertex3f(bx + px * o, by + py * o, bz)
        glEnd()

        for element, x, y, z in atoms:
            col = ATOM_COLORS.get(element, (0.7, 0.7, 0.7))
            radius = ATOM_RADII.get(element, 0.12)
            glPushMatrix()
            glTranslatef(x, y, z)
            glColor4f(col[0] * brightness, col[1] * brightness, col[2] * brightness, 0.20)
            self._draw_wireframe_sphere(radius * 1.7, lat_count=2, lon_count=3, segments=14)
            self._draw_ball(radius, tuple(c * brightness for c in col))
            glPopMatrix()

    def _draw_graph(self, color, brightness):
        r, g, b = (c * brightness for c in color)
        glLineWidth(1.0)
        glColor4f(r, g, b, 0.3)
        glBegin(GL_LINES)
        glVertex3f(-2.0, 0, 0); glVertex3f(2.0, 0, 0)
        glVertex3f(0, -1.0, 0); glVertex3f(0, 1.0, 0)
        glEnd()

        if len(self.graph_points) < 2:
            return
        glLineWidth(2.5)
        glColor4f(r, g, b, 0.95)
        glBegin(GL_LINE_STRIP)
        for x, y, z in self.graph_points:
            glVertex3f(x, y, z)
        glEnd()

    def _draw_physics(self, color, brightness):
        r, g, b = (c * brightness for c in color)
        st = self.physics_state
        if not st:
            return

        if self.physics_type == "pendulum":
            pivot = (0.0, 1.6, 0.0)
            theta = st["theta"]
            length = st["length"]
            bob = (length * math.sin(theta), 1.6 - length * math.cos(theta), 0.0)

            glLineWidth(1.0)
            glColor4f(r, g, b, 0.3)
            glBegin(GL_LINE_STRIP)
            for px, py, pz in st["trail"]:
                glVertex3f(px, py, pz)
            glEnd()

            glLineWidth(2.0)
            glColor4f(r, g, b, 0.9)
            glBegin(GL_LINES)
            glVertex3f(*pivot); glVertex3f(*bob)
            glEnd()

            glPushMatrix()
            glTranslatef(*bob)
            self._draw_ball(0.12, (r, g, b))
            glPopMatrix()

        elif self.physics_type == "projectile":
            glLineWidth(1.0)
            glColor4f(r, g, b, 0.3)
            glBegin(GL_LINE_STRIP)
            for px, py, pz in st["trail"]:
                glVertex3f(px, py, pz)
            glEnd()

            glColor4f(r * 0.6, g * 0.6, b * 0.6, 0.6)
            glLineWidth(1.5)
            glBegin(GL_LINES)
            glVertex3f(-3.5, -1.6, 0); glVertex3f(3.5, -1.6, 0)
            glEnd()

            glPushMatrix()
            glTranslatef(st["x"], st["y"], 0.0)
            self._draw_ball(0.1, (r, g, b))
            glPopMatrix()

    def _draw_earth_core(self, brightness):
        """Satellite-imagery Earth (earth_renderer); wireframe fallback while imagery loads or offline."""
        if earth_renderer.draw(self, brightness):
            return
        self._draw_ball(0.46, (0.15 * brightness, 0.35 * brightness, 0.8 * brightness), 1.0, 20)
        glColor4f(0.25 * brightness, 0.55 * brightness, 1.0 * brightness, 0.9)
        self._draw_wireframe_sphere(0.5, lat_count=4, lon_count=6, segments=32)
        self._draw_glow_fan(0.5, 0.3 * brightness, 0.6 * brightness, 1.0 * brightness, passes=4)

    # ---- Astronomy Mode drawing -------------------------------------------------

    def _draw_constellation(self, projection, viewport):
        """Bright pattern stars connected by faint stick-figure lines,
        over a scatter of dim unrelated background stars for atmosphere.
        Also records each pattern star's screen position for its label."""
        self._star_label_positions = []
        data = self.constellation_data
        if not data:
            return

        # dim, unrelated background stars — just texture, not the pattern
        glPointSize(2.0)
        glBegin(GL_POINTS)
        for bx, by, shade in CONSTELLATION_BG_STARS:
            glColor4f(0.6 * shade, 0.7 * shade, 0.85 * shade, 0.5)
            glVertex3f(bx, by, -0.3)
        glEnd()
        glPointSize(1.0)

        stars, edges = data["stars"], data["edges"]
        zs = [0.45 * math.sin(i * 2.4 + 1.0) for i in range(len(stars))]

        glLineWidth(1.3)
        glColor4f(0.4, 0.6, 0.9, 0.5)
        glBegin(GL_LINES)
        for i, j in edges:
            _, ax, ay, _ = stars[i]
            _, bx, by, _ = stars[j]
            glVertex3f(ax, ay, zs[i])
            glVertex3f(bx, by, zs[j])
        glEnd()

        twinkle_base = self.elapsed * 1.3
        for i, (name, x, y, size) in enumerate(stars):
            twinkle = 0.75 + 0.25 * math.sin(twinkle_base + i * 1.9)
            glPushMatrix()
            glTranslatef(x, y, zs[i])
            glColor4f(0.6, 0.75, 1.0, 0.18 * twinkle)
            self._draw_node_fan(size * 2.2, segments=16)
            self._draw_ball(size * 0.5, (twinkle, twinkle, twinkle))
            glPopMatrix()

            try:
                # Projected after the per-star glPopMatrix, so this uses the
                # outer (scaled+rotated) modelview with the star's own local
                # x,y — equivalent to projecting the translated point, without
                # double-applying the scale.
                mv = glGetDoublev(GL_MODELVIEW_MATRIX)
                sx, sy, sz = gluProject(x, y, zs[i], mv, projection, viewport)
                if 0 <= sz <= 1:
                    self._star_label_positions.append((sx, self.height - sy, name))
            except Exception:
                pass

    def _draw_constellation_labels(self):
        if not self.font_small:
            return
        for sx, sy, label in self._star_label_positions:
            glColor4f(0.6, 0.8, 1.0, 0.5)
            glLineWidth(1.0)
            glBegin(GL_LINES)
            glVertex2f(sx + 5, sy - 5)
            glVertex2f(sx + 14, sy - 15)
            glEnd()
            self._blit_text(self.font_small, label, sx + 16, sy - 28, color=(200, 220, 255))

    def _draw_scan_band(self, color, brightness):
        """A bright horizontal band that sweeps up and down through the
        hologram, like a projector scanning it into existence."""
        r, g, b = (min(1.0, c * brightness) for c in color)
        y = 1.8 * math.sin(self.elapsed * 0.8)
        direction = 1 if math.cos(self.elapsed * 0.8) >= 0 else -1

        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glLineWidth(1.6)
        for k in range(4):
            yy = y - direction * k * 0.07
            rad = 1.7 * math.sqrt(max(0.08, 1.0 - (yy / 1.9) ** 2))
            glColor4f(r, g, b, 0.32 * (1 - k / 4))
            glPushMatrix()
            glTranslatef(0, yy, 0)
            self._draw_ring_xz(rad)
            glPopMatrix()
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(2.0)

    def _draw_orbit_trail(self, radius, phase_deg, speed, color, alpha):
        """Fading comet tail behind an orbiting body."""
        sign = 1 if speed >= 0 else -1
        length = min(80.0, 20.0 + abs(speed) * 0.5)
        steps = 14
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glLineWidth(2.5)
        glBegin(GL_LINE_STRIP)
        for k in range(steps + 1):
            frac = k / steps
            a = math.radians(phase_deg - sign * frac * length)
            glColor4f(color[0], color[1], color[2], 0.7 * (1 - frac) * alpha)
            glVertex3f(radius * math.cos(a), radius * math.sin(a), 0.0)
        glEnd()
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(2.0)

    def _draw_sun(self, brightness):
        """Glowing star: layered warm corona, shimmering rays, hot core."""
        flicker = 1.0 + 0.06 * math.sin(self.elapsed * 3.0)
        self._draw_glow_fan(0.24 * flicker, 1.0 * brightness, 0.7 * brightness, 0.22 * brightness, passes=8)

        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glLineWidth(1.5)
        glBegin(GL_LINES)
        for i in range(20):
            a = math.radians(i * 18)
            length = 0.42 if i % 2 == 0 else 0.32
            length *= 1.0 + 0.1 * math.sin(self.elapsed * 2.0 + i)
            glColor4f(1.0, 0.8, 0.35, 0.40)
            glVertex3f(0.26 * math.cos(a), 0.26 * math.sin(a), 0.0)
            glColor4f(1.0, 0.6, 0.15, 0.0)
            glVertex3f(length * math.cos(a) + 0.26 * math.cos(a), length * math.sin(a) + 0.26 * math.sin(a), 0.0)
        glEnd()
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(2.0)

        glColor4f(1.0, 0.85, 0.4, 1.0)
        self._draw_node_fan(0.20 * flicker, segments=28)
        glColor4f(1.0, 0.98, 0.85, 1.0)
        self._draw_node_fan(0.11, segments=22)

    def _draw_asteroid_belt(self, scale, brightness):
        if not any(o.get("label") == "Jupiter" for o in self.orbits):
            return
        glPushMatrix()
        glRotatef(2, 1, 1, 0)
        glScalef(scale, scale, scale)
        glPointSize(2.0)
        glBegin(GL_POINTS)
        for ang, rad, shade in ASTEROIDS:
            a = math.radians(ang + self.elapsed * 6)
            glColor4f(0.75 * shade * brightness, 0.68 * shade * brightness, 0.6 * shade * brightness, 0.85)
            glVertex3f(rad * math.cos(a), rad * math.sin(a), 0.025 * math.sin(ang * 3.0))
        glEnd()
        glPointSize(1.0)
        glPopMatrix()

    def _draw_point_cloud(self, pos, col, size):
        """One-call point draw from numpy arrays (positions Nx3, colors Nx4)."""
        glPointSize(size)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glVertexPointer(3, GL_FLOAT, 0, pos)
        glColorPointer(4, GL_FLOAT, 0, col)
        glDrawArrays(GL_POINTS, 0, len(pos))
        glDisableClientState(GL_COLOR_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)

    def _draw_particle_core(self, color, brightness, scale):
        """Hero 'energy core': twinkling particle sphere, hot glow, dust
        streaming outward, tilted orbit rings with runners, and flickering
        sparks. Doesn't rotate; it breathes, and gets livelier while
        Aurora is listening or speaking."""
        active = 2.2 if self.state in ("listening", "speaking") else 1.0
        R = 0.5 * scale * (1.0 + 0.03 * active * math.sin(self.elapsed * 1.6 * active))
        cr, cg, cb = (min(1.0, c * brightness) for c in color)
        wr, wg, wb = cr * 0.6 + 0.4, cg * 0.6 + 0.34, cb * 0.6 + 0.2  # hot white-gold tint

        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glDepthMask(GL_FALSE)

        # layered glow, theme colour outside -> white-hot in the middle
        layers = ((1.9, 0.05), (1.4, 0.07), (1.0, 0.10), (0.55, 0.16), (0.22, 0.35))
        for idx, (rad, a) in enumerate(layers):
            t = idx / (len(layers) - 1)
            glColor4f(cr + (1.0 - cr) * t, cg + (0.95 - cg) * t, cb + (0.8 - cb) * t, a)
            self._draw_node_fan(R * rad, segments=32)

        # particle shell
        tw = 0.25 + 0.75 * np.maximum(0.0, np.sin(self.elapsed * CORE["speed"] * active + CORE["phase"]))
        pos = np.ascontiguousarray(CORE["dirs"] * (CORE["shell"] * R)[:, None], dtype=np.float32)
        col = np.empty((len(pos), 4), dtype=np.float32)
        col[:, 0], col[:, 1], col[:, 2], col[:, 3] = wr, wg, wb, 0.85 * tw
        glEnable(GL_POINT_SMOOTH)
        self._draw_point_cloud(pos, col, 2.2)

        # dust drifting outward, fading in and out
        t = (self.elapsed * CORE["dspeed"] * active + CORE["dphase"]) % 1.0
        dpos = np.ascontiguousarray(CORE["ddirs"] * (R * (1.05 + t * 2.2))[:, None], dtype=np.float32)
        dcol = np.empty((len(dpos), 4), dtype=np.float32)
        dcol[:, 0], dcol[:, 1], dcol[:, 2], dcol[:, 3] = wr, wg, wb, 0.9 * np.sin(np.pi * t)
        self._draw_point_cloud(dpos, dcol, 1.6)
        glDisable(GL_POINT_SMOOTH)
        glPointSize(1.0)

        # tilted orbit rings, each with a bright runner and fading tail
        glLineWidth(1.6)
        for k, (tx, tz, rad) in enumerate(((70, 20, 1.35), (-25, 60, 1.6), (15, -50, 1.9))):
            sign = 1 if k % 2 == 0 else -1
            ring_r = R * rad
            a = self.elapsed * (0.9 + 0.35 * k) * sign * active
            glPushMatrix()
            glRotatef(tx, 1, 0, 0)
            glRotatef(tz, 0, 0, 1)
            glColor4f(cr, cg, cb, 0.30)
            self._draw_ring(ring_r, 96)
            glBegin(GL_LINE_STRIP)
            for j in range(11):
                aj = a - sign * j * 0.05
                glColor4f(wr, wg, wb, 0.9 * (1 - j / 10))
                glVertex3f(ring_r * math.cos(aj), ring_r * math.sin(aj), 0.0)
            glEnd()
            glPushMatrix()
            glTranslatef(ring_r * math.cos(a), ring_r * math.sin(a), 0.0)
            glColor4f(1.0, 1.0, 1.0, 0.95)
            self._draw_node_fan(0.022, segments=10)
            glPopMatrix()
            glPopMatrix()

        # occasional sparks shooting off the surface
        glLineWidth(1.4)
        glBegin(GL_LINES)
        for i in range(14):
            fl = math.sin(self.elapsed * 3.0 * active + i * 1.9)
            if fl < 0.25:
                continue
            dx, dy, dz = CORE["dirs"][(i * 37) % len(CORE["dirs"])]
            glColor4f(1.0, 0.9, 0.6, 0.6 * fl)
            glVertex3f(dx * R, dy * R, dz * R)
            glColor4f(wr, wg, wb, 0.0)
            glVertex3f(dx * R * (1.0 + 0.5 * fl), dy * R * (1.0 + 0.5 * fl), dz * R * (1.0 + 0.5 * fl))
        glEnd()

        glDepthMask(GL_TRUE)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(2.0)

    def _draw_node_fan(self, radius, segments=16):
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(0, 0, 0)
        for i in range(segments + 1):
            theta = 2.0 * math.pi * i / segments
            glVertex3f(radius * math.cos(theta), radius * math.sin(theta), 0.0)
        glEnd()

    def _draw_ball(self, radius, color, alpha=1.0, slices=14):
        """Lit solid sphere so particles read as 3D."""
        if getattr(self, "_quad", None) is None:
            self._quad = gluNewQuadric()
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glLightfv(GL_LIGHT0, GL_POSITION, (0.5, 0.8, 1.0, 0.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.0, 1.0, 1.0, 1.0))
        glLightfv(GL_LIGHT0, GL_AMBIENT, (0.35, 0.35, 0.35, 1.0))
        glColor4f(color[0], color[1], color[2], alpha)
        gluSphere(self._quad, radius, slices, slices)
        glDisable(GL_COLOR_MATERIAL)
        glDisable(GL_LIGHTING)

    def _draw_glow_fan(self, base_radius, r, g, b, passes=4):
        glDepthMask(GL_FALSE)
        for i in range(passes, 0, -1):
            glColor4f(r, g, b, 0.10 / i)
            self._draw_node_fan(base_radius * (1.0 + i * 0.5))
        glDepthMask(GL_TRUE)

    def _draw_glow_ring(self, radius, r, g, b, passes=3):
        """Soft additive halo behind an orbit ring — same idea as
        _draw_glow_fan but for line loops, so orbit paths get a subtle
        bloom instead of reading as a single flat-width line."""
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        for i in range(passes, 0, -1):
            glLineWidth(2.0 + i * 2.5)
            glColor4f(r, g, b, 0.06 / i)
            self._draw_ring(radius)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(2.0)

    NUCLEON_RENDER_CAP = 40

    def _nucleon_positions(self, count, cluster_radius=0.22):
        """Fibonacci-sphere point distribution — an even, natural-looking
        packing of points on a sphere surface, used to arrange individual
        proton/neutron particles into a convincing little cluster."""
        positions = []
        if count <= 0:
            return positions
        golden_angle = math.pi * (3 - math.sqrt(5))
        for i in range(count):
            y = 1 - (i / max(1, count - 1)) * 2
            radius_at_y = math.sqrt(max(0.0, 1 - y * y))
            theta = golden_angle * i
            x = math.cos(theta) * radius_at_y
            z = math.sin(theta) * radius_at_y
            positions.append((x * cluster_radius, y * cluster_radius, z * cluster_radius))
        return positions

    # Warm/cool accent palette cycled across nebula burst particles and
    # node label pills — echoes the colorful "data core" look rather than
    # everything being one flat theme color.
    NEBULA_PARTICLE_COLORS = [
        (1.0, 0.55, 0.85), (0.6, 0.4, 1.0), (1.0, 0.75, 0.3), (0.4, 0.85, 1.0),
        (1.0, 0.4, 0.5), (0.5, 1.0, 0.75),
    ]

    def _draw_nebula_burst(self, scale):
        """Glowing 'data core' at the network hub."""
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        breathe = 0.9 + 0.1 * math.sin(self.elapsed * 1.1)

        core_layers = [
            (1.0, 0.9, 0.95, 0.10 * scale, 0.11),
            (0.85, 0.55, 1.0, 0.20 * scale, 0.075),
            (0.55, 0.5, 1.0, 0.32 * scale, 0.045),
            (0.4, 0.65, 1.0, 0.48 * scale, 0.025),
        ]
        for r, g, b, radius, alpha in core_layers:
            glColor4f(r, g, b, alpha * breathe)
            self._draw_node_fan(radius, segments=28)

        hero_positions = self._nucleon_positions(7, cluster_radius=0.16 * scale)
        for i, (x, y, z) in enumerate(hero_positions):
            pcolor = self.NEBULA_PARTICLE_COLORS[i % len(self.NEBULA_PARTICLE_COLORS)]
            twinkle = 0.5 + 0.5 * max(0.0, math.sin(self.elapsed * 1.8 + i * 1.7))
            glPushMatrix()
            glTranslatef(x, y, z)
            glColor4f(pcolor[0], pcolor[1], pcolor[2], 0.15 * twinkle)
            self._draw_node_fan(0.09 * scale, segments=16)
            glColor4f(min(1.0, pcolor[0] + 0.3), min(1.0, pcolor[1] + 0.3), min(1.0, pcolor[2] + 0.3), 0.85 * twinkle)
            self._draw_node_fan(0.03, segments=10)
            glPopMatrix()

        dust_positions = self._nucleon_positions(40, cluster_radius=0.30 * scale)
        for i, (x, y, z) in enumerate(dust_positions):
            pcolor = self.NEBULA_PARTICLE_COLORS[i % len(self.NEBULA_PARTICLE_COLORS)]
            twinkle = 0.25 + 0.4 * max(0.0, math.sin(self.elapsed * 2.4 + i * 0.9))
            glPushMatrix()
            glTranslatef(x, y, z)
            glColor4f(pcolor[0], pcolor[1], pcolor[2], 0.22 * twinkle)
            self._draw_node_fan(0.014, segments=6)
            glPopMatrix()

        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def _draw_pill_label(self, x, y, text, text_color=(210, 235, 255), accent=(0.3, 0.85, 1.0)):
        """Rounded pill-shaped tag for a node label."""
        if not self.font_small:
            return
        tw, th = self.font_small.size(text)
        pad_x, pad_y = 10, 5
        w, h = tw + pad_x * 2 + 8, th + pad_y * 2
        r = h / 2

        glColor4f(0.02, 0.05, 0.09, 0.78)
        self._draw_circle_2d(x + r, y + r, r, segments=16)
        self._draw_circle_2d(x + w - r, y + r, r, segments=16)
        glBegin(GL_QUADS)
        glVertex2f(x + r, y); glVertex2f(x + w - r, y)
        glVertex2f(x + w - r, y + h); glVertex2f(x + r, y + h)
        glEnd()

        glColor4f(accent[0], accent[1], accent[2], 0.5)
        glLineWidth(1.0)
        self._draw_circle_2d(x + r, y + r, r, segments=16, filled=False)
        self._draw_circle_2d(x + w - r, y + r, r, segments=16, filled=False)
        glBegin(GL_LINES)
        glVertex2f(x + r, y); glVertex2f(x + w - r, y)
        glVertex2f(x + r, y + h); glVertex2f(x + w - r, y + h)
        glEnd()

        glColor4f(accent[0], accent[1], accent[2], 0.95)
        self._draw_circle_2d(x + pad_x, y + h / 2, 3)
        self._blit_text(self.font_small, text, x + pad_x + 8, y + pad_y - 2, color=text_color)

    def _draw_network(self, color, brightness, scale):
        """Constellation/node-graph view."""
        self._network_label_positions = []

        modelview = glGetDoublev(GL_MODELVIEW_MATRIX)
        projection = glGetDoublev(GL_PROJECTION_MATRIX)
        viewport = glGetIntegerv(GL_VIEWPORT)

        self._draw_particle_core(color, brightness, scale)

        n_colors = len(self.NEBULA_PARTICLE_COLORS)
        pts = []
        for node in self.network_nodes:
            nx, ny, nz = node["pos"]
            drift = 0.06 * math.sin(self.elapsed * 0.5 + node["drift_phase"])
            pts.append((nx * scale, (ny + drift) * scale, nz * scale))

        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glLineWidth(1.0)
        glBegin(GL_LINES)
        for i, j in self.network_edges:
            ai = self.NEBULA_PARTICLE_COLORS[i % n_colors]
            aj = self.NEBULA_PARTICLE_COLORS[j % n_colors]
            glColor4f(ai[0], ai[1], ai[2], 0.22)
            glVertex3f(*pts[i])
            glColor4f(aj[0], aj[1], aj[2], 0.22)
            glVertex3f(*pts[j])
        glEnd()
        for e, (i, j) in enumerate(self.network_edges):
            tt = (self.elapsed * 0.22 + e * 0.37) % 1.0
            p = tuple(pts[i][k] + (pts[j][k] - pts[i][k]) * tt for k in range(3))
            ac = self.NEBULA_PARTICLE_COLORS[(i + j) % n_colors]
            glPushMatrix()
            glTranslatef(*p)
            glColor4f(ac[0], ac[1], ac[2], 0.9 * math.sin(math.pi * tt))
            self._draw_node_fan(0.018, segments=8)
            glPopMatrix()
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        for i, node in enumerate(self.network_nodes):
            px, py, pz = pts[i]
            accent = self.NEBULA_PARTICLE_COLORS[i % n_colors]

            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            glLineWidth(1.2)
            glBegin(GL_LINES)
            glColor4f(accent[0], accent[1], accent[2], 0.6)
            glVertex3f(0, 0, 0)
            glColor4f(accent[0], accent[1], accent[2], 0.12)
            glVertex3f(px, py, pz)
            glEnd()

            tt = (self.elapsed * 0.35 + i * 0.17) % 1.0
            glPushMatrix()
            glTranslatef(px * tt, py * tt, pz * tt)
            glColor4f(1.0, 1.0, 1.0, 0.85 * math.sin(math.pi * tt))
            self._draw_node_fan(0.02, segments=8)
            glPopMatrix()
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

            glPushMatrix()
            glTranslatef(px, py, pz)
            nc = tuple(min(1.0, c * 0.5 + accent[j] * 0.5) for j, c in enumerate(color))
            self._draw_glow_fan(0.065, *nc, passes=4)
            self._draw_ball(0.045, nc)
            glColor4f(1.0, 1.0, 1.0, 0.85)
            self._draw_node_fan(0.016, segments=10)
            glPopMatrix()

            try:
                screen_x, screen_y, screen_z = gluProject(px, py, pz, modelview, projection, viewport)
                if 0 <= screen_z <= 1:
                    self._network_label_positions.append((screen_x, self.height - screen_y, node["label"], accent))
            except Exception:
                pass

    def _draw_network_labels(self):
        for sx, sy, label, accent in self._network_label_positions:
            self._draw_pill_label(sx + 8, sy - 10, label, accent=accent)

    def _draw_planet_labels(self):
        """Small name tags with a leader line, tracking each planet."""
        if not self.font_small:
            return
        for sx, sy, label, col in self._planet_label_positions:
            tint = tuple(int(min(255, 140 + c * 115)) for c in col)
            glColor4f(col[0], col[1], col[2], 0.55)
            glLineWidth(1.0)
            glBegin(GL_LINES)
            glVertex2f(sx + 6, sy - 6)
            glVertex2f(sx + 16, sy - 18)
            glEnd()
            self._blit_text(self.font_small, label.upper(), sx + 18, sy - 32, color=tint)

    QUARK_COLORS = ((1.0, 0.2, 0.2), (0.2, 1.0, 0.3), (0.3, 0.5, 1.0))

    def _draw_quarks(self, is_proton, r, seed, brightness):
        """Three colour-charge quarks orbiting inside a nucleon, joined by gluon lines (uud / udd)."""
        sizes = (0.026, 0.026, 0.019) if is_proton else (0.026, 0.019, 0.019)
        tilt, pts = seed * 1.3, []
        for k in range(3):
            a = self.elapsed * 2.2 + seed + k * 2.0944
            pts.append((0.5 * r * math.cos(a), 0.5 * r * math.sin(a) * math.cos(tilt),
                        0.5 * r * math.sin(a) * math.sin(tilt)))
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glLineWidth(1.2)
        glColor4f(1.0, 1.0, 1.0, 0.45)
        glBegin(GL_LINE_LOOP)
        for p in pts:
            glVertex3f(*p)
        glEnd()
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        for k, p in enumerate(pts):
            glPushMatrix()
            glTranslatef(*p)
            self._draw_ball(sizes[k], tuple(c * brightness for c in self.QUARK_COLORS[k]), 1.0, 8)
            glPopMatrix()

    def _draw_nucleus_particles(self, protons, neutrons, brightness):
        """Protons (red) and neutrons (blue-grey) interleaved; small nuclei also show their quarks."""
        total = protons + neutrons
        if total <= 0:
            return
        n = min(total, self.NUCLEON_RENDER_CAP)
        p_count = max(1, round(n * protons / total)) if protons > 0 else 0
        halo = 0.16 + min(0.26, total * 0.0035)
        self._draw_glow_fan(halo * (1.0 + 0.08 * math.sin(self.elapsed * 2.5)),
                            1.0 * brightness, 0.65 * brightness, 0.35 * brightness, passes=6)
        positions = [(0.0, 0.0, 0.0)] if n == 1 else \
            self._nucleon_positions(n, cluster_radius=min(0.3, 0.16 + total * 0.0022))
        quarks = n <= 12
        r_n = 0.09 if quarks else 0.065
        for i, (x, y, z) in enumerate(positions):
            is_p = (i * p_count) // n != ((i + 1) * p_count) // n          # protons spread evenly
            col = tuple(c * brightness for c in ((1.0, 0.3, 0.25) if is_p else (0.6, 0.7, 0.9)))
            w = 0.010
            glPushMatrix()
            glTranslatef(x + w * math.sin(self.elapsed * 3.1 + i * 1.7),
                         y + w * math.sin(self.elapsed * 2.7 + i * 2.3),
                         z + w * math.sin(self.elapsed * 3.4 + i * 0.9))
            if quarks:
                self._draw_quarks(is_p, r_n, i, brightness)
                glDepthMask(GL_FALSE)
                self._draw_ball(r_n, col, 0.38, 14)                         # translucent shell
                glDepthMask(GL_TRUE)
            else:
                self._draw_ball(r_n, col, 1.0, 10)
            glPopMatrix()

    def _draw_sweep_arc(self, radius, span_deg=50):
        glPushMatrix()
        glRotatef(self.sweep_phase, 0, 0, 1)
        glBegin(GL_LINE_STRIP)
        segments = 24
        for i in range(segments + 1):
            theta = math.radians(i * span_deg / segments)
            glVertex3f(radius * math.cos(theta), radius * math.sin(theta), 0.0)
        glEnd()
        glPopMatrix()

    def _draw_base_plate(self, base_color, brightness):
        glPushMatrix()
        glTranslatef(0, -1.9, 0)
        glColor4f(base_color[0] * brightness, base_color[1] * brightness, base_color[2] * brightness, 0.5)
        for radius in (1.8, 1.4, 1.0):
            glPushMatrix()
            glScalef(1.0, 0.28, 1.0)
            self._draw_ring(radius, segments=48)
            glPopMatrix()
        glPopMatrix()

    def _draw_projector_beam(self, color, brightness):
        """Faint light cone rising from the base plate, with particles
        drifting up through it."""
        r, g, b = (min(1.0, c * brightness) for c in color)
        base_y, top_y, base_r, top_r = -1.9, 1.7, 1.4, 0.9
        flicker = 0.85 + 0.15 * math.sin(self.elapsed * 9)

        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glDepthMask(GL_FALSE)

        glBegin(GL_TRIANGLE_STRIP)
        for i in range(41):
            th = 2.0 * math.pi * i / 40
            c, s = math.cos(th), math.sin(th)
            glColor4f(r, g, b, 0.13 * flicker)
            glVertex3f(base_r * c, base_y, base_r * s)
            glColor4f(r, g, b, 0.0)
            glVertex3f(top_r * c, top_y, top_r * s)
        glEnd()

        glPointSize(3.0)
        glEnable(GL_POINT_SMOOTH)
        glBegin(GL_POINTS)
        for ang, rad, speed, phase in BEAM_PARTICLES:
            t = (self.elapsed * speed + phase) % 1.0
            a = ang + self.elapsed * 0.3
            rr = (base_r + (top_r - base_r) * t) * rad
            glColor4f(min(1.0, r + 0.3), min(1.0, g + 0.3), min(1.0, b + 0.3),
                      0.9 * math.sin(math.pi * t))
            glVertex3f(rr * math.cos(a), base_y + t * (top_y - base_y), rr * math.sin(a))
        glEnd()
        glDisable(GL_POINT_SMOOTH)
        glPointSize(1.0)

        glDepthMask(GL_TRUE)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(2.0)

    def _draw_materialize_wave(self, color):
        """Expanding shockwave rings on the base plate whenever new
        content appears."""
        p = (self.elapsed - self._materialize_start) / 1.1
        if p >= 1.0:
            return
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glLineWidth(2.5)
        for k in range(2):
            pk = max(0.0, p - k * 0.12)
            glColor4f(color[0], color[1], color[2], 0.85 * (1 - pk))
            glPushMatrix()
            glTranslatef(0, -1.9, 0)
            self._draw_ring_xz(0.3 + pk * 2.4)
            glPopMatrix()
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(2.0)

    def _draw_voice_wave(self, x, y, w, h, color):
        """Animated equalizer bars shown while listening/speaking (decorative,
        not tied to real mic levels)."""
        bars, gap = 48, 3
        bw = (w - gap * (bars - 1)) / bars
        amp = 1.0 if self.state == "speaking" else 0.65
        for i in range(bars):
            v = (0.5 + 0.5 * math.sin(self.elapsed * 7 + i * 0.55)) * \
                (0.5 + 0.5 * math.sin(self.elapsed * 3.1 + i * 0.21))
            v = 0.12 + 0.88 * v * amp
            env = math.sin(math.pi * (i + 0.5) / bars)
            bh = max(2.0, h * v * (0.35 + 0.65 * env))
            bx = x + i * (bw + gap)
            glColor4f(color[0], color[1], color[2], 0.85)
            glBegin(GL_QUADS)
            glVertex2f(bx, y + h / 2 - bh / 2); glVertex2f(bx + bw, y + h / 2 - bh / 2)
            glVertex2f(bx + bw, y + h / 2 + bh / 2); glVertex2f(bx, y + h / 2 + bh / 2)
            glEnd()

    # ---- ortho (screen-space) helpers -----------------------------------------

    def _begin_ortho(self):
        glMatrixMode(GL_PROJECTION)
        glPushMatrix(); glLoadIdentity()
        glOrtho(0, self.width, self.height, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix(); glLoadIdentity()
        glDisable(GL_DEPTH_TEST)

    def _end_ortho(self):
        glEnable(GL_DEPTH_TEST)
        glMatrixMode(GL_PROJECTION); glPopMatrix()
        glMatrixMode(GL_MODELVIEW); glPopMatrix()

    def _load_background_image(self):
        """Looks for background.jpg / background.jpeg / background.png
        in the project root."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        for fname in ("background.jpg", "background.jpeg", "background.png"):
            path = os.path.join(base_dir, "..", fname)
            if not os.path.exists(path):
                continue
            try:
                surf = pygame.image.load(path)
                surf = pygame.transform.smoothscale(surf, (self.width, self.height)).convert_alpha()
                data = pygame.image.tostring(surf, "RGBA", True)
                tex_id = glGenTextures(1)
                glBindTexture(GL_TEXTURE_2D, tex_id)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, surf.get_width(), surf.get_height(),
                             0, GL_RGBA, GL_UNSIGNED_BYTE, data)
                self.background_texture = tex_id
                return
            except Exception:
                self.background_texture = None
                return

    def _draw_background_image(self):
        """Full-screen textured quad, darkened + slow drift/zoom."""
        drift = 6 * math.sin(self.elapsed * 0.05)
        zoom = 1.03 + 0.02 * math.sin(self.elapsed * 0.03)
        cx, cy = self.width / 2, self.height / 2
        half_w, half_h = (self.width / 2) * zoom, (self.height / 2) * zoom

        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self.background_texture)
        glColor4f(0.55, 0.55, 0.6, 1.0)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex2f(cx - half_w + drift, cy - half_h)
        glTexCoord2f(1, 0); glVertex2f(cx + half_w + drift, cy - half_h)
        glTexCoord2f(1, 1); glVertex2f(cx + half_w + drift, cy + half_h)
        glTexCoord2f(0, 1); glVertex2f(cx - half_w + drift, cy + half_h)
        glEnd()
        glDisable(GL_TEXTURE_2D)

    def _draw_starfield(self):
        for fx, fy, phase, size in self.stars:
            twinkle = 0.35 + 0.65 * max(0.0, math.sin(self.elapsed * 1.2 + phase))
            glColor4f(0.8, 0.9, 1.0, 0.55 * twinkle)
            self._draw_circle_2d(fx * self.width, fy * self.height, size * 0.9)

    def _draw_nebula(self):
        """Soft colored glow clouds drifting slowly behind everything."""
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        clouds = [
            (0.20, 0.28, 0.45, 0.2, 0.85, 1.15),
            (0.75, 0.5, 0.75, 0.4, 0.2, 0.9),
            (0.5, 0.8, 0.15, 0.4, 0.75, 1.0),
            (0.15, 0.65, 0.5, 0.15, 0.8, 0.75),
            (0.85, 0.2, 0.85, 0.35, 0.55, 0.8),
        ]
        for fx, fy, r, g, b, size_mult in clouds:
            drift_x = fx * self.width + 55 * math.sin(self.elapsed * 0.07 + r * 10)
            drift_y = fy * self.height + 40 * math.cos(self.elapsed * 0.05 + g * 10)
            radius = min(self.width, self.height) * 0.24 * size_mult
            for i in range(5, 0, -1):
                glColor4f(r, g, b, 0.032 / i)
                self._draw_circle_2d(drift_x, drift_y, radius * (1 + i * 0.4), segments=32)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def _draw_aurora_background(self):
        """Flowing aurora borealis backdrop."""
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)

        bands = [
            {"color": (0.15, 0.9, 0.55), "base_y": 0.16, "freq": 1.3, "speed": 0.35, "phase": 0.0, "amp": 0.05},
            {"color": (0.25, 0.7, 1.0), "base_y": 0.26, "freq": 1.7, "speed": 0.5, "phase": 2.1, "amp": 0.06},
            {"color": (0.55, 0.35, 0.95), "base_y": 0.10, "freq": 2.1, "speed": 0.28, "phase": 4.2, "amp": 0.04},
        ]
        segments = 40

        for band in bands:
            r, g, b = band["color"]
            top_pts, bottom_pts = [], []
            for i in range(segments + 1):
                xf = i / segments
                x = xf * self.width
                wave = math.sin(xf * band["freq"] * 2 * math.pi + self.elapsed * band["speed"] + band["phase"])
                wave2 = math.sin(xf * band["freq"] * 1.7 * 2 * math.pi + self.elapsed * band["speed"] * 0.6 + band["phase"] * 1.3)
                cy = (band["base_y"] + band["amp"] * wave + band["amp"] * 0.5 * wave2) * self.height
                band_h = (0.10 + 0.03 * math.sin(xf * 3 + self.elapsed * 0.4 + band["phase"])) * self.height
                top_pts.append((x, cy - band_h / 2))
                bottom_pts.append((x, cy + band_h / 2))

            glBegin(GL_TRIANGLE_STRIP)
            for i in range(segments + 1):
                edge_fade = math.sin(i / segments * math.pi)
                alpha = 0.09 * edge_fade
                glColor4f(r, g, b, alpha * 0.25)
                glVertex2f(*top_pts[i])
                glColor4f(r, g, b, alpha)
                glVertex2f(*bottom_pts[i])
            glEnd()

        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def _materialize_progress(self):
        t = min(1.0, (self.elapsed - self._materialize_start) / self._materialize_duration)
        return 1 - (1 - t) ** 3

    def _draw_panel(self, x, y, w, h, accent, chamfer=14, fill_alpha=0.55, alpha_mult=1.0):
        """A dark backing plate with two chamfered corners and a thin
        accent border."""
        r, g, b = accent
        pts = [
            (x + chamfer, y), (x + w, y), (x + w, y + h - chamfer),
            (x + w - chamfer, y + h), (x, y + h), (x, y + chamfer),
        ]

        shadow_off = 5
        glColor4f(0.0, 0.0, 0.0, 0.28 * alpha_mult)
        glBegin(GL_POLYGON)
        for px, py in pts:
            glVertex2f(px + shadow_off, py + shadow_off)
        glEnd()

        top_alpha = fill_alpha * alpha_mult
        bottom_alpha = fill_alpha * alpha_mult * 0.55
        glBegin(GL_POLYGON)
        for px, py in pts:
            frac = max(0.0, min(1.0, (py - y) / h)) if h else 0.0
            a = top_alpha + (bottom_alpha - top_alpha) * frac
            glColor4f(0.03 * (1 - frac) + 0.015, 0.07 * (1 - frac) + 0.03, 0.12 * (1 - frac) + 0.06, a)
            glVertex2f(px, py)
        glEnd()

        border_pulse = 0.5 + 0.12 * math.sin(self.elapsed * 1.3)
        glColor4f(r, g, b, border_pulse * alpha_mult)
        glLineWidth(1.4)
        glBegin(GL_LINE_LOOP)
        for px, py in pts:
            glVertex2f(px, py)
        glEnd()

        inset = 3
        glColor4f(r, g, b, 0.18 * alpha_mult)
        glLineWidth(1.0)
        glBegin(GL_LINE_LOOP)
        for px, py in pts:
            cx, cy = x + w / 2, y + h / 2
            glVertex2f(px + (cx - px) * (inset / max(w, 1)) * 2, py + (cy - py) * (inset / max(h, 1)) * 2)
        glEnd()

        glColor4f(r, g, b, 0.9 * alpha_mult)
        glLineWidth(2.0)
        glBegin(GL_LINES)
        glVertex2f(x, y + chamfer + 10); glVertex2f(x, y + chamfer)
        glVertex2f(x, y + chamfer); glVertex2f(x + chamfer, y)
        glEnd()

        tick = 8
        glColor4f(r, g, b, 0.4 * alpha_mult)
        glLineWidth(1.2)
        glBegin(GL_LINES)
        glVertex2f(x + w - tick, y); glVertex2f(x + w, y)
        glVertex2f(x + w, y); glVertex2f(x + w, y + tick)
        glVertex2f(x, y + h - tick); glVertex2f(x, y + h)
        glVertex2f(x, y + h); glVertex2f(x + tick, y + h)
        glEnd()

    def _draw_segmented_bar(self, x, y, w, h, frac, color, segments=18, gap=2):
        """Segmented tick-style HUD bar instead of a plain solid fill."""
        frac = max(0.0, min(1.0, frac))
        lit = round(frac * segments)
        seg_w = (w - gap * (segments - 1)) / segments
        for i in range(segments):
            sx = x + i * (seg_w + gap)
            if i < lit:
                glColor4f(color[0], color[1], color[2], 0.95)
            else:
                glColor4f(color[0], color[1], color[2], 0.15)
            glBegin(GL_QUADS)
            glVertex2f(sx, y); glVertex2f(sx + seg_w, y)
            glVertex2f(sx + seg_w, y + h); glVertex2f(sx, y + h)
            glEnd()

    def _truncate(self, text, max_chars):
        return text if len(text) <= max_chars else text[:max_chars - 1] + "…"

    def _draw_terminal_header(self, x, y, label, color=(90, 130, 160)):
        """[ LABEL ]_ header with a blinking cursor."""
        cursor = "_" if int(self.elapsed * 2) % 2 == 0 else " "
        self._blit_text(self.font_small, f"[ {label} ]{cursor}", x, y, color=color)

    _TEXT_CACHE_MAX = 700

    def _blit_text(self, font, text, x, y, color=(60, 220, 255)):
        if not font or not text:
            return 0
        try:
            cache = self._text_cache
            key = (id(font), text, tuple(color))
            entry = cache.pop(key, None)                      # re-inserted below = most recently used
            if entry is None:
                surf = font.render(text, True, color)
                w, h = surf.get_size()
                data = pygame.image.tostring(surf, "RGBA", False)
                tex = glGenTextures(1)
                glBindTexture(GL_TEXTURE_2D, tex)
                glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)
                entry = (tex, w, h)
                while len(cache) >= self._TEXT_CACHE_MAX:
                    glDeleteTextures([cache.pop(next(iter(cache)))[0]])
            cache[key] = entry
            tex, w, h = entry
            x, y = round(x), round(y)
            glEnable(GL_TEXTURE_2D)
            glBindTexture(GL_TEXTURE_2D, tex)
            glColor4f(1.0, 1.0, 1.0, 1.0)
            glBegin(GL_QUADS)
            glTexCoord2f(0, 0); glVertex2f(x, y)
            glTexCoord2f(1, 0); glVertex2f(x + w, y)
            glTexCoord2f(1, 1); glVertex2f(x + w, y + h)
            glTexCoord2f(0, 1); glVertex2f(x, y + h)
            glEnd()
            glDisable(GL_TEXTURE_2D)
            return h
        except Exception:
            return 0

    def _draw_background_grid(self):
        glCallList(self._cached_list(("grid", self.width, self.height), self._draw_background_grid_immediate))

    def _draw_background_grid_immediate(self):
        cx, cy = self.width / 2, self.height / 2
        max_dist = math.hypot(cx, cy)
        step = 80
        glLineWidth(1.0)

        glBegin(GL_LINES)
        x = 0
        while x < self.width:
            dist = abs(x - cx) / max_dist
            alpha = max(0.02, 0.10 * (1 - dist))
            glColor4f(0.15, 0.35, 0.55, alpha)
            glVertex2f(x, 0); glVertex2f(x, self.height)
            x += step
        y = 0
        while y < self.height:
            dist = abs(y - cy) / max_dist
            alpha = max(0.02, 0.10 * (1 - dist))
            glColor4f(0.15, 0.35, 0.55, alpha)
            glVertex2f(0, y); glVertex2f(self.width, y)
            y += step
        glEnd()

    def _draw_top_bar(self, theme_color):
        self._draw_panel(16, 12, self.width - 32, 66, theme_color, chamfer=18, fill_alpha=0.45)

        dot_x, dot_y = 20 + 10, 12 + 33
        pulse = 0.5 + 0.5 * math.sin(self.elapsed * 2.0)
        glColor4f(theme_color[0], theme_color[1], theme_color[2], 0.25 + 0.15 * pulse)
        self._draw_circle_2d(dot_x, dot_y, 9 + 2 * pulse)
        glColor4f(theme_color[0], theme_color[1], theme_color[2], 1.0)
        self._draw_circle_2d(dot_x, dot_y, 4)

        title = "AURORA"
        title_font = self.font_wordmark or self.font_big
        tw = title_font.size(title)[0] if title_font else 140
        self._blit_text(title_font, title, self.width / 2 - tw / 2, 14, color=(150, 225, 255))

        glColor4f(theme_color[0], theme_color[1], theme_color[2], 0.3)
        glLineWidth(1.0)
        glBegin(GL_LINES)
        glVertex2f(self.width / 2 - tw / 2 - 20, 50)
        glVertex2f(self.width / 2 + tw / 2 + 20, 50)
        glEnd()

        now_struct = time.localtime()
        blink = 0.5 + 0.5 * math.sin(self.elapsed * 3.0)
        live_text = f"LIVE  {time.strftime('%m/%d  %I:%M %p', now_struct)}"
        if self.font_small:
            lw = self.font_small.size(live_text)[0]
        else:
            lw = 0
        live_x = self.width / 2 - lw / 2 - 10
        live_y = 56
        glColor4f(1.0, 0.25, 0.25, 0.55 + 0.4 * blink)
        self._draw_circle_2d(live_x, live_y + 6, 3.5)
        self._blit_text(self.font_small, live_text, live_x + 9, live_y, color=(255, 195, 195))

        self._blit_text(self.font_small, time.strftime("%H:%M:%S", now_struct), self.width - 120, 20, color=(140, 190, 220))
        self._blit_text(self.font_small, f"FPS {self._fps:.0f}", self.width - 120, 40, color=(90, 130, 160))

        dots_x, dots_y = self.width - 148, 26
        ok_pulse = 0.6 + 0.4 * math.sin(self.elapsed * 2.2)
        glColor4f(0.25, 1.0, 0.5, 0.9)
        self._draw_circle_2d(dots_x, dots_y, 3.5 + 1.0 * ok_pulse)
        alert = self.state != "idle"
        ac = (1.0, 0.3, 0.3) if alert else (0.3, 0.4, 0.5)
        aa = (0.5 + 0.5 * math.sin(self.elapsed * 5)) if alert else 0.4
        glColor4f(ac[0], ac[1], ac[2], aa)
        self._draw_circle_2d(dots_x + 14, dots_y, 3.5)

        mode_text = self._truncate(self.mode_label, 42)
        self._blit_text(self.font_small, "DISPLAYING", 44, 20, color=(90, 130, 160))
        self._blit_text(self.font, mode_text, 44, 36, color=(200, 235, 255))

        if self.mode == "atom" and self.shell_summary:
            self._blit_text(self.font_small, self._truncate(self.shell_summary, 40), 44, 55, color=(140, 190, 220))

    def _get_system_stats(self):
        now = time.time()
        cached = self.__dict__.get("_stats_cache")
        if cached is None or now - cached[0] >= 0.5:
            cached = self._stats_cache = (now, self._read_system_stats())
        return cached[1]

    def _read_system_stats(self):
        """Real system stats via psutil."""
        if not PSUTIL_AVAILABLE:
            return [("CPU", None), ("MEM", None), ("BATT", None)]

        cpu = psutil.cpu_percent(interval=None) / 100.0
        self.cpu_history.append(cpu)
        mem = psutil.virtual_memory().percent / 100.0

        battery = psutil.sensors_battery()
        if battery is not None:
            batt_frac = battery.percent / 100.0
            batt_label = "BATT" if not battery.power_plugged else "BATT (chg)"
        else:
            batt_frac = None
            batt_label = "BATT"

        return [("CPU", cpu), ("MEM", mem), (batt_label, batt_frac)]

    def _draw_sparkline(self, x, y, w, h, values, color):
        if len(values) < 2:
            return
        glColor4f(color[0], color[1], color[2], 0.5)
        glLineWidth(1.3)
        glBegin(GL_LINE_STRIP)
        n = len(values)
        for i, v in enumerate(values):
            vx = x + (i / (n - 1)) * w
            vy = y + h - max(0.0, min(1.0, v)) * h
            glVertex2f(vx, vy)
        glEnd()
        glColor4f(color[0], color[1], color[2], 0.12)
        glBegin(GL_TRIANGLE_STRIP)
        for i, v in enumerate(values):
            vx = x + (i / (n - 1)) * w
            vy = y + h - max(0.0, min(1.0, v)) * h
            glVertex2f(vx, y + h)
            glVertex2f(vx, vy)
        glEnd()

    def _stat_status_color(self, label, frac):
        if frac is None:
            return (0.4, 0.45, 0.5)
        if "BATT" in label and frac < 0.2:
            return (1.0, 0.35, 0.3)
        if frac > 0.85:
            return (1.0, 0.45, 0.25)
        if frac > 0.6:
            return (1.0, 0.85, 0.3)
        return (0.3, 1.0, 0.55)

    def _draw_system_panel(self, theme_color):
        px, py, pw, ph = 16, 92, 230, 180
        self._draw_panel(px, py, pw, ph, theme_color, chamfer=14)

        x, y, bar_w = px + 18, py + 16, 190
        self._draw_terminal_header(x, y, "SYSTEM")
        y += 24
        for label, frac in self._get_system_stats():
            status_color = self._stat_status_color(label, frac)
            glColor4f(*status_color, 0.95)
            self._draw_circle_2d(x + 4, y + 7, 3.5)

            if frac is None:
                self._blit_text(self.font_small, f"{label}", x + 14, y, color=(150, 200, 230))
                self._blit_text(self.font_small, "N/A", x + bar_w - 30, y, color=(90, 110, 130))
                y += 16
                self._draw_segmented_bar(x, y, bar_w, 7, 0.0, (0.2, 0.3, 0.4))
                y += 24
                continue
            frac = max(0.0, min(1.0, frac))
            self._blit_text(self.font_small, label, x + 14, y, color=(150, 200, 230))
            self._blit_text(self.font_small, f"{int(frac*100)}%", x + bar_w - 30, y, color=(200, 235, 255))
            y += 16
            self._draw_segmented_bar(x, y, bar_w, 7, frac, status_color)
            y += 24

        self._blit_text(self.font_small, "CPU HISTORY", x, y, color=(90, 130, 160))
        y += 16
        self._draw_sparkline(x, y, bar_w, 26, list(self.cpu_history), theme_color)

    _LOG_CATEGORY_COLORS = {
        "FACE": (0.4, 0.9, 1.0), "VOICE": (0.6, 0.8, 1.0), "DISPLAY": (0.5, 1.0, 0.6),
        "EDIT": (1.0, 0.85, 0.3), "VOLUME": (0.85, 0.5, 1.0), "MEDIA": (0.85, 0.5, 1.0),
        "SELECT": (1.0, 1.0, 1.0), "SNAPSHOT": (1.0, 1.0, 1.0), "RESET": (1.0, 0.4, 0.4),
        "TIMER": (1.0, 0.7, 0.3), "PHONE": (0.5, 1.0, 0.8), "APP": (0.6, 0.9, 1.0),
        "CALC": (0.7, 0.85, 1.0), "SYSTEM": (1.0, 0.6, 0.3), "VISION": (0.6, 1.0, 0.9),
    }

    def _log_category_color(self, line):
        for key, color in self._LOG_CATEGORY_COLORS.items():
            if key in line:
                return color
        return (0.5, 0.6, 0.7)

    def _mode_readout(self):
        """(label, value) rows describing whatever is on the display."""
        sel = self.selected_index
        sel_txt = "none"
        if sel is not None and sel < len(self.orbits):
            sel_txt = self.orbits[sel].get("label") or f"orbit {sel + 1}"

        if self.mode == "atom":
            charge = self.protons - self.electron_count
            rows = [("PROTONS", str(self.protons)), ("NEUTRONS", str(self.neutrons)),
                    ("ELECTRONS", str(self.electron_count)), ("SHELLS", str(len(self.orbits))),
                    ("CHARGE", f"{charge:+d}" if charge else "neutral"), ("SELECTED", sel_txt)]
        elif self.mode == "solar_system":
            rows = [("BODIES", str(len(self.orbits))), ("SELECTED", sel_txt)]
        elif self.mode == "shape":
            rows = [("MODEL", self.shape_name.upper())]
        elif self.mode == "network":
            rows = [("NODES", str(len(self.network_nodes))), ("LINKS", str(len(self.network_edges)))]
        elif self.mode == "molecule":
            n_atoms = len(self.molecule_data["atoms"]) if self.molecule_data else 0
            n_bonds = len(self.molecule_data["bonds"]) if self.molecule_data else 0
            rows = [("ATOMS", str(n_atoms)), ("BONDS", str(n_bonds))]
        elif self.mode == "graph":
            rows = [("EXPRESSION", self._truncate(self.graph_expr or "-", 16))]
        elif self.mode == "physics":
            rows = [("SIMULATION", (self.physics_type or "-").upper())]
        elif self.mode == "satellite":
            rows = [("BODIES", str(len(self.orbits))), ("SELECTED", sel_txt)]
        elif self.mode == "constellation":
            n_stars = len(self.constellation_data["stars"]) if self.constellation_data else 0
            rows = [("PATTERN", self.constellation_name.upper()), ("STARS", str(n_stars))]
        else:
            rows = [("ORBITS", str(len(self.orbits))), ("SELECTED", sel_txt)]
        rows += [("ZOOM", f"{self.zoom:.2f}x"), ("BRIGHTNESS", f"{int(self.brightness * 100)}%")]
        return rows

    def _draw_info_panel(self, theme_color):
        """Left-side readout of what's on the hologram."""
        if self.docked or self.mode in ("empty", "info", "telemetry") or not self.font_small:
            return
        rows = self._mode_readout()
        px, py, pw = 16, 286, 230
        ph = 44 + len(rows) * 21
        self._draw_panel(px, py, pw, ph, theme_color, chamfer=14)

        x, y = px + 18, py + 16
        self._draw_terminal_header(x, y, "READOUT")
        y += 24
        for label, value in rows:
            value = self._truncate(value, 14)
            vw = self.font_small.size(value)[0]
            self._blit_text(self.font_small, label, x, y, color=(120, 160, 185))
            self._blit_text(self.font_small, value, x + 194 - vw, y, color=(210, 235, 255))
            glColor4f(theme_color[0], theme_color[1], theme_color[2], 0.12)
            glLineWidth(1.0)
            glBegin(GL_LINES)
            glVertex2f(x, y + 17); glVertex2f(x + 194, y + 17)
            glEnd()
            y += 21

    def _draw_edge_rulers(self, theme_color):
        """Thin tick rulers down both screen edges with a travelling marker."""
        top, bottom = 300, self.height - 110
        if bottom - top < 60:
            return
        r, g, b = theme_color
        glLineWidth(1.0)
        glBegin(GL_LINES)
        y, i = top, 0
        while y < bottom:
            long_tick = (i % 5 == 0)
            length = 9 if long_tick else 4
            glColor4f(r, g, b, 0.30 if long_tick else 0.14)
            glVertex2f(6, y); glVertex2f(6 + length, y)
            glVertex2f(self.width - 6, y); glVertex2f(self.width - 6 - length, y)
            y += 12
            i += 1
        glEnd()

        my = top + (self.elapsed * 45) % (bottom - top)
        glColor4f(r, g, b, 0.9)
        glLineWidth(2.0)
        glBegin(GL_LINES)
        glVertex2f(4, my); glVertex2f(18, my)
        glVertex2f(self.width - 4, my); glVertex2f(self.width - 18, my)
        glEnd()

    def _draw_event_log(self):
        pw, ph = 300, 180
        px, py = self.width - pw - 16, 92
        self._draw_panel(px, py, pw, ph, (0.3, 0.85, 1.0), chamfer=14)

        x, y = px + 18, py + 16
        self._draw_terminal_header(x, y, "EVENT LOG")
        y += 24
        with self._event_log_lock:
            log_snapshot = list(self.event_log)
        if not log_snapshot:
            self._blit_text(self.font_small, "-- awaiting input --", x, y, color=(80, 110, 130))
        for i, line in enumerate(log_snapshot):
            fade = max(0.35, 1.0 - i * 0.16)
            base = (170, 220, 245) if i == 0 else (150, 190, 215)
            color = tuple(int(c * fade) for c in base)

            cat_color = self._log_category_color(line)
            glColor4f(cat_color[0], cat_color[1], cat_color[2], fade * 0.9)
            glLineWidth(2.5)
            glBegin(GL_LINES)
            glVertex2f(x - 8, y + 2)
            glVertex2f(x - 8, y + 13)
            glEnd()

            self._blit_text(self.font_small, self._truncate(line, 38), x, y, color=color)
            y += 19

    def _draw_bottom_bar(self, theme_color):
        state_labels = {"idle": "IDLE", "listening": "LISTENING", "speaking": "SPEAKING"}
        state_colors = {"idle": theme_color, "listening": COLOR_LISTENING, "speaking": COLOR_SPEAKING}
        label = state_labels.get(self.state, "IDLE")
        c = state_colors.get(self.state, theme_color)

        bar_h = 76
        self._draw_panel(16, self.height - bar_h - 12, self.width - 32, bar_h, c, chamfer=18, fill_alpha=0.45)

        self._draw_terminal_header(34, self.height - bar_h + 4, "STATUS")

        dot_pulse = 0.5 + 0.5 * math.sin(self.elapsed * (5 if self.state != "idle" else 2))
        dot_x, dot_y = 140, self.height - bar_h + 30
        glColor4f(c[0], c[1], c[2], 0.25 + 0.2 * dot_pulse)
        self._draw_circle_2d(dot_x, dot_y, 9 + 3 * dot_pulse)
        glColor4f(c[0], c[1], c[2], 1.0)
        self._draw_circle_2d(dot_x, dot_y, 4)

        self._blit_text(self.font_big, label, 155, self.height - bar_h + 18,
                         color=(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)))

        div_x = 330
        glColor4f(theme_color[0], theme_color[1], theme_color[2], 0.25)
        glLineWidth(1.0)
        glBegin(GL_LINES)
        glVertex2f(div_x, self.height - bar_h + 12)
        glVertex2f(div_x, self.height - 16)
        glEnd()

        if self.state == "idle":
            hint = HINTS[int(self.elapsed // 6) % len(HINTS)]
            self._blit_text(self.font_small, self._truncate(hint, 68), div_x + 16, self.height - 22, color=(100, 140, 165))
        else:
            self._draw_voice_wave(div_x + 16, self.height - bar_h + 18, 420, 36, c)

        if self.hud_lines:
            panel_w = 320
            x = self.width - panel_w - 30
            y = self.height - bar_h + 8
            for line in self.hud_lines:
                self._blit_text(self.font_small, self._truncate(line, 44), x, y, color=(160, 210, 235))
                y += 17

    def _draw_scanlines(self):
        glColor4f(0.3, 0.9, 1.0, 0.035)
        glBegin(GL_LINES)
        y = self.scanline_phase % self.height
        while y < self.height:
            glVertex2f(60, y); glVertex2f(self.width - 60, y); y += 46
        glEnd()

    def _draw_corner_brackets(self):
        m, L = 24, 46
        corners = [
            (m, m, 1, 1), (self.width - m, m, -1, 1),
            (m, self.height - m, 1, -1), (self.width - m, self.height - m, -1, -1),
        ]
        pulse = 0.7 + 0.3 * math.sin(self.elapsed * 1.4)
        glColor4f(0.25, 0.85, 1.0, 0.85 * pulse)
        glLineWidth(2.0)
        glBegin(GL_LINES)
        for x, y, dx, dy in corners:
            glVertex2f(x, y); glVertex2f(x + dx * L, y)
            glVertex2f(x, y); glVertex2f(x, y + dy * L)
        glEnd()

        off = 6
        glColor4f(0.25, 0.85, 1.0, 0.35 * pulse)
        glLineWidth(1.0)
        glBegin(GL_LINES)
        for x, y, dx, dy in corners:
            ix, iy = x + dx * off, y + dy * off
            glVertex2f(ix, iy); glVertex2f(ix + dx * (L - off), iy)
            glVertex2f(ix, iy); glVertex2f(ix, iy + dy * (L - off))
        glEnd()

    def _draw_vignette(self):
        glCallList(self._cached_list(("vignette", self.width, self.height), self._draw_vignette_immediate))

    def _draw_vignette_immediate(self):
        """Darkens the screen edges/corners."""
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        w, h = self.width, self.height
        steps = 6
        max_alpha = 0.4
        for i in range(steps):
            frac_out = i / steps
            frac_in = (i + 1) / steps
            alpha = max_alpha * (frac_in ** 2)
            band = min(w, h) * 0.5 * (frac_in - frac_out)
            glColor4f(0.0, 0.0, 0.0, alpha / steps * 3)
            glBegin(GL_QUADS)
            glVertex2f(0, i * (h * 0.5 / steps)); glVertex2f(w, i * (h * 0.5 / steps))
            glVertex2f(w, (i + 1) * (h * 0.5 / steps)); glVertex2f(0, (i + 1) * (h * 0.5 / steps))
            glEnd()
            glBegin(GL_QUADS)
            glVertex2f(0, h - (i + 1) * (h * 0.5 / steps)); glVertex2f(w, h - (i + 1) * (h * 0.5 / steps))
            glVertex2f(w, h - i * (h * 0.5 / steps)); glVertex2f(0, h - i * (h * 0.5 / steps))
            glEnd()
            glBegin(GL_QUADS)
            glVertex2f(i * (w * 0.5 / steps), 0); glVertex2f((i + 1) * (w * 0.5 / steps), 0)
            glVertex2f((i + 1) * (w * 0.5 / steps), h); glVertex2f(i * (w * 0.5 / steps), h)
            glEnd()
            glBegin(GL_QUADS)
            glVertex2f(w - (i + 1) * (w * 0.5 / steps), 0); glVertex2f(w - i * (w * 0.5 / steps), 0)
            glVertex2f(w - i * (w * 0.5 / steps), h); glVertex2f(w - (i + 1) * (w * 0.5 / steps), h)
            glEnd()

    # ---- weather widget -----------------------------------------------------

    def _draw_circle_2d(self, cx, cy, radius, segments=24, filled=True):
        glBegin(GL_TRIANGLE_FAN if filled else GL_LINE_LOOP)
        if filled:
            glVertex2f(cx, cy)
        for i in range(segments + 1):
            theta = 2.0 * math.pi * i / segments
            glVertex2f(cx + radius * math.cos(theta), cy + radius * math.sin(theta))
        glEnd()

    def _draw_cloud_icon(self, cx, cy, scale, color, alpha=0.9):
        glColor4f(color[0], color[1], color[2], alpha)
        for dx, dy, r in [(-0.5, 0.1, 0.55), (0.1, -0.15, 0.7), (0.7, 0.1, 0.5), (0, 0.3, 0.6)]:
            self._draw_circle_2d(cx + dx * scale, cy + dy * scale, r * scale, segments=20)

    def _condition_accent_color(self, condition):
        return {
            "sunny": (1.0, 0.75, 0.25), "partly_cloudy": (0.9, 0.8, 0.4),
            "cloudy": (0.55, 0.65, 0.75), "fog": (0.6, 0.68, 0.75),
            "rain": (0.25, 0.55, 0.9), "snow": (0.65, 0.8, 0.95),
            "storm": (0.55, 0.35, 0.85),
        }.get(condition, (0.5, 0.6, 0.7))

    def _draw_weather_icon(self, condition, cx, cy, scale, color):
        if condition == "sunny":
            glColor4f(1.0, 0.85, 0.3, 0.95)
            self._draw_circle_2d(cx, cy, 0.55 * scale, segments=28)
            glLineWidth(3.0)
            glBegin(GL_LINES)
            spin = self.elapsed * 12
            for i in range(8):
                a = math.radians(i * 45 + spin)
                x1, y1 = cx + math.cos(a) * 0.7 * scale, cy + math.sin(a) * 0.7 * scale
                x2, y2 = cx + math.cos(a) * 0.95 * scale, cy + math.sin(a) * 0.95 * scale
                glVertex2f(x1, y1); glVertex2f(x2, y2)
            glEnd()

        elif condition == "partly_cloudy":
            glColor4f(1.0, 0.85, 0.3, 0.9)
            self._draw_circle_2d(cx - 0.4 * scale, cy - 0.35 * scale, 0.4 * scale, segments=24)
            self._draw_cloud_icon(cx + 0.15 * scale, cy + 0.15 * scale, scale * 0.85, (0.75, 0.85, 0.95))

        elif condition == "cloudy":
            self._draw_cloud_icon(cx, cy, scale, (0.7, 0.8, 0.9))

        elif condition == "fog":
            glColor4f(0.7, 0.8, 0.9, 0.7)
            glLineWidth(3.0)
            for i, dy in enumerate([-0.4, -0.1, 0.2, 0.5]):
                glBegin(GL_LINE_STRIP)
                for j in range(9):
                    x = -1.0 * scale + j * 0.25 * scale + 0.15 * scale * math.sin(self.elapsed * 0.5 + i)
                    y = cy + dy * scale + math.sin(j + i) * 0.04 * scale
                    glVertex2f(cx + x, y)
                glEnd()

        elif condition == "rain":
            self._draw_cloud_icon(cx, cy - 0.25 * scale, scale * 0.85, (0.6, 0.7, 0.85))
            glColor4f(0.3, 0.65, 1.0, 0.9)
            glLineWidth(3.0)
            glBegin(GL_LINES)
            for i, dx in enumerate((-0.5, -0.1, 0.3, 0.7)):
                fall = ((self.elapsed * 1.6 + i * 0.27) % 1.0)
                y0 = cy + 0.30 * scale + fall * 0.55 * scale
                glVertex2f(cx + dx * scale, y0)
                glVertex2f(cx + dx * scale - 0.08 * scale, y0 + 0.22 * scale)
            glEnd()

        elif condition == "snow":
            self._draw_cloud_icon(cx, cy - 0.25 * scale, scale * 0.85, (0.75, 0.8, 0.9))
            glColor4f(0.9, 0.95, 1.0, 0.95)
            glLineWidth(2.5)
            for i, dx in enumerate((-0.5, -0.1, 0.3, 0.7)):
                fall = ((self.elapsed * 0.5 + i * 0.31) % 1.0)
                sway = 0.05 * scale * math.sin(self.elapsed * 2 + i * 3)
                sx = cx + dx * scale + sway
                sy = cy + 0.30 * scale + fall * 0.6 * scale
                glBegin(GL_LINES)
                for a in range(3):
                    ang = math.radians(a * 60)
                    glVertex2f(sx - math.cos(ang) * 0.1 * scale, sy - math.sin(ang) * 0.1 * scale)
                    glVertex2f(sx + math.cos(ang) * 0.1 * scale, sy + math.sin(ang) * 0.1 * scale)
                glEnd()

        elif condition == "storm":
            self._draw_cloud_icon(cx, cy - 0.3 * scale, scale * 0.85, (0.5, 0.55, 0.65))
            flicker = 0.6 + 0.4 * max(0.0, math.sin(self.elapsed * 6))
            glColor4f(1.0, 0.9, 0.2, flicker)
            glLineWidth(3.0)
            glBegin(GL_LINE_STRIP)
            for x, y in [(-0.05, 0.3), (0.15, 0.35), (-0.02, 0.55), (0.15, 0.6), (-0.1, 0.9)]:
                glVertex2f(cx + x * scale, cy + y * scale)
            glEnd()

        else:
            self._draw_cloud_icon(cx, cy, scale, (0.7, 0.8, 0.9))

    def _draw_us_map(self, x, y, w, h, highlight_key, accent_color):
        for name, (nx, ny) in US_STATE_POSITIONS.items():
            if name == highlight_key:
                continue
            glColor4f(0.35, 0.5, 0.62, 0.5)
            self._draw_circle_2d(x + nx * w, y + ny * h, 2.5)

        if highlight_key and highlight_key in US_STATE_POSITIONS:
            nx, ny = US_STATE_POSITIONS[highlight_key]
            hx, hy = x + nx * w, y + ny * h
            pulse = 0.5 + 0.5 * math.sin(self.elapsed * 4)

            glColor4f(accent_color[0], accent_color[1], accent_color[2], 0.22 + 0.1 * pulse)
            self._draw_circle_2d(hx, hy, 16 + 5 * pulse)
            glColor4f(1.0, 1.0, 1.0, 1.0)
            self._draw_circle_2d(hx, hy, 6)

            label = US_STATE_ABBREV.get(highlight_key, highlight_key[:2].upper())
            self._blit_text(self.font_small, label, hx + 11, hy - 8, color=(230, 240, 255))

    def _draw_weather_panel(self, theme_color):
        if not self.weather:
            return
        w = self.weather
        pw, ph = self.width * 0.36, self.height - 260
        px, py = self.width - pw - 40, 130
        self._draw_panel(px, py, pw, ph, theme_color, chamfer=20, fill_alpha=0.55, alpha_mult=self._materialize_progress())

        cx = px + pw / 2
        self._blit_text(self.font, w.get("location", "Unknown"), px + 24, py + 22, color=(150, 200, 230))
        self._blit_text(self.font_small, f"Updated {w.get('updated_at', '')}", px + 24, py + 44, color=(90, 130, 160))

        if self.map_highlight:
            self._draw_us_map(px + 20, py + 60, pw - 40, 140, self.map_highlight, theme_color)
        else:
            accent = self._condition_accent_color(w.get("condition", "cloudy"))
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            breathe = 0.85 + 0.15 * math.sin(self.elapsed * 1.4)
            for i in range(5, 0, -1):
                glColor4f(accent[0], accent[1], accent[2], 0.05 / i)
                self._draw_circle_2d(cx, py + 130, (60 + i * 16) * breathe, segments=32)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            self._draw_weather_icon(w.get("condition", "cloudy"), cx, py + 130, 90, theme_color)

        temp = w.get("temp_c")
        temp_str = f"{round(temp)}°C" if temp is not None else "--"
        if self.font_huge:
            surf = self.font_huge.render(temp_str, True, (220, 240, 255))
            tw = surf.get_size()[0]
            self._blit_text(self.font_huge, temp_str, cx - tw / 2, py + 210, color=(220, 240, 255))

        desc = w.get("description", "").upper()
        if self.font:
            surf = self.font.render(desc, True, (255, 255, 255))
            dw = surf.get_size()[0]
            self._blit_text(self.font, desc, cx - dw / 2, py + 275, color=(180, 220, 245))

        stat_y = py + ph - 60
        humidity = w.get("humidity")
        wind = w.get("wind_kph")
        stats = []
        if humidity is not None:
            stats.append(f"Humidity {humidity}%")
        if wind is not None:
            stats.append(f"Wind {round(wind)} km/h")
        if stats:
            line = "   |   ".join(stats)
            surf = self.font_small.render(line, True, (255, 255, 255)) if self.font_small else None
            lw = surf.get_size()[0] if surf else 0
            self._blit_text(self.font_small, line, cx - lw / 2, stat_y, color=(150, 200, 230))

    def _normalize_history(self, values):
        """Scales a value history to 0..1 for _draw_sparkline, which
        expects fractions rather than raw sensor units."""
        vals = list(values)
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            return [0.5] * len(vals)
        return [(v - lo) / (hi - lo) for v in vals]

    def _draw_telemetry_panel(self, theme_color):
        """Live Arduino/IoT dashboard: connection status, then one row
        per telemetry field (name, current value, tiny trend sparkline
        for numeric fields). Data itself comes from update_telemetry()."""
        pw = max(560, min(900, self.width - 500))
        ph = self.height - 260
        px, py = (self.width - pw) / 2, (self.height - ph) / 2 + 10
        alpha_mult = self._materialize_progress()
        self._draw_panel(px, py, pw, ph, theme_color, chamfer=20, fill_alpha=0.6, alpha_mult=alpha_mult)

        stale = self.telemetry_last_update == 0 or (time.time() - self.telemetry_last_update) > 10
        live = self.telemetry_connected and not stale
        status_color = (0.3, 1.0, 0.5) if live else (1.0, 0.35, 0.3)
        status_text = "LIVE" if live else ("NO SIGNAL" if stale and self.telemetry_last_update else "CONNECTING")
        pulse = 0.5 + 0.5 * math.sin(self.elapsed * (1.6 if live else 4.0))

        glColor4f(status_color[0], status_color[1], status_color[2], (0.6 + 0.3 * pulse) * alpha_mult)
        self._draw_circle_2d(px + 26, py + 16, 4 + pulse)
        self._blit_text(self.font_small, f"{self.telemetry_label.upper()} — {status_text}",
                         px + 38, py + 8, color=(140, 190, 220))
        glColor4f(theme_color[0], theme_color[1], theme_color[2], 0.3 * alpha_mult)
        glLineWidth(1.0)
        glBegin(GL_LINES)
        glVertex2f(px + 24, py + 34); glVertex2f(px + pw - 24, py + 34)
        glEnd()

        x, y = px + 24, py + 50
        if not self.telemetry_data:
            msg = "Waiting for the first reading..." if not stale else "No telemetry received — check the connection."
            self._blit_text(self.font, msg, x, y, color=(160, 190, 220))
            return

        bar_w = pw - 48
        row_h = 58
        max_rows = max(1, int((ph - 70) / row_h))
        items = list(self.telemetry_data.items())
        for key, value in items[:max_rows]:
            display_val = f"{value:.2f}" if isinstance(value, float) else str(value)
            self._blit_text(self.font, str(key).upper(), x, y, color=(210, 235, 255))
            vw = self.font.size(display_val)[0] if self.font else 0
            self._blit_text(self.font, display_val, x + bar_w - vw, y, color=(255, 255, 255))
            y += 26
            hist = self.telemetry_history.get(key)
            if hist and len(hist) > 1:
                self._draw_sparkline(x, y, bar_w, 20, self._normalize_history(hist), theme_color)
            y += row_h - 26
        if len(items) > max_rows:
            self._blit_text(self.font_small, f"... {len(items) - max_rows} more field(s) not shown",
                             x, y, color=(120, 150, 175))

    def _draw_hologram_stripes(self, cx, cy, theme_color):
        """Fine horizontal interference lines drifting up through the projection."""
        if self.mode in ("empty", "info", "telemetry"):
            return
        r, g, b = theme_color
        R, step = 230, 6
        y = -R + (self.elapsed * 18) % step
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glLineWidth(1.0)
        glBegin(GL_LINES)
        while y < R:
            half = math.sqrt(max(0.0, R * R - y * y))
            glColor4f(r, g, b, 0.05 * (1 - abs(y) / R))
            glVertex2f(cx - half, cy + y)
            glVertex2f(cx + half, cy + y)
            y += step
        glEnd()
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def _draw_particle_legend(self):
        if self.mode != "atom" or self.docked or self.height < 780 or not self.font_small:
            return
        x, y = 34, 520
        for label, col in (("PROTON (uud)", (1.0, 0.3, 0.25)), ("NEUTRON (udd)", (0.6, 0.7, 0.9)),
                           ("QUARKS (colour charge)", (0.3, 1.0, 0.5)), ("ELECTRON (shell colour)", (0.3, 0.65, 1.0))):
            glColor4f(col[0], col[1], col[2], 0.95)
            self._draw_circle_2d(x, y + 7, 5)
            self._blit_text(self.font_small, label, x + 14, y, color=(190, 220, 240))
            y += 20

    def _draw_hud_reticle(self, theme_color):
        """Tick ring + arcs that pulse gently (no rotation)."""
        ppu = self.height / 4.97
        cx = self.width / 2 + (self._dock_shift + self.translate_x) * ppu
        cy = self.height / 2 + 15 - self.translate_y * ppu
        r, g, b = theme_color
        spin = 0.0
        pulse = 0.5 + 0.5 * math.sin(self.elapsed * 1.5)

        glLineWidth(1.0)
        for radius in (170, 230):
            glColor4f(r, g, b, 0.07)
            self._draw_circle_2d(cx, cy, radius, segments=64, filled=False)

        glColor4f(r, g, b, 0.16 + 0.10 * pulse)
        glLineWidth(1.5)
        glBegin(GL_LINES)
        for i in range(72):
            a = math.radians(i * 5 + spin)
            length = 14 if i % 6 == 0 else 6
            glVertex2f(cx + 248 * math.cos(a), cy + 248 * math.sin(a))
            glVertex2f(cx + (248 + length) * math.cos(a), cy + (248 + length) * math.sin(a))
        glEnd()

        glColor4f(r, g, b, 0.25 + 0.15 * pulse)
        glLineWidth(2.0)
        for start in (0, 120, 240):
            glBegin(GL_LINE_STRIP)
            for j in range(21):
                a = math.radians(start - spin * 1.6 + j * 2.5)
                glVertex2f(cx + 200 * math.cos(a), cy + 200 * math.sin(a))
            glEnd()
        self._draw_hologram_stripes(cx, cy, theme_color)

    def _wrap_text(self, font, text, max_width):
        if not font:
            return [text]
        words = text.split()
        lines, current = [], ""
        for word in words:
            test = (current + " " + word).strip()
            if font.size(test)[0] <= max_width:
                current = test
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines

    def _draw_info_card(self, theme_color):
        if not self.info_card:
            return
        pw = max(500, min(800, self.width - 620))
        ph = 300
        px = (self.width - pw) / 2
        py = (self.height - ph) / 2 + 10
        alpha_mult = self._materialize_progress()
        self._draw_panel(px, py, pw, ph, theme_color, chamfer=20, fill_alpha=0.6, alpha_mult=alpha_mult)

        pulse = 0.5 + 0.5 * math.sin(self.elapsed * 2.0)
        glColor4f(theme_color[0], theme_color[1], theme_color[2], (0.5 + 0.4 * pulse) * alpha_mult)
        self._draw_circle_2d(px + 26, py + 16, 4 + pulse)
        self._blit_text(self.font_small, "AURORA RESPONSE", px + 38, py + 8, color=(140, 190, 220))
        glColor4f(theme_color[0], theme_color[1], theme_color[2], 0.3 * alpha_mult)
        glLineWidth(1.0)
        glBegin(GL_LINES)
        glVertex2f(px + 24, py + 34); glVertex2f(px + pw - 24, py + 34)
        glEnd()

        x, y = px + 24, py + 46
        self._blit_text(self.font_small, "YOU ASKED", x, y, color=(90, 130, 160))
        y += 18
        for line in self._wrap_text(self.font_small, self.info_card["question"], pw - 48)[:2]:
            self._blit_text(self.font_small, line, x, y, color=(140, 180, 210))
            y += 16

        y += 14
        self._blit_text(self.font_small, "AURORA", x, y, color=(90, 130, 160))
        y += 22

        a_lines = self._wrap_text(self.font, self.info_card["answer"], pw - 48)
        max_lines = max(1, int((py + ph - 20 - y) // 22))
        for line in a_lines[:max_lines]:
            self._blit_text(self.font, line, x, y, color=(210, 235, 255))
            y += 22
        if len(a_lines) > max_lines:
            self._blit_text(self.font_small, "...", x, y, color=(120, 150, 175))

    def _pill_width(self, text):
        if not self.font_small:
            return 90
        tw, _ = self.font_small.size(text)
        return tw + 10 * 2 + 8

    def _draw_idle_hero(self, theme_color):
        """Home screen shown before any content is loaded."""
        cx, cy = self.width / 2, self.height / 2 + 15
        r, g, b = theme_color
        pulse = 0.5 + 0.5 * math.sin(self.elapsed * 1.1)

        for radius in (95, 135, 175):
            glColor4f(r, g, b, 0.14)
            glLineWidth(1.0)
            self._draw_circle_2d(cx, cy, radius, segments=72, filled=False)

        glColor4f(r, g, b, 0.30)
        glLineWidth(1.4)
        glBegin(GL_LINES)
        for i in range(48):
            a = math.radians(i * 7.5)
            length = 10 if i % 6 == 0 else 5
            glVertex2f(cx + 175 * math.cos(a), cy + 175 * math.sin(a))
            glVertex2f(cx + (175 + length) * math.cos(a), cy + (175 + length) * math.sin(a))
        glEnd()

        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        sweep = self.elapsed * 50
        glBegin(GL_TRIANGLES)
        for i in range(24):
            a0 = math.radians(sweep - i * 2.2)
            a1 = math.radians(sweep - (i + 1) * 2.2)
            glColor4f(r, g, b, 0.16 * (1 - i / 24))
            glVertex2f(cx, cy)
            glVertex2f(cx + 135 * math.cos(a0), cy + 135 * math.sin(a0))
            glVertex2f(cx + 135 * math.cos(a1), cy + 135 * math.sin(a1))
        glEnd()
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        for i, base_r in enumerate((36, 54)):
            radius = base_r + pulse * 6
            glColor4f(r, g, b, (0.28 - i * 0.08) * (0.6 + 0.4 * pulse))
            self._draw_circle_2d(cx, cy, radius, segments=48)
        glColor4f(r, g, b, 0.9)
        self._draw_circle_2d(cx, cy, 5, segments=20)

        title_font = self.font_wordmark or self.font_big
        if title_font:
            title = "AURORA"
            tw = title_font.size(title)[0]
            self._blit_text(title_font, title, cx - tw / 2, cy - 205, color=(190, 225, 255))
        if self.font_small:
            hint = 'say "Aurora" to begin'
            hw = self.font_small.size(hint)[0]
            self._blit_text(self.font_small, hint, cx - hw / 2, cy + 192, color=(120, 165, 195))

        chip_texts = ["VOICE READY", "VISION READY", "HOLOGRAM READY"]
        gap = 14
        widths = [self._pill_width(t) for t in chip_texts]
        start_x = cx - (sum(widths) + gap * (len(widths) - 1)) / 2
        for text, w in zip(chip_texts, widths):
            self._draw_pill_label(start_x, cy + 218, text, accent=theme_color)
            start_x += w + gap

    def _draw_dashboard(self, theme_color):
        self._begin_ortho()
        self._draw_background_grid()
        self._draw_hud_reticle(theme_color)
        self._draw_edge_rulers(theme_color)
        if self.mode == "empty":
            self._draw_idle_hero(theme_color)
        if self.mode == "info":
            self._draw_info_card(theme_color)
        if self.mode == "network":
            self._draw_network_labels()
        if self.mode == "solar_system":
            self._draw_planet_labels()
        if self.mode == "constellation":
            self._draw_constellation_labels()
        if self.mode == "satellite":
            earth_renderer.draw_labels(self)
        self._draw_top_bar(theme_color)
        if "system" not in self.hidden_panels:
            self._draw_system_panel(theme_color)
        if "log" not in self.hidden_panels:
            self._draw_event_log()
        if "readout" not in self.hidden_panels:
            self._draw_info_panel(theme_color)
            self._draw_particle_legend()
        self._draw_weather_panel(theme_color)
        if self.mode == "telemetry":
            self._draw_telemetry_panel(theme_color)
        self._draw_bottom_bar(theme_color)
        for fn in self.overlays:
            fn(theme_color)
        self._draw_scanlines()
        self._draw_corner_brackets()
        self._draw_vignette()
        self._end_ortho()

    # ---- main render ------------------------------------------------------

    def render(self, pinch_amount=0.0):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self._planet_label_positions = []

        self._begin_ortho()
        if self.background_texture is not None:
            self._draw_background_image()
            self._draw_starfield()
        else:
            self._draw_nebula()
            self._draw_starfield()
            self._draw_aurora_background()
        self._end_ortho()

        base_color = {
            "listening": COLOR_LISTENING,
            "speaking": COLOR_SPEAKING,
        }.get(self.state, self._current_theme_color())
        if self.mode == "solar_system":
            base_color = (1.0, 0.75, 0.2)  # sunlight tint regardless of theme

        pulse = 0.5 + 0.5 * math.sin(self.pulse_phase)
        brightness = (0.6 + 0.4 * pulse + pinch_amount * 0.3) * self.brightness

        glitching = self._glitch > 0
        if glitching:
            brightness *= random.uniform(0.35, 1.0)

        t = self.flash_intensity
        color = tuple(base_color[i] * (1 - t) + self.flash_color[i] * t for i in range(3))

        hx = self.translate_x + self._dock_shift

        # projector base: plate, light beam, materialize shockwave — fixed
        # to the display (doesn't rotate with the hand), but follows dock/pan
        if self.mode not in ("empty", "info", "network", "telemetry"):
            glPushMatrix()
            glTranslatef(hx, self.translate_y, 0.0)
            self._draw_base_plate(color, brightness * 0.7)
            self._draw_projector_beam(color, brightness)
            self._draw_materialize_wave(color)
            glPopMatrix()

        glPushMatrix()
        glTranslatef(hx + (random.uniform(-0.04, 0.04) if glitching else 0.0), self.translate_y, 0.0)
        glRotatef(self.rotation_x, 1, 0, 0)
        glRotatef(self.rotation_y, 0, 1, 0)
        glRotatef(self.roll, 0, 0, 1)

        glLineWidth(2.0)
        materialize_ease = self._materialize_progress()
        scale = (1.0 + pinch_amount * 0.15) * self.zoom * materialize_ease

        # sweeping scan band through the hologram
        if self.mode in ("atom", "solar_system", "demo", "shape", "satellite", "molecule"):
            glPushMatrix()
            glScalef(scale, scale, scale)
            self._draw_scan_band(color, brightness)
            glPopMatrix()

        if self.mode == "shape":
            glPushMatrix()
            glScalef(scale, scale, scale)
            glRotatef(25, 1, 0, 0)
            glRotatef(35, 0, 1, 0)
            self._draw_shape_layers(color, brightness)
            glPopMatrix()
        elif self.mode == "molecule":
            glPushMatrix()
            glScalef(scale, scale, scale)
            glRotatef(20, 1, 0, 0)
            glRotatef(30, 0, 1, 0)
            self._draw_molecule(brightness)
            glPopMatrix()
        elif self.mode == "graph":
            glPushMatrix()
            glScalef(scale, scale, scale)
            self._draw_graph(color, brightness)
            glPopMatrix()
        elif self.mode == "physics":
            glPushMatrix()
            glScalef(scale, scale, scale)
            self._draw_physics(color, brightness)
            glPopMatrix()
        elif self.mode == "constellation":
            glPushMatrix()
            glScalef(scale, scale, scale)
            proj = glGetDoublev(GL_PROJECTION_MATRIX)
            vp = glGetIntegerv(GL_VIEWPORT)
            self._draw_constellation(proj, vp)
            glPopMatrix()
        elif self.mode == "network":
            # No extra push/pop here — _draw_network needs the modelview
            # matrix exactly as it is right now so gluProject reports
            # correct screen positions for the text labels.
            self._draw_network(color, brightness, scale)
        else:
            proj = vp = None
            if self.mode == "solar_system":
                proj = glGetDoublev(GL_PROJECTION_MATRIX)
                vp = glGetIntegerv(GL_VIEWPORT)

            for idx, orbit in enumerate(self.orbits):
                is_selected = (idx == self.selected_index)
                glPushMatrix()
                glRotatef(orbit["tilt"], 1, 1, 0)
                glScalef(scale, scale, scale)

                if self.mode == "atom" and "shell" in orbit:
                    shell_color = SHELL_COLORS[orbit["shell"] % len(SHELL_COLORS)]
                    ring_color = tuple(c * brightness for c in shell_color)
                elif self.mode in ("solar_system", "satellite") and "color" in orbit:
                    ring_color = tuple(c * brightness for c in orbit["color"])
                else:
                    ring_color = (color[0] * brightness, color[1] * brightness, color[2] * brightness)

                path_alpha = 1.0 if is_selected else 0.6
                node_r = orbit.get("size", 0.07)
                self._draw_glow_ring(orbit["radius"], *ring_color, passes=3)
                glColor4f(*ring_color, path_alpha)
                self._draw_ring(orbit["radius"])

                for phase in orbit["electrons"]:
                    angle = math.radians(phase)
                    nx = orbit["radius"] * math.cos(angle)
                    ny = orbit["radius"] * math.sin(angle)

                    self._draw_orbit_trail(orbit["radius"], phase, orbit["speed"], ring_color, path_alpha)

                    glColor4f(*ring_color, path_alpha)
                    glBegin(GL_LINES)
                    glVertex3f(0, 0, 0)
                    glVertex3f(nx, ny, 0)
                    glEnd()

                    glPushMatrix()
                    glTranslatef(nx, ny, 0)
                    if is_selected:
                        sel_r = node_r * 1.3 if "size" in orbit else 0.09
                        self._draw_glow_fan(sel_r, 1.0, 1.0, 1.0, passes=3)
                        self._draw_ball(sel_r + 0.02 * pulse, (1.0, 1.0, 1.0))
                        glColor4f(1.0, 1.0, 1.0, 0.9)
                        glBegin(GL_LINE_LOOP)
                        for i in range(4):
                            a = math.radians(45 + i * 90)
                            glVertex3f((sel_r + 0.07) * math.cos(a), (sel_r + 0.07) * math.sin(a), 0)
                        glEnd()
                    else:
                        nc = tuple(min(1.0, c + 0.2) for c in ring_color)
                        self._draw_glow_fan(node_r, *nc, passes=2)
                        self._draw_ball(node_r, nc)

                    # Saturn's rings
                    if orbit.get("label") == "Saturn":
                        glPushMatrix()
                        glRotatef(70, 1, 0, 0)
                        glColor4f(0.9, 0.8, 0.6, 0.8)
                        glLineWidth(1.5)
                        for rr in (1.7, 2.0, 2.3):
                            self._draw_ring(node_r * rr, segments=32)
                        glLineWidth(2.0)
                        glPopMatrix()

                    if proj is not None and "label" in orbit:
                        try:
                            mv = glGetDoublev(GL_MODELVIEW_MATRIX)
                            sx, sy, sz = gluProject(0.0, 0.0, 0.0, mv, proj, vp)
                            if 0 <= sz <= 1:
                                self._planet_label_positions.append(
                                    (sx, self.height - sy, orbit["label"], orbit.get("color", (1.0, 0.8, 0.5))))
                        except Exception:
                            pass
                    glPopMatrix()

                glPopMatrix()

            if self.mode == "solar_system":
                self._draw_asteroid_belt(scale, brightness)

        if self.mode not in ("shape", "empty", "info", "network", "molecule", "graph", "physics",
                             "constellation", "telemetry"):
            glPushMatrix()
            glScalef(scale, scale, scale)
            self._draw_sweep_arc(1.9)
            core_color = (min(1.0, color[0] * brightness + 0.3),
                          min(1.0, color[1] * brightness + 0.3),
                          min(1.0, color[2] * brightness + 0.3))
            if self.mode == "atom":
                self._draw_nucleus_particles(self.protons, self.neutrons, brightness)
            elif self.mode == "solar_system":
                self._draw_sun(brightness)
            elif self.mode == "satellite":
                self._draw_earth_core(brightness)
            else:
                core_radius = 0.14 + 0.05 * pulse
                self._draw_glow_fan(core_radius, *core_color, passes=5)
                glColor4f(*core_color, 1.0)
                self._draw_node_fan(core_radius)
            glPopMatrix()

        glPopMatrix()

        self._draw_dashboard(color)
        pygame.display.flip()

    def close(self):
        pygame.quit()
