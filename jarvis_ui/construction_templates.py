"""
Parametric construction templates: engineering assemblies and scientific visualizations as plain part dicts.

No rendering, registry or AI code here. build(key, subject, detail) returns {"parts": [...], "info": {...}} which
procedural_construction validates like any other model.

Accuracy rule: fidelity is "reference" only where the geometry or counts come from published values (named in
"source"). Everything else is "illustrative". Display sizes are never to scale.
"""
import math
import re

RING_LINE = 0.96     # a ring part's centre line, as a share of its half width (procedural_construction.RING_RADIUS)

# planet: (name, distance from Sun in 10^6 km, orbital period in days, diameter in km, material)
# Source: NASA NSSDC Planetary Fact Sheet (https://nssdc.gsfc.nasa.gov/planetary/factsheet/)
PLANETS = (("mercury", 57.9, 88.0, 4879, "metal"), ("venus", 108.2, 224.7, 12104, "gold"),
           ("earth", 149.6, 365.2, 12756, "blue"), ("mars", 228.0, 687.0, 6792, "rock"),
           ("jupiter", 778.5, 4331.0, 142984, "gold"), ("saturn", 1432.0, 10747.0, 120536, "gold"),
           ("uranus", 2867.0, 30589.0, 51118, "coolant"), ("neptune", 4515.0, 59800.0, 49528, "blue"))

# symbol: (protons, neutrons of the most common isotope, electron shells)
ELEMENTS = {"hydrogen": (1, 0, (1,)), "helium": (2, 2, (2,)), "lithium": (3, 4, (2, 1)), "beryllium": (4, 5, (2, 2)),
            "boron": (5, 6, (2, 3)), "carbon": (6, 6, (2, 4)), "nitrogen": (7, 7, (2, 5)), "oxygen": (8, 8, (2, 6)),
            "fluorine": (9, 10, (2, 7)), "neon": (10, 10, (2, 8)), "sodium": (11, 12, (2, 8, 1)),
            "magnesium": (12, 12, (2, 8, 2)), "aluminium": (13, 14, (2, 8, 3)), "silicon": (14, 14, (2, 8, 4)),
            "phosphorus": (15, 16, (2, 8, 5)), "sulfur": (16, 16, (2, 8, 6)), "chlorine": (17, 18, (2, 8, 7)),
            "argon": (18, 22, (2, 8, 8)), "potassium": (19, 20, (2, 8, 8, 1)), "calcium": (20, 20, (2, 8, 8, 2))}


def _tetrahedron(length):
    u = length / math.sqrt(3)
    return [(u, u, u), (u, -u, -u), (-u, u, -u), (-u, -u, u)]


def _bent(length, angle):
    a = math.radians(angle / 2)
    return [(s * length * math.sin(a), -length * math.cos(a), 0.0) for s in (1, -1)]


def _pyramidal(length, angle):
    """Three equal bonds with the given H-N-H angle, symmetric about -y."""
    c = math.cos(math.radians(angle))
    tilt = math.acos(math.sqrt((2 * c + 1) / 3))                       # angle between each bond and -y
    return [(length * math.sin(tilt) * math.cos(k * 2 * math.pi / 3), -length * math.cos(tilt),
             length * math.sin(tilt) * math.sin(k * 2 * math.pi / 3)) for k in range(3)]


# name: (central element, outer element, outer positions in angstrom). Standard gas-phase experimental geometries.
MOLECULES = {"water": ("oxygen", "hydrogen", _bent(0.958, 104.48)),
             "methane": ("carbon", "hydrogen", _tetrahedron(1.087)),
             "ammonia": ("nitrogen", "hydrogen", _pyramidal(1.012, 106.7)),
             "carbon dioxide": ("carbon", "oxygen", [(1.162, 0.0, 0.0), (-1.162, 0.0, 0.0)])}
_ATOM_STYLE = {"hydrogen": ("white", 0.34), "oxygen": ("red", 0.55), "carbon": ("dark", 0.55), "nitrogen": ("blue", 0.55)}


def part(name, prim, pos, size, rot=(0, 0, 0), group="", parent="", material="", info="", anim=None, extra=False):
    """extra=True marks fine detail that the low detail level leaves out."""
    d = {"name": name, "prim": prim, "pos": tuple(pos), "size": size, "rot": tuple(rot), "group": group,
         "parent": parent, "material": material, "info": info, "_extra": extra}
    if anim:
        d["anim"] = anim
    return d


def spin(axis, speed):
    return {"type": "spin", "axis": axis, "speed": speed}


def _bar(name, a, b, thickness, **kw):
    """A box strut from point a to point b."""
    d = tuple(b[i] - a[i] for i in range(3))
    length = math.sqrt(sum(v * v for v in d))
    # renderer order is y then z, so solve for that order
    yaw = -math.degrees(math.asin(d[2] / length))
    pitch = math.degrees(math.atan2(d[1], d[0]))
    mid = tuple((a[i] + b[i]) / 2 for i in range(3))
    return part(name, "box", mid, (length, thickness, thickness), (0, yaw, pitch), **kw)


SIDES = (("left", -1), ("right", 1))


# ------------------------------------------------------------------------------------------------ spacecraft
def mars_rover(subject):
    p = [part("chassis", "box", (0, 0.05, 0), (1.5, 0.28, 0.85), group="body", material="metal",
              info="Warm electronics box; every other system mounts to it."),
         part("deck", "box", (0, 0.22, 0), (1.55, 0.05, 0.9), group="body", info="Top plate carrying mast and antennas."),
         part("mast", "cylinder", (0.45, 0.6, 0.2), (0.09, 0.72, 0.09), group="mast", info="Raises the cameras above the deck."),
         part("camera head", "box", (0.45, 1.02, 0.2), (0.2, 0.14, 0.36), group="mast", info="Sits on top of the mast."),
         part("camera left", "sphere", (0.57, 1.02, 0.09), 0.09, group="mast", material="blue"),
         part("camera right", "sphere", (0.57, 1.02, 0.31), 0.09, group="mast", material="blue"),
         part("high gain antenna", "cylinder", (-0.15, 0.45, 0.25), (0.34, 0.04, 0.34), (0, 0, -35), group="communications",
              material="gold", info="Dish for direct communication."),
         part("antenna stem", "cylinder", (-0.15, 0.33, 0.25), (0.04, 0.2, 0.04), group="communications"),
         part("power source", "cylinder", (-0.98, 0.2, 0), (0.3, 0.55, 0.3), (0, 0, 55), group="power", material="dark",
              info="Rear-mounted generator that feeds the chassis."),
         part("arm shoulder", "sphere", (0.8, 0.0, -0.25), 0.16, group="robotic arm"),
         part("arm upper", "box", (0.25, 0.05, 0), (0.5, 0.07, 0.07), (0, 0, 12), group="robotic arm", parent="arm shoulder"),
         part("arm forearm", "box", (0.2, -0.2, 0), (0.07, 0.4, 0.07), group="robotic arm", parent="arm upper"),
         part("instrument turret", "box", (0, -0.25, 0), (0.18, 0.14, 0.18), group="robotic arm", parent="arm forearm",
              material="gold", info="Tool end of the arm.")]
    for side, s in SIDES:
        z = 0.64 * s
        pivot, mid = (0.1, -0.1, z), (-0.45, -0.33, z)
        p += [part(f"suspension pivot {side}", "sphere", pivot, 0.12, group="suspension", material="gold",
                   info="Rocker pivot joining the suspension to the chassis."),
              _bar(f"rocker {side}", pivot, (0.85, -0.5, z), 0.07, group="suspension", material="metal",
                   info="Links the pivot to the front wheel."),
              _bar(f"rocker rear {side}", pivot, mid, 0.07, group="suspension", material="metal",
                   info="Links the pivot to the bogie."),
              _bar(f"bogie middle {side}", mid, (-0.05, -0.55, z), 0.06, group="suspension", material="metal"),
              _bar(f"bogie rear {side}", mid, (-0.9, -0.55, z), 0.06, group="suspension", material="metal")]
        for where, x in (("front", 0.85), ("middle", -0.05), ("rear", -0.9)):
            name = f"wheel {where} {side}"
            p += [part(name, "cylinder", (x, -0.62, 0.82 * s), (0.46, 0.22, 0.46), (90, 0, 0), group="wheels",
                       material="dark", info="Driven wheel carried by the suspension."),
                  part(f"hub {where} {side}", "box", (0, 0.12 * s, 0), (0.2, 0.03, 0.05), group="wheels", parent=name,
                       extra=True)]
    return p, {"category": "satellites and spacecraft", "summary": "Six-wheeled rover with a rocker-bogie style suspension."}


def satellite(subject):
    p = [part("bus", "box", (0, 0, 0), (0.6, 0.75, 0.6), group="structure", material="gold",
              info="Central body; holds power, computing and attitude control."),
         part("dish", "cylinder", (0, 0.62, 0), (0.75, 0.05, 0.75), group="communications", material="white",
              info="High gain antenna pointing at the ground station."),
         part("dish feed", "pyramid", (0, 0.82, 0), (0.1, 0.18, 0.1), (180, 0, 0), group="communications"),
         part("feed mast", "cylinder", (0, 0.5, 0), (0.05, 0.22, 0.05), group="communications"),
         part("sensor", "cylinder", (0, -0.52, 0), (0.28, 0.3, 0.28), group="payload", material="blue",
              info="Earth-facing instrument."),
         part("thruster left", "pyramid", (-0.18, -0.46, 0.2), (0.12, 0.16, 0.12), group="propulsion", material="metal"),
         part("thruster right", "pyramid", (0.18, -0.46, 0.2), (0.12, 0.16, 0.12), group="propulsion", material="metal"),
         part("whip antenna", "cylinder", (0.22, 0.6, -0.22), (0.02, 0.5, 0.02), group="communications", extra=True)]
    for side, s in SIDES:
        p.append(part(f"solar boom {side}", "cylinder", (0.45 * s, 0, 0), (0.05, 0.32, 0.05), (0, 0, 90), group="solar arrays"))
        for i in range(3):
            p.append(part(f"solar array {side} {i + 1}", "box", ((0.81 + i * 0.42) * s, 0, 0), (0.38, 0.62, 0.04),
                          group="solar arrays", material="blue", info="Converts sunlight to power for the bus."))
    return p, {"category": "satellites and spacecraft", "summary": "Generic communications satellite."}


def space_station(subject):
    p = [part("core module", "cylinder", (0, 0, 0), (0.42, 1.3, 0.42), (0, 0, 90), group="modules", material="white",
              info="Central pressurised module; everything docks to it."),
         part("lab module", "cylinder", (0.95, 0, 0), (0.34, 0.55, 0.34), (0, 0, 90), group="modules"),
         part("habitat module", "cylinder", (-0.95, 0, 0), (0.34, 0.55, 0.34), (0, 0, 90), group="modules"),
         part("docking port", "ring", (1.32, 0, 0), (0.3, 0.12, 0.3), (0, 0, 90), group="docking", material="gold"),
         part("cupola", "sphere", (0, -0.3, 0), (0.28, 0.22, 0.28), group="modules", material="glass"),
         part("habitat ring", "ring", (0, 0, 0), (2.0, 0.22, 2.0), (0, 0, 90), group="habitat ring", material="metal",
              anim=spin("y", 18), info="Conceptual rotating ring; no station like this has flown."),
         part("truss", "box", (0, 0.38, 0), (0.1, 0.1, 2.5), group="truss", info="Carries the solar arrays."),
         part("truss mount", "box", (0, 0.27, 0), (0.12, 0.16, 0.12), group="truss")]
    for side, s in SIDES:
        for where, x in (("front", 0.3), ("rear", -0.3)):
            p.append(part(f"solar array {where} {side}", "box", (x, 0.38, 1.25 * s), (0.48, 0.03, 0.7),
                          group="solar arrays", material="blue", info="Mounted at the end of the truss."))
        p.append(part(f"spoke {side}", "cylinder", (0, 0, 0.57 * s), (0.06, 0.74, 0.06), (90, 0, 0), group="habitat ring",
                      extra=True))
    return p, {"category": "satellites and spacecraft", "summary": "Conceptual miniature space station."}


# ------------------------------------------------------------------------------------------------ engineering
def engine(subject):
    p = [part("engine block", "box", (0, 0.2, 0), (1.9, 0.8, 0.62), group="block", material="glass",
              info="Shown translucent so the internal parts stay visible."),
         part("cylinder head", "box", (0, 0.85, 0), (1.9, 0.22, 0.62), group="block", material="glass"),
         part("oil pan", "box", (0, -0.9, 0), (1.7, 0.2, 0.55), group="block", material="dark"),
         part("crankshaft", "cylinder", (0, -0.55, 0), (0.14, 2.1, 0.14), (0, 0, 90), group="rotating assembly",
              material="metal", anim=spin("y", 180), info="Turns piston motion into rotation."),
         part("flywheel", "cylinder", (1.16, -0.55, 0), (0.62, 0.12, 0.62), (0, 0, 90), group="rotating assembly",
              material="dark", anim=spin("y", 180), info="Fixed to the end of the crankshaft."),
         part("camshaft", "cylinder", (0, 1.07, 0), (0.1, 1.85, 0.1), (0, 0, 90), group="valve train", material="gold",
              anim=spin("y", 90), info="Turns at half crankshaft speed to open the valves.")]
    # inline-four: pistons 1 and 4 move together, opposite to 2 and 3
    for i, (x, phase) in enumerate(((-0.69, 0), (-0.23, 180), (0.23, 180), (0.69, 0)), start=1):
        move = {"type": "slide", "axis": "y", "speed": 180, "amount": 0.16, "phase": phase}
        p += [part(f"cylinder liner {i}", "cylinder", (x, 0.35, 0), (0.38, 0.7, 0.38), group="cylinders", material="glass"),
              part(f"piston {i}", "cylinder", (x, 0.3, 0), (0.33, 0.24, 0.33), group="pistons", material="metal",
                   anim=move, info="Slides in its cylinder and drives the crankshaft through a connecting rod."),
              part(f"connecting rod {i}", "box", (x, -0.14, 0), (0.07, 0.65, 0.07), group="connecting rods",
                   material="gold", anim=move, info="Joins the piston to the crankshaft (pivoting not simulated)."),
              part(f"valve {i}", "cylinder", (x, 0.82, 0), (0.1, 0.3, 0.1), group="valve train", material="red")]
    return p, {"category": "mechanical systems",
               "summary": "Inline four-cylinder piston engine with simplified motion."}


def gear_train(subject):
    p = []
    for name, x, radius, teeth, speed, mat in (("drive gear", -0.68, 0.6, 12, 60, "gold"),
                                               ("driven gear", 0.42, 0.4, 8, -90, "metal")):
        p.append(part(name, "cylinder", (x, 0, 0), (2 * radius, 0.2, 2 * radius), (90, 0, 0), group="gears",
                      material=mat, anim=spin("y", speed), info=f"{teeth} teeth. Speed ratio is the inverse tooth ratio."))
        for k in range(teeth):
            a = 2 * math.pi * k / teeth
            p.append(part(f"{name} tooth {k + 1}", "box", ((radius + 0.04) * math.cos(a), 0, (radius + 0.04) * math.sin(a)),
                          (0.1, 0.18, 0.09), (0, -math.degrees(a), 0), group="gears", parent=name, material=mat))
        p.append(part(f"{name} axle", "cylinder", (x, 0, 0), (0.12, 0.6, 0.12), (90, 0, 0), group="axles"))
    p.append(part("base plate", "box", (-0.15, 0, -0.35), (2.3, 1.5, 0.06), group="frame", material="dark"))
    return p, {"category": "engineering assemblies", "summary": "Two meshing spur gears with a 12 to 8 tooth ratio."}


def reactor(subject):
    p = [part("containment building", "ring", (0, -1.45, 0), (2.4, 0.16, 2.4), group="containment", material="dark",
              info="Base outline of the containment structure that encloses the whole primary system."),
         part("reactor vessel", "cylinder", (-0.55, -0.35, 0), (0.85, 1.45, 0.85), group="reactor vessel", material="glass",
              info="Pressure vessel holding the core and circulating coolant."),
         part("vessel head", "sphere", (-0.55, 0.45, 0), (0.85, 0.35, 0.85), group="reactor vessel", material="glass"),
         part("steam generator", "cylinder", (0.75, 0.05, 0), (0.6, 1.7, 0.6), group="steam generator", material="metal",
              info="Passes heat from primary coolant to a separate secondary water loop."),
         part("pressurizer", "cylinder", (0.1, 0.35, -0.75), (0.3, 0.85, 0.3), group="primary loop", material="metal",
              info="Keeps the primary coolant pressurised so it does not boil."),
         part("pressurizer line", "box", (0.1, -0.12, -0.45), (0.07, 0.07, 0.6), group="primary loop", material="coolant"),
         _bar("hot leg", (-0.15, -0.1, 0), (0.5, -0.1, 0), 0.16, group="primary loop", material="energy",
              info="Hot coolant flows from the vessel to the steam generator."),
         _bar("cold leg pipe", (0.75, -0.95, 0), (0.1, -0.95, 0.35), 0.14, group="primary loop", material="coolant",
              info="Cooled water returns through the pump."),
         part("coolant pump", "sphere", (0.1, -0.95, 0.35), 0.34, group="primary loop", material="blue",
              info="Drives coolant back into the reactor vessel."),
         _bar("cold leg return", (0.1, -0.95, 0.35), (-0.35, -0.65, 0.15), 0.14, group="primary loop", material="coolant"),
         _bar("steam line", (0.75, 0.95, 0), (1.45, 1.15, 0), 0.12, group="secondary loop", material="white",
              info="Secondary steam leaves for the turbine (not modelled)."),
         _bar("feedwater line", (1.45, -0.45, 0), (1.05, -0.45, 0), 0.1, group="secondary loop", material="coolant")]
    for i, (dx, dz) in enumerate(((-0.17, -0.17), (0.17, -0.17), (-0.17, 0.17), (0.17, 0.17), (0, 0)), start=1):
        p += [part(f"fuel assembly {i}", "box", (-0.55 + dx, -0.55, dz), (0.13, 0.65, 0.13), group="core", material="energy",
                   info="Holds fuel rods; fission here heats the coolant.", extra=i == 5),
              part(f"control rod {i}", "cylinder", (-0.55 + dx, 0.12, dz), (0.05, 0.6, 0.05), group="control rods",
                   material="dark", info="Absorbs neutrons; lowering rods reduces the reaction.", extra=i == 5),
              part(f"drive mechanism {i}", "cylinder", (-0.55 + dx, 0.78, dz), (0.07, 0.35, 0.07), group="control rods",
                   extra=True)]
    return p, {"category": "engineering assemblies",
               "summary": "Educational schematic of a pressurised water reactor. Not an engineering design."}


# ------------------------------------------------------------------------------------------------ anatomy
def heart(subject):
    def chamber(name, pos, size, mat, info):
        return part(name, "sphere", pos, size, group="chambers", material=mat, info=info,
                    anim={"type": "pulse", "speed": 420, "amount": 0.07,
                          "phase": 90 if "atrium" in name else 0})
    # anterior view: the patient's right side is on the viewer's left (-x)
    p = [chamber("right atrium", (-0.48, 0.18, 0), (0.62, 0.55, 0.55), "blue",
                 "Receives blood from both venae cavae; empties through the tricuspid valve."),
         chamber("left atrium", (0.4, 0.28, -0.22), (0.55, 0.45, 0.45), "red",
                 "Receives oxygenated blood from the pulmonary veins; empties through the mitral valve."),
         chamber("right ventricle", (-0.28, -0.45, 0.14), (0.66, 0.82, 0.58), "blue",
                 "Pumps blood through the pulmonary valve into the pulmonary trunk."),
         chamber("left ventricle", (0.34, -0.5, -0.04), (0.66, 0.98, 0.62), "red",
                 "Pumps blood through the aortic valve into the aorta; has the thickest wall."),
         part("septum", "box", (0.04, -0.46, 0.03), (0.07, 0.78, 0.4), (0, 0, 6), group="walls", material="gold",
              info="Separates the right and left ventricles."),
         part("tricuspid valve", "ring", (-0.42, -0.11, 0.07), (0.28, 0.07, 0.28), group="valves", material="white",
              info="Between right atrium and right ventricle."),
         part("mitral valve", "ring", (0.38, 0.03, -0.14), (0.28, 0.07, 0.28), group="valves", material="white",
              info="Between left atrium and left ventricle."),
         part("pulmonary valve", "ring", (-0.13, 0.04, 0.24), (0.2, 0.05, 0.2), group="valves", material="white",
              info="Between right ventricle and pulmonary trunk."),
         part("aortic valve", "ring", (0.1, 0.05, 0), (0.2, 0.05, 0.2), group="valves", material="white",
              info="Between left ventricle and aorta."),
         _bar("ascending aorta", (0.1, 0.05, 0), (0.0, 0.88, 0), 0.22, group="great vessels", material="red",
              info="Carries blood from the left ventricle to the body."),
         _bar("aortic arch", (0.0, 0.88, 0), (0.45, 0.95, -0.25), 0.2, group="great vessels", material="red"),
         _bar("descending aorta", (0.45, 0.95, -0.25), (0.5, -0.1, -0.5), 0.17, group="great vessels", material="red"),
         _bar("pulmonary trunk", (-0.13, 0.04, 0.24), (0.1, 0.58, 0.18), 0.2, group="great vessels", material="blue",
              info="Carries blood from the right ventricle to the lungs."),
         _bar("pulmonary artery left", (0.1, 0.58, 0.18), (0.78, 0.65, -0.05), 0.12, group="great vessels", material="blue"),
         _bar("pulmonary artery right", (0.1, 0.58, 0.18), (-0.78, 0.6, -0.3), 0.12, group="great vessels", material="blue"),
         _bar("superior vena cava", (-0.55, 0.4, 0), (-0.55, 1.15, 0), 0.18, group="great vessels", material="blue",
              info="Returns blood from the upper body to the right atrium."),
         _bar("inferior vena cava", (-0.55, -0.05, -0.18), (-0.55, -0.95, -0.25), 0.19, group="great vessels",
              material="blue", info="Returns blood from the lower body to the right atrium.")]
    for k, (y, z) in enumerate(((0.38, -0.35), (0.2, -0.38)), start=1):
        p += [_bar(f"pulmonary vein left {k}", (0.55, y, z), (1.05, y + 0.05, z), 0.08, group="great vessels",
                   material="red", info="Returns blood from the left lung to the left atrium.", extra=k == 2),
              _bar(f"pulmonary vein right {k}", (0.2, y, z - 0.08), (-0.95, y + 0.05, z - 0.18), 0.08,
                   group="great vessels", material="red", info="Returns blood from the right lung to the left atrium.",
                   extra=k == 2)]
    return p, {"category": "human anatomy",
               "summary": "Four chambers, four valves and great vessels. Shapes and positions are simplified."}


# ------------------------------------------------------------------------------------------------ chemistry and physics
def atom(subject):
    element = next((e for e in ELEMENTS if re.search(rf"\b{e}\b", subject)), "carbon")
    protons, neutrons, shells = ELEMENTS[element]
    p, total = [], protons + neutrons
    for i in range(total):                                            # Fibonacci sphere packing of the nucleons
        y = 1 - 2 * (i + 0.5) / total
        r, a = math.sqrt(1 - y * y), i * math.pi * (3 - math.sqrt(5))
        radius = 0.075 * total ** (1 / 3)
        is_p = (i * protons) // total != ((i + 1) * protons) // total  # spread protons evenly among neutrons
        p.append(part(f"{'proton' if is_p else 'neutron'} {i + 1}", "sphere",
                      (radius * r * math.cos(a), radius * y, radius * r * math.sin(a)), 0.15, group="nucleus",
                      material="red" if is_p else "white"))
    ring_radius = {}
    for n, count in enumerate(shells, start=1):
        ring_radius[n] = 0.3 + 0.15 * n                               # at most 0.9 for four shells
        width = ring_radius[n] * 2
        p.append(part(f"shell {n}", "ring", (0, 0, 0), (width / RING_LINE, 0.03, width / RING_LINE), group="shells",
                      material="dark", info=f"Shell {n} holds {count} electron(s)."))
    k = 0
    for n, count in enumerate(shells, start=1):
        for j in range(count):
            a, k = 2 * math.pi * j / count, k + 1
            radius = ring_radius[n]
            p.append(part(f"electron {k}", "sphere", (radius * math.cos(a), 0, radius * math.sin(a)), 0.1,
                          group="electrons", material="coolant", anim={"type": "orbit", "axis": "y", "speed": 90 / n},
                          info=f"Electron in shell {n}."))
    return p, {"category": "atomic models", "source": "Counts: most common isotope; Bohr shell filling.",
               "summary": f"Bohr model of {element}: {protons} protons, {neutrons} neutrons, {protons} electrons. "
                          "Real electrons occupy orbitals, not circular orbits."}


def molecule(subject):
    name = next((m for m in sorted(MOLECULES, key=len, reverse=True) if m in subject), "water")
    center, outer, positions = MOLECULES[name]
    scale = 0.85                                                     # angstrom -> display units
    mat, size = _ATOM_STYLE[center]
    p = [part(f"{center} atom", "sphere", (0, 0, 0), size, group="atoms", material=mat, info="Central atom.")]
    for i, pos in enumerate(positions, start=1):
        end = tuple(v * scale for v in pos)
        mat, size = _ATOM_STYLE[outer]
        length = math.sqrt(sum(v * v for v in pos))
        p += [part(f"{outer} atom {i}", "sphere", end, size, group="atoms", material=mat,
                   info=f"Bonded to {center}; bond length {length:.3f} angstrom."),
              _bar(f"bond {i}", (0, 0, 0), end, 0.06, group="bonds", material="metal",
                   info=f"{center} to {outer} {i}, {length:.3f} angstrom.")]
    return p, {"category": "molecular structures", "fidelity": "reference",
               "source": "Standard experimental gas-phase geometry (see NIST CCCBDB)",
               "summary": f"{name.title()}: bond lengths and angles to scale; atom sizes are not."}


def solar_system(subject):
    lo, hi = math.log(PLANETS[0][1]), math.log(PLANETS[-1][1])
    p = [part("sun", "sphere", (0, 0, 0), 0.34, group="star", material="energy", info="Central star.")]
    for i, (name, dist, period, diameter, mat) in enumerate(PLANETS):
        radius = 0.3 + 0.9 * (math.log(dist) - lo) / (hi - lo)
        angle = i * 2.4
        p += [part(f"{name} orbit path", "ring", (0, 0, 0), (radius * 2 / RING_LINE, 0.02, radius * 2 / RING_LINE),
                   group="orbit paths", material="dark", extra=True),
              part(name, "sphere", (radius * math.cos(angle), 0, radius * math.sin(angle)),
                   0.05 + 0.13 * (diameter / 142984) ** 0.5, group="planets", material=mat,
                   anim={"type": "orbit", "axis": "y", "speed": max(0.5, min(360, 40 * 365.2 / period))},
                   info=f"{dist:g} million km from the Sun, period {period:g} days, diameter {diameter} km.")]
    # the outer orbit rings exceed the size limit, so shrink the whole layout to fit the size limit
    k = 2.4 / max(q["size"][0] for q in p if q["group"] == "orbit paths")
    p = [dict(q, pos=tuple(v * k for v in q["pos"]),
              size=(q["size"][0] * k, 0.02, q["size"][2] * k) if q["group"] == "orbit paths" else q["size"]) for q in p]
    return p, {"category": "solar systems", "source": "Values: NASA NSSDC Planetary Fact Sheet",
               "summary": "Order, data labels and relative periods follow NASA values (fast periods capped). "
                          "Distances are logarithmic and sizes exaggerated; start positions are arbitrary."}


def planet(subject):
    name = next((n for n, *_ in PLANETS if re.search(rf"\b{n}\b", subject)), "mars")
    mat = next(m for n, *_, m in PLANETS if n == name)
    p = [part(name, "sphere", (0, 0, 0), 1.3, group="planet", material=mat, anim=spin("y", 12),
              info="Planet body (surface features are not modelled)."),
         part("equator", "ring", (0, 0, 0), (1.5, 0.03, 1.5), group="planet", material="dark")]
    if name != "mercury":
        p.append(part("atmosphere", "sphere", (0, 0, 0), 1.5, group="atmosphere", material="glass",
                      info="Drawn far thicker than reality."))
    moons = {"earth": (("moon", 1.15, 8),), "mars": (("phobos", 0.95, 80), ("deimos", 1.2, 20))}.get(name, ())
    for moon, r, speed in moons:
        p.append(part(moon, "sphere", (r, 0, 0), 0.14, group="moons", material="metal",
                      anim={"type": "orbit", "axis": "y", "speed": speed}, info=f"Moon of {name}."))
    if name == "saturn":
        p.append(part("rings", "ring", (0, 0, 0), (2.4, 0.03, 2.4), group="rings", material="gold"))
    return p, {"category": "planetary environments", "summary": f"{name.title()} environment; not to scale."}


def tower(subject):
    p = []
    for i in range(6):
        w, y = 1.2 - 0.15 * i, -1.1 + 0.42 * i
        p.append(part(f"floor {i + 1}", "box", (0, y, 0), (w, 0.06, w), group="floors"))
        for k, (sx, sz) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)), start=1):
            p.append(part(f"column {i + 1} {k}", "box", (sx * w * 0.42, y + 0.21, sz * w * 0.42), (0.06, 0.36, 0.06),
                          group="columns", material="metal"))
    p.append(part("spire", "pyramid", (0, 1.45, 0), (0.3, 0.5, 0.3), group="spire", material="gold"))
    return p, {"category": "engineering assemblies", "summary": "Tapered framed tower."}


def primitive(subject):
    words = {"cube": "box", "box": "box", "block": "box", "sphere": "sphere", "ball": "sphere", "cylinder": "cylinder",
             "pyramid": "pyramid", "ring": "ring", "donut": "ring"}
    word = next((w for w in words if re.search(rf"\b{w}\b", subject)), "box")
    colour = next((m for m in ("red", "blue", "green", "gold", "white", "metal", "glass")
                   if re.search(rf"\b{m}\b", subject)), "")
    size = (1.6, 0.5, 1.6) if words[word] == "ring" else 1.4
    return [part(word, words[word], (0, 0, 0), size, material=colour)], {"category": "primitives"}


# key: (builder, phrases that name the subject, extra words the template already satisfies)
TEMPLATES = {
    "mars rover": (mars_rover, ("mars rover", "rover", "planetary rover"), "mars suspension wheels"),
    "satellite": (satellite, ("satellite", "communications satellite"), "communications solar arrays panels orbital"),
    "space station": (space_station, ("space station", "orbital station"), "orbital"),
    "engine": (engine, ("mechanical engine", "engine", "piston engine", "car engine", "combustion engine"),
               "internal components visible combustion piston four cylinder inline"),
    "gear train": (gear_train, ("gear train", "gears", "gear system", "gearbox"), "spur meshing"),
    "reactor": (reactor, ("nuclear reactor", "reactor", "pressurized water reactor"),
                "nuclear educational visualization pressurized water"),
    "heart": (heart, ("human heart", "heart"), "human anatomical anatomy"),
    "atom": (atom, ("atom",), "bohr " + " ".join(ELEMENTS)),
    "molecule": (molecule, tuple(f"{m} molecule" for m in MOLECULES), ""),
    "solar system": (solar_system, ("solar system",), "our planets"),
    "planet": (planet, tuple(f"{n} environment" for n, *_ in PLANETS) + tuple(f"planet {n}" for n, *_ in PLANETS), "planet"),
    "tower": (tower, ("tower",), "framed"),
    "primitive": (primitive, ("cube", "box", "block", "sphere", "ball", "cylinder", "pyramid", "ring", "donut"),
                  "red blue green gold white metal glass"),
}


def build(key, subject="", detail="medium"):
    """-> {"parts": [...], "info": {...}} ready for procedural_construction.build_model."""
    parts, info = TEMPLATES[key][0](subject)
    if detail == "low":
        parts = [p for p in parts if not p.get("_extra")]
    parts = [{k: v for k, v in p.items() if k != "_extra" and v != ""} for p in parts]
    return {"parts": parts, "info": {"fidelity": "illustrative", **info}}
