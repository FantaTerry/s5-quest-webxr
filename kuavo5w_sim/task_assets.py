"""Original parametric factory/task assets for the local MuJoCo demonstration.

Dimensions and mass are engineering assumptions, not an OEM bumper CAD model.
The 1.60 m bumper is a rigid segmented shell with a real central grille recess.
Painted exterior panels and collision panels share the same vertices. Vacuum
landing panels at y=+/-0.32 m are uninterrupted. All lengths are metres.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

BUMPER_WIDTH = 1.60
BUMPER_MASS = 3.0
BUMPER_MIN_Z = -.20
BUMPER_MAX_Z = .18
BUMPER_THICKNESS = .045
BUMPER_SOURCE = (.76, 0., .95)
BUMPER_DESTINATION = (.76, 1.60, .95)
VACUUM_LANDING_Y = (-.32, .32)
VACUUM_LANDING_Z = (-.06, .06)


def _values(values):
    return ' '.join(f'{float(v):.9g}' for v in values)


def _geom(parent, **attributes):
    return ET.SubElement(parent, 'geom', {key: str(value) for key, value in attributes.items()})


def _visual(parent, **attributes):
    return _geom(parent, contype='0', conaffinity='0', mass='0', **attributes)


def _material(asset, name, **attributes):
    existing = asset.find(f"material[@name='{name}']")
    return existing if existing is not None else ET.SubElement(asset, 'material', name=name, **attributes)


def bumper_surface_x(y, z=0.):
    """Body-local exterior X facing the robot (-X), for smooth vacuum landings.

    Valid on the painted shell; central grille |y|<.24,z in(-.10,.07) is a
    recessed opening and cannot form a seal. The function deliberately does not
    pretend that the grille is a suitable vacuum surface.
    """
    y, z = float(y), float(z)
    if not math.isfinite(y) or not math.isfinite(z):
        raise ValueError('Surface coordinates must be finite')
    return -.080 + .180 * (abs(y)/.8)**3 + .018 * (z/.20)**2


def bumper_sealable(y, z, cup_radius=.030):
    """Check a complete circular footprint against the solid landing panels."""
    y, z, cup_radius = float(y), float(z), float(cup_radius)
    if not all(math.isfinite(v) for v in (y, z, cup_radius)) or cup_radius <= 0:
        return False
    if abs(y)+cup_radius >= .76 or z-cup_radius <= -.18 or z+cup_radius >= .16:
        return False
    # Preserve the central aperture and the decorative corner lamp pockets.
    if abs(y)-cup_radius < .24 and z+cup_radius > -.10 and z-cup_radius < .07:
        return False
    if abs(y)+cup_radius > .56 and z-cup_radius < .015 and z+cup_radius > -.15:
        return False
    return True


def _panel_mesh(asset, name, y0, y1, z0, z1, offset=0., thickness=BUMPER_THICKNESS):
    """Closed 8-vertex wedge. Small pieces approximate the curved U shell."""
    front = [(bumper_surface_x(y,z)+offset, y, z) for y,z in [(y0,z0),(y1,z0),(y1,z1),(y0,z1)]]
    vertices = front + [(x+thickness,y,z) for x,y,z in front]
    faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),
             (0,1,5),(0,5,4),(1,2,6),(1,6,5),
             (2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    ET.SubElement(asset, 'mesh', name=name,
                  vertex=_values(v for point in vertices for v in point),
                  face=' '.join(str(v) for tri in faces for v in tri))
    return name


def add_bumper(worldbody, asset, center=BUMPER_SOURCE):
    """Add a 3 kg assumed rigid bumper, return its free body ``box``.

    The name is retained for compatibility with the original payload API.
    All physical payload geom names begin with ``payload``; contact reporting
    must count every geom belonging to this body, not only geom ``payload``.
    """
    _material(asset, 'bumper_paint', rgba='.40 .57 .68 1', specular='.80', shininess='.85', reflectance='.14')
    _material(asset, 'bumper_black', rgba='.032 .043 .054 1', specular='.30', shininess='.30')
    _material(asset, 'bumper_chrome', rgba='.72 .77 .80 1', specular='.95', shininess='.95', reflectance='.20')
    _material(asset, 'bumper_lamp', rgba='.78 .89 .94 1', specular='.90', shininess='.95')
    body = ET.SubElement(worldbody, 'body', name='box', pos=_values(center))
    ET.SubElement(body, 'freejoint', name='box_free')
    ET.SubElement(body, 'inertial', mass=str(BUMPER_MASS), pos='.018 0 -.005', diaginertia='.635 .045 .612')
    index = 0
    # Split at the grille aperture edges, suction panels and rounded corners.
    cuts = [-.80,-.75,-.70,-.65,-.60,-.55,-.50,-.45,-.40,-.35,-.30,-.27,-.24,
            -.18,-.12,-.06,0.,.06,.12,.18,.24,.27,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80]
    for y0, y1 in zip(cuts[:-1], cuts[1:]):
        middle = (y0+y1)/2
        outer_bands = [(-.20,-.10),(.07,.18)] if abs(middle)<.24 else [(-.20,.18)]
        # Surface X includes a quadratic vertical bulge. A single tall wedge
        # would connect only its ends and recess the cup landing by ~15 mm.
        # Keep each Z chord <=40 mm, with exact nodes at both cup heights.
        z_grid = [-.20,-.18,-.16,-.12,-.10,-.08,-.06,-.04,0.,.04,.06,.07,.08,.12,.16,.18]
        bands=[]
        for lower, upper in outer_bands:
            levels=[lower]+[z for z in z_grid if lower<z<upper]+[upper]
            bands.extend(zip(levels[:-1],levels[1:]))
        for z0,z1 in bands:
            mesh = _panel_mesh(asset, f'bumper_shell_{index}', y0,y1,z0,z1)
            _geom(body, name='payload' if index==0 else f'payload_shell_{index}',
                  type='mesh', mesh=mesh, material='bumper_paint', mass='0',
                  friction='.8 .005 .0005', condim='3')
            index += 1
    # The cavity has a setback, black backplate, vertical ribs and open gaps.
    _geom(body, name='payload_grille_back', type='box', pos='-.019 0 -.015',
          size='.006 .237 .080', material='bumper_black', mass='0')
    for k in range(-7,8):
        y = k*.030
        _visual(body, type='box', pos=_values([bumper_surface_x(y,0)+.010,y,-.015]),
                size='.011 .0045 .078', material='bumper_black')
    for z in [-.081,-.025,.035]:
        _visual(body, type='box', pos=_values([bumper_surface_x(0,z)+.004,0,z]),
                size='.009 .238 .004', material='bumper_black')
    # Lower splitter and narrow highlight trim follow the shell curvature.
    for k,(y0,y1) in enumerate(zip(cuts[:-1],cuts[1:])):
        for label,z0,z1,material,offset in [('splitter',-.204,-.183,'bumper_black',-.004),
                                         ('trim',.100,.109,'bumper_chrome',-.002)]:
            mesh = _panel_mesh(asset,f'bumper_{label}_{k}',y0,y1,z0,z1,offset,.006)
            _visual(body, type='mesh', mesh=mesh, material=material)
    # Corner recessed lamp pockets/reflectors: non-OEM styling, mirrored.
    for sign in [-1,1]:
        y = sign*.647
        x = bumper_surface_x(y,-.067)
        _visual(body,type='box',pos=_values([x-.006,y,-.067]),size='.005 .076 .055',material='bumper_black')
        _visual(body,type='box',pos=_values([x-.012,y,-.060]),size='.003 .055 .014',material='bumper_lamp')
        for dz in [-.034,.030]:
            _visual(body,type='box',pos=_values([x-.010,y,-.067+dz]),size='.003 .065 .002',material='bumper_chrome')
    # Molded mounting tabs and bosses on the upper/back edge.
    for y in [-.68,-.45,0,.45,.68]:
        _visual(body,type='box',pos=_values([bumper_surface_x(y,.16)+.045,y,.18]),
                size='.025 .018 .016',material='bumper_black')
        _visual(body,type='cylinder',pos=_values([bumper_surface_x(y,.16)+.045,y,.198]),
                size='.006 .002',material='bumper_chrome')
    # Tiny geometric inspection label on the rear side (not an OEM mark).
    label_x=bumper_surface_x(-.27,.122)+BUMPER_THICKNESS+.002
    _visual(body,type='box',pos=_values([label_x,-.27,.122]),size='.002 .035 .019',rgba='.86 .89 .87 1')
    for k in range(12):
        _visual(body,type='box',pos=_values([label_x+.0022,-.296+k*.0047,.121]),
                size=_values([.0005,.0007 if k%3 else .0012,.012]),rgba='.06 .08 .09 1')
    return body


def add_cardboard_details(body):
    """Add physical-looking seams, fibre-colour patches, tape and carton marks.

    Intended for the existing 260 x 320 x 240 mm carton, with all details
    noncolliding and massless. The original collision box remains unchanged.
    """
    # Top flap seam, partly covered by slightly translucent packing tape.
    _visual(body,type='box',pos='0 0 .1208',size='.129 .0006 .0003',rgba='.25 .14 .055 1')
    _visual(body,type='box',pos='0 0 .1211',size='.130 .023 .00035',rgba='.72 .51 .27 .88')
    for sign in [-1,1]:
        _visual(body,type='box',pos=_values([sign*.1308,0,0]),size='.00035 .023 .120',rgba='.72 .51 .27 .88')
        # Folded top flap edges and dark corrugated bottom edge.
        _visual(body,type='box',pos=_values([0,sign*.1597,.1185]),size='.129 .0006 .001',rgba='.34 .21 .09 1')
        _visual(body,type='box',pos=_values([0,sign*.1605,-.118]),size='.128 .0003 .0012',rgba='.39 .25 .12 1')
    # White shipment label, barcode, small line fields: front face toward -X.
    _visual(body,type='box',pos='-.1311 -.077 .018',size='.0003 .052 .043',rgba='.88 .87 .79 1')
    for k in range(20):
        _visual(body,type='box',pos=_values([-.1315,-.120+k*.0045,.003]),
                size=_values([.00015,.0006 if k%3 else .0012,.016]),rgba='.12 .11 .095 1')
    for z,w in [(.046,.039),(.039,.029),(.032,.034)]:
        _visual(body,type='box',pos=_values([-.1315,-.078,z]),size=_values([.00015,w,.0007]),rgba='.25 .23 .20 1')
    # Two upright arrows and fragile-glass-like stencil on the opposite side.
    for y in [.060,.094]:
        _visual(body,type='box',pos=_values([-.1313,y,.019]),size='.0002 .0015 .025',rgba='.26 .18 .10 1')
        _visual(body,type='capsule',fromto=_values([-.1314,y-.010,.033,-.1314,y,.045]),size='.0015',rgba='.26 .18 .10 1')
        _visual(body,type='capsule',fromto=_values([-.1314,y+.010,.033,-.1314,y,.045]),size='.0015',rgba='.26 .18 .10 1')
    # A few narrow cardboard texture lines avoid large external image textures.
    for k in range(7):
        _visual(body,type='box',pos=_values([-.1304,-.147+k*.045,-.086]),
                size='.00015 .014 .00035',rgba='.60 .39 .18 1')


def add_factory(worldbody, asset, task='box'):
    """Two workstation fixtures and a restrained automotive-cell background.

    All moving payload support surfaces have top Z=0.75 m, stations Y=0/1.6.
    The broad bumper fixtures sit forward (+X) of the robot's driving lane.
    Returns metadata; parent chooses camera and lighting.
    """
    if task not in ('box','bumper'):
        raise ValueError('Unknown factory task')
    if asset.find("texture[@type='skybox']") is None:
        ET.SubElement(asset,'texture',name='factory_sky',type='skybox',builtin='gradient',
                      rgb1='.54 .61 .67',rgb2='.83 .87 .89',width='256',height='256')
    _material(asset,'factory_steel',rgba='.28 .34 .38 1',specular='.55',shininess='.55')
    _material(asset,'factory_aluminium',rgba='.57 .63 .66 1',specular='.70',shininess='.7')
    _material(asset,'factory_rubber',rgba='.055 .075 .082 1')
    _material(asset,'factory_blue',rgba='.08 .26 .39 1',specular='.35')
    _material(asset,'factory_yellow',rgba='.95 .68 .11 1')
    # 80 mm end overhang leaves 160 mm between neighbouring 1.44 m fixtures.
    fixture_y = .72 if task=='bumper' else .42
    fixture_x = .29 if task=='bumper' else .37
    center_x = .87 if task=='bumper' else .82
    for n,y in [(1,0.),(2,1.60)]:
        table = ET.SubElement(worldbody,'body',name=f'station_{n}',pos=_values([center_x,y,0]))
        _geom(table,name=f'table_{n}',type='box',pos='0 0 .725',size=_values([fixture_x,fixture_y,.025]),material='factory_steel')
        # Four extrusion legs and two foot rails. No bulky solid pedestal.
        for dx in [-fixture_x+.045,fixture_x-.045]:
            for dy in [-fixture_y+.06,fixture_y-.06]:
                _geom(table,type='box',pos=_values([dx,dy,.357]),size='.025 .025 .357',material='factory_aluminium')
                _visual(table,type='box',pos=_values([dx,dy,.018]),size='.048 .048 .016',material='factory_rubber')
            _visual(table,type='box',pos=_values([dx,0,.16]),size=_values([.018,fixture_y-.02,.018]),material='factory_steel')
        # Recessed tread/rubber strips on the deck.
        for dx in [-.16,.16]:
            _visual(table,type='box',pos=_values([dx,0,.751]),size=_values([.035,fixture_y-.025,.0006]),material='factory_rubber')
        # Colour-coded thin station outline on the factory floor.
        color = '.94 .64 .14 1' if n==1 else '.14 .69 .51 1'
        for dx in [-fixture_x-.06,fixture_x+.06]:
            _visual(worldbody,type='box',pos=_values([center_x+dx,y,.003]),size=_values([.012,fixture_y+.08,.001]),rgba=color)
        for dy in [-fixture_y-.08,fixture_y+.08]:
            _visual(worldbody,type='box',pos=_values([center_x,y+dy,.003]),size=_values([fixture_x+.06,.012,.001]),rgba=color)
        # Front station ID panel using geometric 1/2 numerals.
        _visual(table,type='box',pos=_values([-fixture_x-.002,-fixture_y+.16,.61]),size='.003 .095 .065',material='factory_blue')
        if n==1:
            _visual(table,type='box',pos=_values([-fixture_x-.006,-fixture_y+.16,.61]),size='.001 .006 .039',rgba='.85 .92 .94 1')
        else:
            for z in [.645,.61,.575]:
                _visual(table,type='box',pos=_values([-fixture_x-.006,-fixture_y+.16,z]),size='.001 .028 .004',rgba='.85 .92 .94 1')
            for dy,z in [(-.023,.627),(.023,.592)]:
                _visual(table,type='box',pos=_values([-fixture_x-.006,-fixture_y+.16+dy,z]),size='.001 .004 .017',rgba='.85 .92 .94 1')
    # Walking/driving lane markings parallel to the two workstations.
    for y in [i*.32-.8 for i in range(11)]:
        _visual(worldbody,type='box',pos=_values([-.63,y,.003]),size='.010 .085 .001',rgba='.86 .88 .83 1')
    # Background perforated safety guard, outside the active manipulation zone.
    fence_x = 1.55
    for y in [-1.15,.65,2.45]:
        _geom(worldbody,type='box',pos=_values([fence_x,y,.78]),size='.025 .025 .78',material='factory_yellow')
        _visual(worldbody,type='box',pos=_values([fence_x,y,.04]),size='.06 .06 .035',material='factory_steel')
    for z in [.20,.75,1.42]:
        _geom(worldbody,type='box',pos=_values([fence_x,.65,z]),size='.018 1.80 .018',material='factory_yellow')
    for y in [i*.12-1.10 for i in range(30)]:
        _visual(worldbody,type='capsule',fromto=_values([fence_x,y,.24,fence_x,y,1.39]),size='.0028',rgba='.13 .18 .21 .7')
    for z in [.28+i*.12 for i in range(10)]:
        _visual(worldbody,type='capsule',fromto=_values([fence_x,-1.10,z,fence_x,2.40,z]),size='.0028',rgba='.13 .18 .21 .7')
    # Compact electrical cabinet with indicator stack; no real manufacturer.
    cabinet = ET.SubElement(worldbody,'body',name='cell_control_cabinet',pos='1.76 2.50 0')
    _geom(cabinet,type='box',pos='0 0 .65',size='.18 .28 .65',rgba='.60 .66 .69 1')
    _visual(cabinet,type='box',pos='-.183 0 .83',size='.004 .17 .11',rgba='.055 .09 .12 1')
    _visual(cabinet,type='box',pos='-.190 0 .83',size='.003 .13 .075',rgba='.09 .44 .52 1')
    for y,col in [(-.11,'.75 .15 .12 1'),(0,'.11 .65 .30 1'),(.11,'.86 .67 .14 1')]:
        _visual(cabinet,type='cylinder',pos=_values([-.190,y,.60]),quat='.7071068 0 .7071068 0',size='.025 .005',rgba=col)
    _visual(cabinet,type='cylinder',pos='0 0 1.40',size='.012 .10',material='factory_steel')
    for z,col in [(1.53,'.75 .10 .07 1'),(1.58,'.95 .63 .10 1'),(1.63,'.10 .75 .32 1')]:
        _visual(cabinet,type='cylinder',pos=_values([0,0,z]),size='.035 .022',rgba=col)
    return {'task':task,'station_y':[0.,1.60],'table_top_z':.75,
            'table_center_x':center_x,'table_half_y':fixture_y,
            'bumper_assumed_mass_kg':BUMPER_MASS if task=='bumper' else None,
            'source':'Original deterministic parametric assets, not OEM CAD'}
