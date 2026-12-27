"""首页「GPU 图谱」的显卡模型，用 Blender（Cycles）渲染。整张卡都是参数搭出来的，没有外部素材；怎么运行见 README.md。

单位是厘米。x 沿着卡的长边（挡板在 -x），y 沿着卡的短边（金手指在 -y），z 朝上（风扇朝 +z）。
"""
import bpy, bmesh, math, os, random, sys, json, time
import numpy as np
from mathutils import Vector, Matrix

TAU = math.tau
BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build')  # 贴图从这里读，渲染好的图放进 build/final
random.seed(7)

# ── 场景和材质 ────────────────────────────────────────────────────────────

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def rgb(value):
    raw = value.lstrip('#')
    out = []
    for i in (0, 2, 4):
        c = int(raw[i:i + 2], 16) / 255
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (*out, 1.0)


def mat(name, base, metal=0.0, rough=0.5, **kw):
    m = bpy.data.materials.new(name)
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = rgb(base)
    b.inputs['Metallic'].default_value = metal
    b.inputs['Roughness'].default_value = rough
    for k, v in kw.items():
        b.inputs[k.replace('_', ' ')].default_value = rgb(v) if isinstance(v, str) else v
    return m


def glow(name, color, strength):
    return mat(name, '#05080c', 0, 0.4, Emission_Color=color, Emission_Strength=strength)


def brushed(m, amount=0.55):
    """拉丝金属：高光顺着 x 方向拉长。"""
    t = m.node_tree
    b = next(n for n in t.nodes if n.type == 'BSDF_PRINCIPLED')
    v = t.nodes.new('ShaderNodeCombineXYZ')
    v.inputs[0].default_value = 1
    x = t.nodes.new('ShaderNodeVectorTransform')
    x.vector_type, x.convert_from, x.convert_to = 'VECTOR', 'OBJECT', 'WORLD'
    t.links.new(v.outputs[0], x.inputs[0])
    t.links.new(x.outputs[0], b.inputs['Tangent'])
    b.inputs['Anisotropic'].default_value = amount
    return m


def decal(m, image, x0, y0, x1, y1, copper, gold='#e8bd63', silk='#dfe9ee', bump=0.12):
    """贴图的三个通道：R 是阻焊下面的铜，G 是露出来的金，B 是白色丝印；按物体自己的 xy 平铺上去。"""
    t = m.node_tree
    b = next(n for n in t.nodes if n.type == 'BSDF_PRINCIPLED')
    new, link = t.nodes.new, t.links.new
    co, mp, tex, sep = new('ShaderNodeTexCoord'), new('ShaderNodeMapping'), new('ShaderNodeTexImage'), new('ShaderNodeSeparateColor')
    mp.inputs['Scale'].default_value = (1 / (x1 - x0), 1 / (y1 - y0), 1)
    mp.inputs['Location'].default_value = (-x0 / (x1 - x0), -y0 / (y1 - y0), 0)
    tex.image = bpy.data.images.load(os.path.join(BUILD, image))
    tex.image.colorspace_settings.name = 'Non-Color'
    tex.extension, tex.interpolation = 'CLIP', 'Cubic'
    link(co.outputs['Object'], mp.inputs[0]); link(mp.outputs[0], tex.inputs[0]); link(tex.outputs[0], sep.inputs[0])

    def mix(fac, a, value):
        n = new('ShaderNodeMix')
        n.data_type = 'RGBA'
        link(fac, n.inputs[0])
        if isinstance(a, tuple): n.inputs[6].default_value = a
        else: link(a, n.inputs[6])
        n.inputs[7].default_value = value
        return n.outputs[2]
    c = mix(sep.outputs[0], tuple(b.inputs['Base Color'].default_value), rgb(copper))
    c = mix(sep.outputs[1], c, rgb(gold))
    c = mix(sep.outputs[2], c, rgb(silk))
    link(c, b.inputs['Base Color'])
    link(sep.outputs[1], b.inputs['Metallic'])
    n = new('ShaderNodeBump')
    n.inputs['Strength'].default_value, n.inputs['Distance'].default_value = bump, 0.02
    link(sep.outputs[0], n.inputs['Height'])
    link(n.outputs[0], b.inputs['Normal'])
    return m


SILVER = brushed(mat('silver', '#c4ccd8', 1.0, 0.27))
PLAIN = mat('plain', '#cbd3de', 1.0, 0.30)
SATIN = mat('satin', '#e4e9f0', 0.0, 0.34, Coat_Weight=0.35, Coat_Roughness=0.12)
STEEL = mat('steel', '#aab3c0', 1.0, 0.34)
FIN = mat('fin', '#c9d0da', 1.0, 0.36)
GRAPHITE = mat('graphite', '#39465a', 0.25, 0.42, Coat_Weight=0.2, Coat_Roughness=0.3)
BLADE = mat('blade', '#2c3645', 0.15, 0.36, Coat_Weight=0.45, Coat_Roughness=0.16)
INK = mat('ink', '#10161f', 0.1, 0.5)
COPPER = mat('copper', '#d88f63', 1.0, 0.22)
GOLD = mat('gold', '#e8bd63', 1.0, 0.24)
PCB = decal(mat('pcb', '#0c4d55', 0.0, 0.46, Specular_IOR_Level=0.32), 'pcb.png', -14.8, -6.7, 13.6, 5.7, '#1b8286')
CHIP = mat('chip', '#1a212c', 0.0, 0.42, Coat_Weight=0.25, Coat_Roughness=0.3)
TAN = mat('tan', '#c7a877', 0.0, 0.5)
TEAL = glow('teal', '#2dd4bf', 5.0)

# ── 搭东西用的小工具 ────────────────────────────────────────────────────────

groups = {}


def group(name):
    if name not in groups:
        e = bpy.data.objects.new(name, None)
        scene.collection.objects.link(e)
        groups[name] = e
    return groups[name]


def add(name, data, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), material=None):
    o = bpy.data.objects.new(name, data)
    scene.collection.objects.link(o)
    o.location, o.rotation_euler = loc, rot
    if material is not None and hasattr(data, 'materials') and not data.materials:
        data.materials.append(material)
    if parent is not None:
        o.parent = group(parent) if isinstance(parent, str) else parent
    return o


def smooth(me, deg=32):
    """平滑着色，折得比 deg 度更狠的边留成硬边。"""
    bm = bmesh.new()
    bm.from_mesh(me)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        e.smooth = len(e.link_faces) == 2 and e.calc_face_angle(0) < math.radians(deg)
    bm.to_mesh(me)
    bm.free()
    return me


def to_mesh(o):
    """曲线、带修改器的物体换成普通网格。"""
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    n = add(o.name, me, o.parent, o.location, o.rotation_euler)
    bpy.data.objects.remove(o)
    return n


def arc(cx, cy, r, a0, a1, n=24):
    return [(cx + r * math.cos(a0 + (a1 - a0) * i / n), cy + r * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]


def rounded(points, n=8):
    """多边形的每个角按自己的半径倒圆：points 是 (x, y, r)。"""
    out = []
    k = len(points)
    for i, (x, y, r) in enumerate(points):
        p = Vector((x, y))
        a = (Vector(points[i - 1][:2]) - p).normalized()
        b = (Vector(points[(i + 1) % k][:2]) - p).normalized()
        if r <= 0:
            out.append((x, y))
            continue
        half = a.angle(b) / 2
        d = r / math.tan(half)
        c = p + (a + b).normalized() * (r / math.sin(half))
        s, e = p + a * d - c, p + b * d - c
        a0 = math.atan2(s.y, s.x)
        da = math.atan2(e.y, e.x) - a0
        while da > math.pi: da -= TAU
        while da < -math.pi: da += TAU
        out += [(c.x + r * math.cos(a0 + da * j / n), c.y + r * math.sin(a0 + da * j / n)) for j in range(n + 1)]
    return out


def rect(w, h, r, cx=0, cy=0, n=8):
    return rounded([(cx - w / 2, cy - h / 2, r), (cx + w / 2, cy - h / 2, r), (cx + w / 2, cy + h / 2, r), (cx - w / 2, cy + h / 2, r)], n)


def slab(name, outlines, z0, z1, bevel=0.0, material=None, parent=None, steps=4, deg=32, rot=(0, 0, 0), loc=None):
    """平板：第一条轮廓是外形，其余的是洞；上下边沿倒圆。"""
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions, cu.fill_mode = '2D', 'BOTH'
    cu.extrude, cu.bevel_depth, cu.bevel_resolution = (z1 - z0) / 2 - bevel, bevel, steps
    cu.offset = -bevel
    for pts in outlines:
        sp = cu.splines.new('POLY')
        sp.points.add(len(pts) - 1)
        for p, (x, y) in zip(sp.points, pts):
            p.co = (x, y, 0, 1)
        sp.use_cyclic_u = True
    o = add(name, cu, parent, loc or (0, 0, (z0 + z1) / 2), rot)
    o = to_mesh(o)
    smooth(o.data, deg)
    if material:
        o.data.materials.clear()
        o.data.materials.append(material)
    return o


_boxes = {}


def box_mesh(size, bevel, material, steps=2):
    key = (tuple(round(v, 4) for v in size), bevel, material.name, steps)
    if key not in _boxes:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1)
        bmesh.ops.scale(bm, vec=size, verts=bm.verts)
        if bevel:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=steps, profile=0.5, affect='EDGES')
        me = bpy.data.meshes.new('box')
        bm.to_mesh(me)
        bm.free()
        smooth(me, 40)
        me.materials.append(material)
        _boxes[key] = me
    return _boxes[key]


def box(name, size, loc, material, bevel=0.03, parent=None, rot=(0, 0, 0), steps=2):
    return add(name, box_mesh(size, bevel, material, steps), parent, loc, rot)


def cyl(name, r, z0, z1, loc, material, parent=None, bevel=0.0, n=64, hole=0.0):
    ring = [arc(0, 0, r, 0, TAU * (n - 1) / n, n - 1)]
    if hole:
        ring.append(arc(0, 0, hole, 0, TAU * (n - 1) / n, n - 1))
    return slab(name, ring, z0, z1, bevel, material, parent, loc=(loc[0], loc[1], loc[2] + (z0 + z1) / 2))


def tube(name, pts, r, material, parent=None, cyclic=False, res=6):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = '3D', r, res, True
    sp = cu.splines.new('POLY')
    sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts):
        p.co = (*c, 1)
    sp.use_cyclic_u = cyclic
    o = to_mesh(add(name, cu, parent))
    smooth(o.data, 50)
    o.data.materials.append(material)
    return o


_font = None


def text(s, size, loc, rot, material, parent=None, depth=0.012, align='LEFT', space=1.04):
    global _font
    if _font is None:
        _font = bpy.data.fonts.load(os.path.join(BUILD, 'font.woff'))
    cu = bpy.data.curves.new('text', 'FONT')
    cu.body, cu.size, cu.extrude, cu.font, cu.align_x, cu.align_y, cu.space_character = s, size, depth, _font, align, 'CENTER', space
    o = to_mesh(add('text', cu, parent, loc, rot))
    o.data.materials.clear()
    o.data.materials.append(material)
    return o


def cut(o, cutters):
    for c in cutters:
        m = o.modifiers.new('cut', 'BOOLEAN')
        m.operation, m.solver, m.object = 'DIFFERENCE', 'EXACT', c
    n = to_mesh(o)
    for c in cutters:
        bpy.data.objects.remove(c)
    smooth(n.data, 32)
    return n


# ── 外壳和风扇 ─────────────────────────────────────────────────────────────

FAN_X = (-9.75, 0.0, 9.75)
FAN_R = 4.42
W, H = 30.6, 13.2


def scallop(R, fillet):
    """三个相交的圆合起来的轮廓，尖角倒圆。"""
    d = FAN_X[1] - FAN_X[0]
    yf = math.sqrt((R + fillet) ** 2 - (d / 2) ** 2)
    t = math.atan2(yf, d / 2)
    pts = []
    pts += arc(FAN_X[2], 0, R, -(math.pi - t), math.pi - t, 72)
    a = math.atan2(-yf, d / 2)
    pts += arc(FAN_X[1] + d / 2, yf, fillet, a, -math.pi - a, 12)[1:-1]
    pts += arc(FAN_X[1], 0, R, t, math.pi - t, 48)
    pts += arc(FAN_X[0] + d / 2, yf, fillet, a, -math.pi - a, 12)[1:-1]
    pts += arc(FAN_X[0], 0, R, t, TAU - t, 72)
    b = math.pi + a
    pts += arc(FAN_X[0] + d / 2, -yf, fillet, math.pi - t, t, 12)[1:-1]
    pts += arc(FAN_X[1], 0, R, math.pi + t, TAU - t, 48)
    pts += arc(FAN_X[1] + d / 2, -yf, fillet, math.pi - t, t, 12)[1:-1]
    return pts


def outline(inset=0.0):
    w, h, i = W / 2, H / 2, inset
    return rounded([
        (-w + i, -h + i, 1.1), (w - 3.0 - i * 0.4, -h + i, 0.8), (w - i, -h + 3.0 + i * 0.4, 0.8), (w - i, h - i, 1.1),
        (-w + 3.0 + i * 0.4, h - i, 0.8), (-w + i, h - 3.0 - i * 0.4, 0.8)], 8)


def shroud():
    # 银色边框，内沿顺着三个风扇走；里面低一截是石墨色的底板，两层之间一圈青色灯带。
    frame = slab('frame', [outline(), scallop(5.42, 0.55)], 3.15, 4.95, 0.2, SILVER, 'shroud', 5)
    # 上下各两道细缝，把边框分成三段。
    cut(frame, [box('groove', (0.055, 1.9, 0.22), (x, y, 4.95), INK, 0) for x in (-4.875, 4.875) for y in (-5.95, 5.95)])
    face = -H / 2 - 0.004
    text('HELLO GPU', 0.98, (-13.4, face, 4.03), (math.pi / 2, 0, 0), GRAPHITE, 'shroud')
    text('RX 9070 XT', 0.5, (11.6, face, 4.05), (math.pi / 2, 0, 0), GRAPHITE, 'shroud', align='RIGHT', space=1.1)
    ring = slab('light', [scallop(5.44, 0.55), scallop(5.33, 0.55)], 4.40, 4.52, 0, TEAL, 'shroud')
    # 靠近镜头的半圈被边框挡住，只会从缝里漏出一小点，去掉。
    bm = bmesh.new()
    bm.from_mesh(ring.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().y < -1.2], context='FACES')
    bm.to_mesh(ring.data)
    bm.free()
    wells = [arc(x, 0, FAN_R + 0.16, 0, TAU * 95 / 96, 95) for x in FAN_X]
    slab('deck', [outline(0.5), *wells], 3.2, 4.42, 0.09, GRAPHITE, 'shroud', 3)
    skirt = slab('skirt', [outline(0.16), outline(0.46)], 0.72, 3.3, 0.05, GRAPHITE, 'shroud', 2)
    window = slab('window', [rounded([(-10.9, 0.2, 0.05), (10.9, 0.2, 0.05), (9.5, 2.32, 0.35), (-9.5, 2.32, 0.35)], 6)], -12, 12, 0, GRAPHITE, None, rot=(math.pi / 2, 0, 0), loc=(0, 0, 0))
    skirt = cut(skirt, [window])
    slab('line', [outline(0.13), outline(0.2)], 3.02, 3.1, 0, TEAL, 'shroud')
    for x in FAN_X:
        cyl('rim', FAN_R + 0.34, 4.40, 4.50, (x, 0, 0), STEEL, 'shroud', 0.045, 96, FAN_R + 0.17)
    for x, y in ((-14.4, -5.7), (14.4, 5.7), (-3.9, 5.95), (5.85, 5.95), (-5.85, -5.95), (3.9, -5.95)):
        cyl('screw', 0.24, 4.9, 5.0, (x, y, 0), STEEL, 'shroud', 0.04, 32)
        cyl('hex', 0.12, 4.96, 5.005, (x, y, 0), INK, 'shroud', 0, 6)


def blade_mesh():
    nu, nv = 18, 12
    r0, r1 = 1.38, FAN_R - 0.12
    bm = bmesh.new()
    grid = []
    for i in range(nu + 1):
        u = i / nu
        r = r0 + (r1 - r0) * u
        mid = math.radians(40) * u ** 1.12
        half = math.radians(18.5 - 4.5 * u)
        lift = 0.92 - 0.42 * u
        row = []
        for j in range(nv + 1):
            v = j / nv * 2 - 1
            a = mid + half * v
            z = -lift / 2 * v + 0.12 * (1 - v * v)
            row.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        grid.append(row)
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
    me = bpy.data.meshes.new('blade')
    bm.to_mesh(me)
    bm.free()
    me.materials.append(BLADE)
    o = add('blade', me)
    m = o.modifiers.new('solid', 'SOLIDIFY')
    m.thickness, m.offset = 0.085, 0
    return to_mesh(o)


def fans():
    first = blade_mesh()
    smooth(first.data, 50)
    mesh = first.data
    bpy.data.objects.remove(first)
    for k, x in enumerate(FAN_X):
        hub = bpy.data.objects.new(f'fan{k}', None)
        scene.collection.objects.link(hub)
        hub.location = (x, 0, 3.95)
        hub.parent = group('shroud')
        n = 11
        for i in range(n):
            add('blade', mesh, hub, rot=(0, 0, TAU * i / n))
        slab('band', [arc(0, 0, FAN_R, 0, TAU * 95 / 96, 95), arc(0, 0, FAN_R - 0.12, 0, TAU * 95 / 96, 95)], -0.36, 0.36, 0.04, BLADE, hub)
        cyl('hub', 1.5, -0.5, 0.5, (0, 0, 0), BLADE, hub, 0.16, 72)
        cyl('ring', 1.24, 0.47, 0.525, (0, 0, 0), TEAL, hub, 0, 72, 1.17)
        cyl('cap', 1.14, 0.42, 0.54, (0, 0, 0), GRAPHITE, hub, 0.05, 72)
        # 中心的标记是九个小方块，和线程方块一套；它不跟着扇叶转。
        for a in range(3):
            for b in range(3):
                box('tile', (0.27, 0.27, 0.07), (x + (a - 1) * 0.34, (b - 1) * 0.34, 3.95 + 0.565), TEAL if (a, b) in ((0, 0), (1, 1), (2, 2)) else PLAIN, 0.02, 'shroud')


# ── 散热 ─────────────────────────────────────────────────────────────────


def sink():
    one = slab('fin', [rounded([(-5.75, 0.8, 0.25), (5.75, 0.8, 0.25), (5.75, 2.5, 0.2), (4.9, 3.08, 0.2), (-4.9, 3.08, 0.2), (-5.75, 2.5, 0.2)], 4)], -0.035, 0.035, 0, FIN)
    fin = one.data
    bpy.data.objects.remove(one)
    x = -13.3
    while x <= 13.31:
        if abs(abs(x) - 4.55) > 0.32:
            # 平板画在 xy 平面里：x 当成 y，y 当成 z，立起来。
            add('fin', fin, 'sink', (x, 0, 0)).matrix_basis = Matrix(((0, 0, 1, x), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
        x += 0.38
    for y in (-4.2, -2.1, 0.0, 2.1, 4.2):
        lo, hi, e = 1.08, 2.42, 13.55
        r = (hi - lo) / 2
        right = [(e + r * math.cos(a), y, (lo + hi) / 2 + r * math.sin(a)) for a in [math.pi / 2 - math.pi * i / 14 for i in range(15)]]
        left = [(-e - r * math.cos(a), y, (lo + hi) / 2 - r * math.sin(a)) for a in [math.pi / 2 - math.pi * i / 14 for i in range(15)]]
        tube('pipe', right + left, 0.29, COPPER, 'sink', True)
    box('plate', (6.2, 6.0, 0.2), (-1.4, 0.2, 0.72), STEEL, 0.05, 'sink')
    box('slug', (4.3, 4.0, 0.34), (-1.4, 0.2, 0.47), COPPER, 0.05, 'sink')


# ── 电路板 ───────────────────────────────────────────────────────────────

CX, CY = -1.4, 0.35
PKG = 4.7
TOP = 0.08


def board():
    # 板子：金手指那一侧伸出一块，左边留给接口。
    edge = rounded([(-14.6, -5.5, 0.3), (-11.2, -5.5, 0.1), (-11.2, -6.55, 0.15), (-10.1, -6.55, 0.1), (-10.1, -5.9, 0.1), (-9.75, -5.9, 0.1), (-9.75, -6.55, 0.1),
                    (-2.4, -6.55, 0.15), (-2.4, -5.5, 0.1), (13.4, -5.5, 0.6), (13.4, 5.5, 0.6), (-14.6, 5.5, 0.6)], 5)
    holes = [arc(x, y, 0.2, 0, TAU * 23 / 24, 23) for x, y in ((-13.7, 4.8), (12.7, 4.8), (12.7, -4.8), (CX - 3.6, CY + 3.6), (CX + 3.6, CY + 3.6), (CX - 3.6, CY - 3.6), (CX + 3.6, CY - 3.6))]
    slab('pcb', [edge, *holes], -TOP, TOP, 0.015, PCB, 'board', 1)
    for x, y in ((-13.7, 4.8), (12.7, 4.8), (12.7, -4.8), (CX - 3.6, CY + 3.6), (CX + 3.6, CY + 3.6), (CX - 3.6, CY - 3.6), (CX + 3.6, CY - 3.6)):
        cyl('pad', 0.34, TOP, TOP + 0.012, (x, y, 0), GOLD, 'board', 0, 40, 0.2)
    # 金手指
    x = -11.05
    while x < -2.5:
        if not -10.2 < x < -9.6:
            box('finger', (0.075, 0.72, 0.012), (x, -6.12, TOP + 0.004), GOLD, 0, 'board')
        x += 0.115
    # 显存：芯片上下各三颗，左右各一颗，一共八颗。
    for x, y, r in ((-3.3, 4.35, 0), (0, 4.35, 0), (3.3, 4.35, 0), (-3.3, -4.0, 0), (0, -4.0, 0), (3.3, -4.0, 0), (-4.35, 0, 1), (4.35, 0, 1)):
        size = (1.42, 1.22, 0.11) if not r else (1.22, 1.42, 0.11)
        box('gddr', size, (CX + x, (CY if r else 0) + y, TOP + 0.06), CHIP, 0.03, 'board')
        cyl('dot', 0.05, 0, 0.004, (CX + x - 0.45, (CY if r else 0) + y + 0.42, TOP + 0.115), STEEL, 'board', 0, 20)
        text('GDDR6', 0.25, (CX + x, (CY if r else 0) + y + 0.06, TOP + 0.117), (0, 0, 0), STEEL, 'board', 0.002, 'CENTER')
        text('2 GB', 0.17, (CX + x, (CY if r else 0) + y - 0.2, TOP + 0.117), (0, 0, 0), STEEL, 'board', 0.002, 'CENTER')
    # 供电：电感、开关管、电容排成两列
    for side, n in ((-1, 7), (1, 8)):
        x0 = -9.0 if side < 0 else 6.6
        for i in range(n):
            y = 4.3 - i * 1.2
            if side > 0 and i > 6: continue
            box('coil', (1.0, 0.96, 0.5), (x0, y, TOP + 0.26), STEEL, 0.07, 'board')
            box('coil2', (0.7, 0.62, 0.03), (x0, y, TOP + 0.52), GRAPHITE, 0.01, 'board')
            box('fet', (0.62, 0.62, 0.08), (x0 - side * 1.0, y, TOP + 0.05), CHIP, 0.015, 'board')
            for j in (-0.2, 0.2):
                box('mlcc', (0.1, 0.2, 0.1), (x0 - side * 1.5, y + j, TOP + 0.05), TAN, 0.012, 'board')
    for x, y in [(8.1, 3.9 - i * 1.05) for i in range(8)] + [(-10.4, 3.6 - i * 1.05) for i in range(6)]:
        cyl('cap', 0.36, 0, 0.62, (x, y, TOP), SILVER, 'board', 0.07, 40)
        cyl('mark', 0.29, 0.6, 0.632, (x, y, TOP), GRAPHITE, 'board', 0.01, 40)
    # 芯片四周的小电容
    for i in range(18):
        t = -2.05 + i * 0.241
        for x, y, w in ((t, 2.78, 0), (t, -2.78, 0), (2.78, t, 1), (-2.78, t, 1)):
            box('mlcc', (0.09, 0.17, 0.09) if not w else (0.17, 0.09, 0.09), (CX + x, CY + y, TOP + 0.045), TAN, 0.012, 'board')
    # 右边的小芯片和供电口
    for x, y, w, h in ((10.2, -1.2, 1.0, 1.0), (10.1, -3.2, 0.7, 0.7), (11.7, -2.4, 0.6, 0.9), (10.6, 1.3, 0.8, 0.5), (-12.2, 3.4, 0.9, 0.9), (-12.3, 1.7, 0.6, 0.6), (-7.0, -5.0, 0.5, 0.5), (4.4, -5.0, 0.7, 0.5)):
        box('ic', (w, h, 0.1), (x, y, TOP + 0.055), CHIP, 0.02, 'board')
    for x in (9.4, 11.7):
        box('power', (2.05, 1.5, 1.05), (x, 4.75, TOP + 0.53), INK, 0.06, 'board')
        for i in range(4):
            for z in (0.3, 0.76):
                box('pin', (0.32, 0.06, 0.32), (x - 0.72 + i * 0.48, 5.49, TOP + z), GRAPHITE, 0.03, 'board')
    # 接口和挡板
    ports = (-4.1, -1.7, 0.7, 3.1)
    for y in ports:
        box('port', (2.0, 1.72, 0.74), (-14.3, y, TOP + 0.42), STEEL, 0.05, 'board')
        box('mouth', (0.2, 1.4, 0.44), (-15.32, y, TOP + 0.42), INK, 0.03, 'board')
    slots = [rect(2.5, 0.5, 0.2, 2.95, y, 6) for y in [-5.1 + i * 1.02 for i in range(11)]]
    opens = [rect(0.72, 1.7, 0.08, TOP + 0.42, y, 4) for y in ports]
    shape = rounded([(-0.95, -6.5, 0.2), (0.35, -6.5, 0.1), (0.35, -7.5, 0.25), (1.75, -7.5, 0.25), (1.75, -6.5, 0.1), (4.75, -6.5, 0.2), (4.75, 6.3, 0.3), (-0.95, 6.3, 0.3)], 5)
    slab('bracket', [shape, *slots, *opens], -0.05, 0.05, 0.015, PLAIN, 'board', 2, rot=(0, -math.pi / 2, 0), loc=(-15.35, 0, 0))


def package():
    edge = [rounded([(-PKG / 2, -PKG / 2, 0.12), (PKG / 2, -PKG / 2, 0.12), (PKG / 2, PKG / 2, 0.12), (-PKG / 2 + 0.3, PKG / 2, 0.08), (-PKG / 2, PKG / 2 - 0.3, 0.08)], 5)]
    o = slab('substrate', edge, TOP + 0.03, TOP + 0.13, 0.012, SUBSTRATE, 'board', 1, loc=(CX, CY, TOP + 0.08))
    return o


SUBSTRATE = decal(mat('substrate', '#0d6a66', 0.0, 0.38, Specular_IOR_Level=0.4), 'substrate.png', -2.35, -2.35, 2.35, 2.35, '#2aa79c', bump=0.05)
DIE = mat('die', '#2b3548', 1.0, 0.10, Thin_Film_IOR=1.7)

# ── 芯片内部：4 个着色器引擎 × 8 个 WGP × 2 个 CU × 2 条 SIMD × 32 个 lane = 4096 个小方块 ──────────

Q = 0.0229  # 一格多大（厘米）
FLOOR = TOP + 0.13

BASE = mat('base', '#b9c5d4', 0.2, 0.42, Coat_Weight=0.2)
TRAY = mat('tray', '#dbe3ec', 0.0, 0.45)
VGPR = mat('vgpr', '#5b8def', 0.0, 0.34, Coat_Weight=0.4)
LDS = mat('lds', '#fb923c', 0.0, 0.34, Coat_Weight=0.4)
L0 = mat('l0', '#a78bfa', 0.0, 0.34, Coat_Weight=0.4)
SHARED = mat('shared', '#f472b6', 0.0, 0.34, Coat_Weight=0.4)
L2 = mat('l2', '#7c5cf0', 0.0, 0.32, Coat_Weight=0.4)
L3 = mat('l3', '#8ea2f5', 0.0, 0.34, Coat_Weight=0.35)
PHY = mat('phy', '#f3c574', 0.0, 0.36, Coat_Weight=0.3)
HEAD = mat('head', '#f4f7fb', 0.0, 0.32, Coat_Weight=0.4)


def lane_material():
    """lane 的颜色：没亮时是带一点青的白，亮起来从左到右是青、蓝、紫（首屏那片光的颜色）。亮多少由 pose 里的 on 决定。"""
    m = mat('lane', '#dff5f1', 0.0, 0.32, Coat_Weight=0.35, Coat_Roughness=0.15)
    t = m.node_tree
    b = next(n for n in t.nodes if n.type == 'BSDF_PRINCIPLED')
    new, link = t.nodes.new, t.links.new
    info, value, mix, k = new('ShaderNodeObjectInfo'), new('ShaderNodeValue'), new('ShaderNodeMix'), new('ShaderNodeMath')
    value.name = 'on'
    mix.data_type = 'RGBA'
    mix.inputs[6].default_value = rgb('#dff5f1')
    link(value.outputs[0], mix.inputs[0]); link(info.outputs['Color'], mix.inputs[7])
    link(mix.outputs[2], b.inputs['Base Color'])
    link(info.outputs['Color'], b.inputs['Emission Color'])
    k.operation = 'MULTIPLY'
    k.inputs[1].default_value = 0.34
    link(value.outputs[0], k.inputs[0]); link(k.outputs[0], b.inputs['Emission Strength'])
    return m


LANE = lane_material()

SE_W, SE_H, WGP_W, WGP_H, GAP_X, GAP_Y, STRIP = 42.8, 46.1, 20.8, 10.55, 1.2, 1.3, 11.7
MID = 2.6
CORE_W, CORE_H = SE_W * 2 + MID, SE_H * 2 + STRIP


def wgp_origin(se, k):
    """第 se 个着色器引擎里第 k 个 WGP 的中心，单位是格。"""
    cx = (-1 if se % 2 == 0 else 1) * (SE_W + MID) / 2
    cy = (1 if se < 2 else -1) * (SE_H + STRIP) / 2
    col, row = k % 2, k // 2
    return cx + (col - 0.5) * (WGP_W + GAP_X), cy + (1.5 - row) * (WGP_H + GAP_Y)


def ramp(t):
    stops = [rgb('#0fb9a4'), rgb('#1b96e6'), rgb('#7350ee')]
    t = max(0, min(1, t)) * 2
    a, b = stops[int(min(t, 1.999))], stops[int(min(t, 1.999)) + 1]
    f = t - int(min(t, 1.999))
    return tuple(a[i] + (b[i] - a[i]) * f for i in range(4))


DIE_W, DIE_H = CORE_W + 2 * 14.1 + 4.4, CORE_H + 4.4


def blocks():
    """芯片的版图，从下往上叠：每一块的名字、中心和宽高，单位是格。floor 照着搭方块，film 照着画硅片的纹路。"""
    for se in range(4):
        for k in range(8):
            ox, oy = wgp_origin(se, k)
            yield 'tray', ox, oy, WGP_W + 0.5, WGP_H + 0.5
            for cu in (-1, 1):
                x0 = ox + cu * (0.65 + 0.45 + 4)
                yield 'l0', ox + cu * (WGP_W / 2 - 0.5), oy, 0.9, WGP_H - 0.1
                for simd in (-1, 1):
                    y0 = oy + simd * (0.175 + 2)
                    yield 'vgpr', x0, oy + simd * (WGP_H / 2 - 0.45), 7.9, 0.82
                    for i in range(32):
                        yield 'lane', x0 + i % 8 - 3.5, y0 + i // 8 - 1.5, 0.84, 0.84
            yield 'lds', ox, oy + 1.65, 1.2, 7.05
            yield 'scalar', ox, oy - 2.78, 1.2, 1.5
            yield 'fetch', ox, oy - 4.4, 1.2, 1.5
    w = (CORE_W - 13 - 1.2 * 2) / 8
    yield 'command', 0, 0, 13, STRIP - 3.4
    for a in range(4):
        yield 'ace' if a in (1, 2) else 'front', (a - 1.5) * 2.9, 0, 2.3, STRIP - 5.0
    for s in (-1, 1):
        for i in range(4):
            x, bw, bh = s * (6.5 + 1.2 + w * (i + 0.5)), (w - 0.9) / 4, (STRIP - 3.4) / 4
            for a in range(16):
                yield 'l2', x + (a // 4 - 1.5) * bw, (a % 4 - 1.5) * bh, bw - 0.16, bh - 0.16
        p = CORE_H / 16
        for i in range(32):
            yield 'l3', s * (CORE_W / 2 + 1.8 + 1.6 + i // 16 * 3.7), CORE_H / 2 - p * (i % 16 + 0.5), 3.2, p - 0.7
        p = CORE_H / 4
        for row in range(4):
            yield 'phy', s * (CORE_W / 2 + 1.8 + 6.9 + 1.2 + 2.1), CORE_H / 2 - p * (row + 0.5), 4.2, p - 0.9


# 每种块多高、什么材质、倒角多大（格），以及在硅片表面上薄膜多厚（纳米，决定反光偏什么颜色）。
KINDS = dict(
    tray=(0.14, TRAY, 0.06, 109), l0=(0.62, L0, 0.14, 188), vgpr=(0.62, VGPR, 0.14, 175), lane=(0.72, LANE, 0.13, 149),
    lds=(0.8, LDS, 0.14, 74), scalar=(0.8, SHARED, 0.14, 74), fetch=(0.8, HEAD, 0.14, 74), command=(0.6, HEAD, 0.25, 63),
    ace=(1.1, SHARED, 0.25, 63), front=(1.1, HEAD, 0.25, 63), l2=(0.95, L2, 0.16, 219), l3=(0.75, L3, 0.2, 202), phy=(0.55, PHY, 0.2, 83),
)


def floor():
    box('base', (DIE_W * Q, DIE_H * Q, 1.0 * Q), (CX, CY, FLOOR + 0.5 * Q), BASE, 0.35 * Q, 'floor')
    count = 0
    for name, x, y, w, h in blocks():
        d, material, bevel, _ = KINDS[name]
        o = box(name, (w * Q, h * Q, d * Q), (CX + x * Q, CY + y * Q, FLOOR + (1.0 + d / 2) * Q), material, bevel * Q, 'floor')
        if name == 'lane':
            o.color = ramp(0.5 + x / CORE_W)
            count += 1
    assert count == 4096


def film(px=12):
    """硅片表面的纹路：每一块的薄膜厚度不同，反光的颜色就不同。一格画 px 个像素。"""
    w, h = round(DIE_W * px), round(DIE_H * px)
    a = np.full((h, w), 122.0, np.float32)
    for name, x, y, bw, bh in blocks():
        l, r, b, t = (round(v * px) for v in (x - bw / 2 + DIE_W / 2, x + bw / 2 + DIE_W / 2, y - bh / 2 + DIE_H / 2, y + bh / 2 + DIE_H / 2))
        a[b:t, l:r] = KINDS[name][3]
    im = bpy.data.images.new('film', w, h, float_buffer=True, is_data=True)
    im.pixels.foreach_set(np.repeat(a[..., None], 4, 2).ravel())
    im.update()
    t = DIE.node_tree
    new, link = t.nodes.new, t.links.new
    geo, mp, tex = new('ShaderNodeNewGeometry'), new('ShaderNodeMapping'), new('ShaderNodeTexImage')
    mp.inputs['Scale'].default_value = (1 / (DIE_W * Q), 1 / (DIE_H * Q), 1)
    mp.inputs['Location'].default_value = (0.5 - CX / (DIE_W * Q), 0.5 - CY / (DIE_H * Q), 0)
    tex.image, tex.extension = im, 'EXTEND'
    b = next(n for n in t.nodes if n.type == 'BSDF_PRINCIPLED')
    link(geo.outputs['Position'], mp.inputs[0]); link(mp.outputs[0], tex.inputs[0]); link(tex.outputs[0], b.inputs['Thin Film Thickness'])


def die_lid():
    w, h = DIE_W * Q, DIE_H * Q
    film()
    # 平着色：硅片是一面平的镜子，带弧度的法线会把反光弄成一团。
    box('die', (w, h, 0.075), (CX, CY, FLOOR + 0.0375), DIE, 0.012, 'lid').data.shade_flat()
    # 芯片四周两圈小电容
    for r, gap in ((0.16, 0.2), (0.34, 0.2)):
        for side in (-1, 1):
            n = int(w / gap)
            for i in range(n):
                box('mlcc', (0.07, 0.11, 0.05), (CX - w / 2 + (i + 0.5) * w / n, CY + side * (h / 2 + r), FLOOR + 0.025), TAN if i % 3 else CHIP, 0.008, 'board')
            n = int(h / gap)
            for i in range(n):
                box('mlcc', (0.11, 0.07, 0.05), (CX + side * (w / 2 + r), CY - h / 2 + (i + 0.5) * h / n, FLOOR + 0.025), TAN if i % 3 else CHIP, 0.008, 'board')


def backplate():
    slab('backplate', [rect(28.0, 11.0, 0.6, -0.6, 0)], -0.72, -0.5, 0.07, SILVER, 'back', 3)


# ── 灯光和相机 ────────────────────────────────────────────────────────────


def world():
    w = bpy.data.worlds.new('studio')
    scene.world = w
    t = w.node_tree
    t.nodes.clear()
    out = t.nodes.new('ShaderNodeOutputWorld')
    bg = t.nodes.new('ShaderNodeBackground')
    ramp = t.nodes.new('ShaderNodeValToRGB')
    sep = t.nodes.new('ShaderNodeSeparateXYZ')
    co = t.nodes.new('ShaderNodeTexCoord')
    mp = t.nodes.new('ShaderNodeMapRange')
    mp.inputs['From Min'].default_value, mp.inputs['From Max'].default_value = -1, 1
    t.links.new(co.outputs['Generated'], sep.inputs[0])
    t.links.new(sep.outputs['Z'], mp.inputs['Value'])
    t.links.new(mp.outputs[0], ramp.inputs[0])
    t.links.new(ramp.outputs[0], bg.inputs[0])
    t.links.new(bg.outputs[0], out.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.30, rgb('#6f7d92')
    e[1].position, e[1].color = 0.86, rgb('#ffffff')
    for p, c in ((0.46, '#8d9bb0'), (0.52, '#dfe6f0'), (0.66, '#a9b6c8')):
        n = e.new(p)
        n.color = rgb(c)
    bg.inputs[1].default_value = 0.5


def area(name, loc, target, size, power, color='#ffffff', spread=math.pi):
    l = bpy.data.lights.new(name, 'AREA')
    l.shape, l.size, l.size_y, l.energy, l.color, l.spread = 'RECTANGLE', size[0], size[1], power, rgb(color)[:3], spread
    o = add(name, l, loc=loc)
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    o.visible_camera = False
    return o


def lights():
    area('key', (-34, -22, 46), (0, 0, 2), (34, 34), 27000, '#fff8ef')
    area('rim', (34, 42, 30), (4, 0, 3), (44, 10), 20000, '#dfeaff')
    area('side', (46, -26, 16), (0, 0, 3), (10, 34), 9000, '#d8fff6')
    area('bounce', (-8, -46, -26), (0, 0, 1), (70, 26), 9500, '#eef4ff')
    area('front', (-10, -54, 12), (0, 0, 3), (64, 16), 13000, '#ffffff')


# 映在硅片上的渐变：首屏那片光的青、蓝、紫，再往粉和橙走一点。
SHEEN = ((0.0, '#0b4a4a'), (0.2, '#17d3bd'), (0.42, '#2f9ff2'), (0.64, '#7d5cf3'), (0.86, '#e268b8'), (1.0, '#f7b98a'))


def sheen(strength=8, size=(7.5, 6.5), angle=35):
    """映在硅片上的渐变光板：只照硅片。硅片反过来也只照见它，别的灯会在平镜面上留下一块死白。位置由 aim 跟着相机摆。"""
    die = bpy.data.objects['die']
    # 板子做成要用的三倍大，渐变只占中间一份，两头是渐变两端的颜色：斜着看时也照不到板子的边。
    x, y = size[0] * 1.5, size[1] * 1.5
    me = bpy.data.meshes.new('sheen')
    me.from_pydata([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], [], [(0, 1, 2, 3)])
    m = bpy.data.materials.new('sheen')
    t = m.node_tree
    t.nodes.clear()
    new, link = t.nodes.new, t.links.new
    co, dot, shift, colors, emit, out = (new(f'ShaderNode{n}') for n in ('TexCoord', 'VectorMath', 'Math', 'ValToRGB', 'Emission', 'OutputMaterial'))
    a = math.radians(angle)
    dot.operation, shift.operation = 'DOT_PRODUCT', 'ADD'
    dot.inputs[1].default_value = (math.cos(a) / size[0], math.sin(a) / size[1], 0)
    shift.inputs[1].default_value = 0.5
    e = colors.color_ramp.elements
    e[0].color, e[1].color = rgb(SHEEN[0][1]), rgb(SHEEN[-1][1])
    for p, c in SHEEN[1:-1]:
        e.new(p).color = rgb(c)
    emit.inputs[1].default_value = strength
    link(co.outputs['Object'], dot.inputs[0]); link(dot.outputs['Value'], shift.inputs[0]); link(shift.outputs[0], colors.inputs[0])
    link(colors.outputs[0], emit.inputs[0]); link(emit.outputs[0], out.inputs[0])
    o = add('sheen', me, material=m)
    o.visible_camera = o.visible_diffuse = o.visible_shadow = False
    only, rest = bpy.data.collections.new('only die'), bpy.data.collections.new('not die')
    only.objects.link(die)
    rest.objects.link(die)
    rest.collection_objects[0].light_linking.link_state = 'EXCLUDE'
    o.light_linking.receiver_collection = only
    for l in bpy.data.objects:
        if l.type == 'LIGHT':
            l.light_linking.receiver_collection = rest


def aim(el, away=60):
    """渐变光板摆到硅片的镜面方向上。相机越低，照见的那一段越往一头滑，拆开的路上反光就跟着流动。"""
    o = bpy.data.objects.get('sheen')
    if not o:
        return
    bpy.context.view_layer.update()
    c = Vector((CX, CY, FLOOR))
    d = (c - cam.location).normalized()
    r = Vector((d.x, d.y, -d.z))
    turn = (-r).to_track_quat('Z', 'Y')
    o.rotation_euler = turn.to_euler()
    o.location = c + r * away + turn @ Vector((1.6 * (50 - el) / 31, 0, 0))


cam = None


def camera(az, el, dist, target=(0, 0, 2), lens=70, roll=0.0, shift=(0, 0)):
    """az：从正前方（-y）往左转多少度；el：俯角。"""
    global cam
    if cam is None:
        c = bpy.data.cameras.new('cam')
        c.clip_start, c.clip_end = 0.5, 2000
        cam = add('cam', c)
        scene.camera = cam
    a, e = math.radians(az), math.radians(el)
    d = Vector((-math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    t = Vector(target)
    cam.location = t + d * dist
    q = (-d).to_track_quat('-Z', 'Y')
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = q @ Matrix.Rotation(math.radians(roll), 3, 'Z').to_quaternion()
    cam.data.lens = lens
    cam.data.shift_x, cam.data.shift_y = shift
    aim(el)


def window(cx, cy, size):
    """像平面不动，只看其中一块：中心 (cx, cy) 和宽 size 都以整幅的宽为 1。这样每一级放大都是严格的等比例缩放。"""
    k = 1 / size
    cam.data.lens *= k
    cam.data.shift_x, cam.data.shift_y = cx * k, cy * k


def spot(p):
    """世界里一点落在像平面哪里（以整幅的宽为 1，中心是原点）。要在 window 之前量。"""
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    v = world_to_camera_view(scene, cam, Vector(p))
    return v.x - 0.5, (v.y - 0.5) * scene.render.resolution_y / scene.render.resolution_x


def pose(shroud_z=0.0, sink_z=0.0, back_z=0.0, spin=0.0, opened=0, on=0.0):
    for name in ('lid', 'floor'):
        for o in group(name).children:
            o.hide_render = (name == 'lid') == bool(opened)
    LANE.node_tree.nodes['on'].outputs[0].default_value = on
    group('shroud').location.z = shroud_z
    group('sink').location.z = sink_z
    group('back').location.z = back_z
    for k in range(3):
        bpy.data.objects[f'fan{k}'].rotation_euler.z = math.radians(spin + k * 11)


def setup(w, h, samples):
    p = bpy.context.preferences.addons['cycles'].preferences
    p.compute_device_type = 'HIP'
    p.get_devices()
    for d in p.devices:
        d.use = d.type == 'HIP'
    r, c = scene.render, scene.cycles
    r.engine = 'CYCLES'
    c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = 'GPU', samples, True, 0.01
    c.use_denoising, c.denoiser, c.denoising_use_gpu = True, 'OPENIMAGEDENOISE', True
    c.max_bounces, c.glossy_bounces, c.transparent_max_bounces = 8, 5, 8
    c.sample_clamp_indirect = 6
    r.film_transparent, r.use_persistent_data = True, True
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = 'PNG', 'RGBA', '8'
    scene.view_settings.view_transform = 'Khronos PBR Neutral'


BOARD = dict(az=20, el=50, dist=84, target=(-0.4, -0.6, 0), lens=78)
CARD = dict(az=26, el=33, dist=66, target=(-0.2, 0, 1.2), lens=64)
OPEN = dict(az=22, el=19, dist=92, target=(-0.3, 0, 6.4), lens=75)
WGP = wgp_origin(2, 1)
CHIP_AT = (CX, CY, FLOOR)
UNIT = (CX + WGP[0] * Q, CY + WGP[1] * Q, FLOOR)
# 从电路板推到一个 WGP：每一级只看像平面里的一小块（宽多少），网页里按比例缩放就能连成一次推近。和 atlasPath.ts 的 SIZE 对得上。
SIZES = dict(board=1.0, z1=0.42, z2=0.19, z3=0.115, z4=0.05, z5=0.0225)


def center(size, c1, c2):
    """推近时画面中心在像平面哪里，和网页里 atlasPath.ts 的 centerAt 是一回事。"""
    a, b, c = SIZES['board'], SIZES['z2'], SIZES['z5']
    m = SIZES['z3']
    if size >= b:
        k = (size - b) / (a - b)
        return c1[0] * (1 - k), c1[1] * (1 - k)
    if size >= m:
        return c1
    k = (size - c) / (m - c)
    return c2[0] + (c1[0] - c2[0]) * k, c2[1] + (c1[1] - c2[1]) * k


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def path(t):
    """镜头：t 从 0 到 1 把整卡拆开，从 1 到 2 移走上面两层、转到电路板正上方。返回相机和姿势。"""
    a, b, c = CARD, OPEN, BOARD
    u, v, k = (a, b, ease(t)) if t <= 1 else (b, c, ease(t - 1))
    lerp = lambda x, y: x + (y - x) * k
    view = {n: tuple(lerp(p, q) for p, q in zip(u[n], v[n])) if n == 'target' else lerp(u[n], v[n]) for n in u}
    if t <= 1:
        return view, dict(shroud_z=10.5 * ease(t / 0.9), sink_z=5.0 * ease((t - 0.12) / 0.88), back_z=-1.6 * ease((t - 0.2) / 0.8), spin=72 * t)
    q = t - 1
    return view, dict(shroud_z=10.5 + 62 * q ** 1.7, sink_z=5.0 + 62 * max(0, q - 0.1) ** 1.7, back_z=-1.6 * (1 - ease(q / 0.7)), spin=72 + 40 * q)


def build():
    shroud(); fans(); sink(); board(); package(); floor(); die_lid(); backplate(); world(); lights(); sheen()


def q(x, y, z=0.0):
    """芯片里的一点，单位是格。"""
    return CX + x * Q, CY + y * Q, FLOOR + (1 + z) * Q


# 标注指着哪里：每个画面几个点，导出成像平面坐标。
ANCHORS = {
    'open': dict(shroud=(14.9, 2.0, 14.4), sink=(14.15, 1.0, 6.7), board=(13.3, 1.0, 0.1), back=(13.2, -4.7, -2.1)),
    'board': dict(chip=(CX, CY + 1.0, FLOOR + 0.1), memory=(CX + 3.3, CY + 4.35, 0.2), power=(6.6, 4.4, 0.6), pcie=(-6.0, -6.3, 0.1), ports=(-14.4, 3.2, 0.9)),
    'z2': dict(die=(CX + 1.0, CY + 0.9, FLOOR + 0.08), substrate=(CX + 2.1, CY - 1.5, FLOOR), memory=(CX, CY + 3.9, 0.2)),
    'z3': dict(engine=q(-SE_W / 2 - 4, CORE_H / 2 - 3), l2=q(30, 0, 1), l3=q(CORE_W / 2 + 5.2, 22), phy=q(CORE_W / 2 + 12, -20), command=q(0, 0, 1), corner=q(-CORE_W / 2, CORE_H / 2)),
    'z5': dict(simd=q(WGP[0] - 5.1 - 2, WGP[1] + 2.2, 0.7), vgpr=q(WGP[0] + 5.1, WGP[1] + WGP_H / 2 - 0.4, 0.6), lds=q(WGP[0], WGP[1] + 1.6, 0.8), l0=q(WGP[0] + WGP_W / 2 - 0.5, WGP[1] - 1, 0.6), scalar=q(WGP[0], WGP[1] - 2.8, 0.8), fetch=q(WGP[0], WGP[1] - 4.4, 0.8)),
}
AWAY = dict(shroud_z=200, sink_z=200)
FRAMES = (20, 22)
SPIN = 360 / 11


def jobs():
    """成片：名字、相机、姿势、窗口、宽度、采样。"""
    out = [('card', *path(0), None, 1920, 320), ('open', *path(1), None, 1920, 320), ('board', BOARD, AWAY, 'board', 1920, 320)]
    for n, extra in (('z1', {}), ('z2', {}), ('z3', dict(opened=1)), ('z4', dict(opened=1)), ('z5', dict(opened=1))):
        out.append((n, BOARD, {**AWAY, **extra}, n, 1920, 320))
    for n in ('z3', 'z4', 'z5'):
        out.append((n + 'on', BOARD, {**AWAY, 'opened': 1, 'on': 1}, n, 1920, 320))
    for part, count in enumerate(FRAMES):
        for i in range(1, count):
            c, p = path(part + i / count)
            out.append((f'{"ab"[part]}{i:02d}', c, p, None, 1200, 160))
    for i in range(1, 8):
        c, p = path(0)
        out.append((f'f{i}', c, {**p, 'spin': SPIN * i / 8}, None, 1920, 200))
    return out


def anchors(w, h):
    """把标注的点和推近的两个目标换成像平面坐标。"""
    scene.render.resolution_x, scene.render.resolution_y = w, h
    r = {}
    for name, points in ANCHORS.items():
        camera(**(OPEN if name == 'open' else BOARD))
        r[name] = {k: [round(v, 5) for v in spot(p)] for k, p in points.items()}
    camera(**BOARD)
    # 芯片平面：lane 顶面上第 (u, v) 格落在像平面的哪里。透视投影，分母也是 u、v 的一次式：
    # x = (p0 + p1·u + p2·v) / (1 + p6·u + p7·v)，y = (p3 + p4·u + p5·v) / 同一个分母。
    bpy.context.view_layer.update()
    see = scene.camera.matrix_world.inverted()
    o, ex, ey = (see @ Vector(q(u, v, 0.72)) for u, v in ((0, 0), (1, 0), (0, 1)))
    f = scene.camera.data.lens / scene.camera.data.sensor_width
    row = [[c[k] for c in (o, ex - o, ey - o)] for k in range(3)]
    far = [-v for v in row[2]]
    r['plane'] = [round(v / far[0], 9) for v in ([f * v for v in row[0]] + [f * v for v in row[1]] + far[1:])]
    def plane(u, v):
        p = r['plane']
        d = 1 + p[6] * u + p[7] * v
        return (p[0] + p[1] * u + p[2] * v) / d, (p[3] + p[4] * u + p[5] * v) / d
    worst = max(math.dist(plane(u, v), spot(q(u, v, 0.72))) for u in (-44, 0, 44) for v in (-52, 0, 52))
    assert worst < 1e-5, worst
    r['simds'] = [[round(ox + cu * 5.1, 2), round(oy + simd * 2.175, 2)] for se in range(4) for k in range(8) for ox, oy in [wgp_origin(se, k)] for cu in (-1, 1) for simd in (-1, 1)]
    r['chip'], r['unit'] = [round(v, 6) for v in spot(CHIP_AT)], [round(v, 6) for v in spot(UNIT)]
    camera(**CARD)
    r['rims'] = [[[round(v, 5) for v in spot((x + (FAN_R + 0.15) * math.cos(a), (FAN_R + 0.15) * math.sin(a), 4.45))] for a in [TAU * i / 60 for i in range(60)]] for x in FAN_X]
    e = [spot((x + FAN_R * 1.02 * math.cos(a), FAN_R * 1.02 * math.sin(a), z)) for x in FAN_X for z in (3.4, 4.5) for a in [TAU * i / 48 for i in range(48)]]
    r['fans'] = [round(v, 5) for v in (min(p[0] for p in e), min(p[1] for p in e), max(p[0] for p in e), max(p[1] for p in e))]
    return r


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    opt = dict(zip(argv[::2], argv[1::2]))
    build()
    setup(1200, 900, 96)
    a = anchors(1200, 900)
    os.makedirs(os.path.join(BUILD, 'final'), exist_ok=True)
    with open(os.path.join(BUILD, 'final', 'anchors.json'), 'w') as f:
        json.dump(a, f)
    wanted = opt.get('--only')
    scale = float(opt.get('--scale', '1'))
    for name, c, p, z, w, spp in jobs():
        if wanted and name not in wanted.split(','):
            continue
        scene.render.resolution_x, scene.render.resolution_y, scene.cycles.samples = int(w * scale), int(w * scale * 3 / 4), int(spp * min(1, scale * 1.5))
        camera(**c)
        pose(**p)
        if z and z != 'board':
            window(*center(SIZES[z], a['chip'], a['unit']), SIZES[z])
        scene.render.filepath = os.path.join(BUILD, 'final', f'{name}.png')
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print(name, round(time.time() - t, 1), '秒', flush=True)
