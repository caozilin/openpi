"""Generate editable SVG and matching PDF/PNG. Run with /usr/bin/python3 (PyGObject)."""

# ruff: noqa: RUF001  -- Chinese punctuation and mathematical symbols in the figure
from pathlib import Path
from xml.sax.saxutils import escape

import cairo
import gi

gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg  # noqa: E402

root = Path(__file__).resolve().parent
W, H = 1720, 1180
ink = "#142D45"
sub = "#415C73"
line = "#CBD9E2"
gray = "#F3F7FA"
blue = "#20599F"
bbg = "#EAF2FE"
teal = "#006D65"
tbg = "#DDF5EF"
coral = "#B64320"
cbg = "#FFEBDE"
svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    "<title>LaWAM 动作流与双 Token Flow Matching 架构对照</title>",
    "<desc>两条流共享同一 DiT。动作读动作，容差读动作和容差，预测结果按控制步对齐。</desc>",
]


def box(x, y, w, h, fill="white", stroke="none", r=14, sw=2):
    svg.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    )


def text(x, y, s, size=24, color=ink, *, bold=False, align="middle"):
    weight = 700 if bold else 400
    svg.append(
        f'<text x="{x}" y="{y}" font-family="Noto Sans SC, sans-serif" font-weight="{weight}" font-size="{size}" text-anchor="{align}" fill="{color}">{escape(s)}</text>'
    )


def path(d, c=sub, w=2.5, dash=""):
    svg.append(
        f'<path d="{d}" stroke="{c}" stroke-linecap="round" stroke-linejoin="round" stroke-width="{w}" fill="none" stroke-dasharray="{dash or "none"}"/>'
    )


def arrow(x, y, d="down", c=sub):
    tip = {"down": "l-7 -12 h14 Z", "right": "l-12 -7 v14 Z", "left": "l12 -7 v14 Z"}[d]
    svg.append(f'<path d="M{x} {y} {tip}" fill="{c}"/>')


def down(x, y, end, c=sub):
    path(f"M{x} {y} V{end - 7}", c, 3)
    arrow(x, end, c=c)


def module(x, y, w, title, detail, color, bg, height=76):
    box(x - w / 2, y, w, height, bg, color, 12, 1.8)
    text(x, y + 32, title, 25, color, bold=True)
    text(x, y + 60, detail, 19, color)


def tokens(x, y, letter, color, bg):
    for i in range(8):
        left = x - 151 + 38 * i
        box(left, y, 35, 42, bg, color, 6, 1.6)
        text(left + 17.5, y + 28, letter + str(i + 1), 18, color, bold=True)


def condition(start, stop, mid, title):
    box(start, 197, stop - start, 62, gray, line, 10)
    text((start + stop) / 2, 237, title, 21, sub, bold=True)
    path(f"M{start + 13} 259 V615 H{mid - 7}", sub, 2.5, "7 6")
    arrow(mid, 615, "right")


box(0, 0, W, H, "#FFFFFF", r=0)
text(44, 60, "LaWAM  |  从单动作流到双 Token Flow Matching", 42, ink, bold=True, align="start")
text(
    46,
    102,
    "双视角 + 语言指令     /     Panda  ·  10 Hz     /     每次预测 8 步，执行前 5 步后重规划",
    23,
    sub,
    bold=False,
    align="start",
)
for x, c, t in [(1215, blue, "动作"), (1340, coral, "新增容差"), (1517, teal, "共享网络")]:
    box(x, 78, 20, 20, c, r=5)
    text(x + 31, 97, t, 21, ink, bold=True, align="start")
box(37, 128, 465, 876, "white", line, 22)
box(524, 128, 1158, 876, "white", line, 22)
text(66, 174, "A    原版  Action7", 29, ink, bold=True, align="start")
text(555, 174, "B    改版  Action7 + Tolerance Tokens", 29, ink, bold=True, align="start")
condition(58, 481, 110, "当前视觉  ·  预测未来视觉  ·  VLM")
condition(548, 1334, 595, "原有世界模型条件不变   /   当前视觉  ·  预测未来视觉  ·  VLM")
for x, letter, c, bg in [(283, "A", blue, bbg), (766, "A", blue, bbg), (1162, "T", coral, cbg)]:
    is_a = letter == "A"
    text(x, 307, "带噪动作" if is_a else "带噪容差", 24, c, bold=True)
    down(x, 321, 349, c)
    module(
        x,
        350,
        310,
        "原动作编码器" if is_a else "独立容差编码器",
        "保留 32 维内部投影" if is_a else "六向幅值 → 隐藏特征",
        c,
        bg,
    )
    down(x, 426, 457, c)
    tokens(x, 459, letter, c, bg)
    down(x, 501, 538, c)
    down(x, 704, 740, c)
    module(x, 742, 310, "原动作解码器" if is_a else "独立容差解码器", "动作速度场" if is_a else "容差速度场", c, bg)
    down(x, 818, 854, c)
    box(x - 155, 856, 310, 84, c, r=12)
    text(x, 892, "actions   [8, 7]" if is_a else "rotation_tolerance   [8, 6]", 22, "white", bold=True)
    text(x, 922, "位移、旋转、夹爪" if is_a else "三个旋转轴的正负边界 · rad", 18, "white")
box(110, 539, 346, 165, tbg, teal, 14)
text(283, 587, "Action DiT", 28, teal, bold=True)
text(283, 633, "动作 Token 互相可见", 22, teal)
text(283, 667, "交叉注意力读取视觉与语言", 20, teal)
box(595, 539, 738, 165, tbg, teal, 14)
text(964, 581, "同一个 Action DiT  ·  每层自注意力使用分块掩码", 24, teal, bold=True)
for x, c, t in [(766, blue, "A  只读 A"), (1162, coral, "T  读取 A 和 T")]:
    box(x - 118, 607, 236, 60, "white", c, 10)
    text(x, 646, t, 23, c, bold=True)
path("M885 637 H1034", teal, 3)
arrow(1043, 637, "right", teal)
text(964, 623, "信息流", 18, teal, bold=True)
text(964, 693, "共享条件与时间编码，分别预测两个速度场", 19, teal)
text(278, 981, "欧拉积分后取有效的 7 个通道", 19, sub)
text(964, 981, "两条流同步欧拉积分   /   同一步的动作与容差一起交给控制器", 20, sub)
path("M1358 201 V962", line, 2)
text(1514, 234, "注意力可见性", 25, ink, bold=True)
text(1514, 270, "行查询，列提供信息", 19, sub)
text(1485, 327, "A", 25, blue, bold=True)
text(1588, 327, "T", 25, coral, bold=True)
for y, t, c in [(343, "A", blue), (431, "T", coral)]:
    text(1400, y + 52, t, 25, c, bold=True)
    for x in [1438, 1541]:
        blocked = y == 343 and x == 1541
        box(x, y, 94, 79, "#FEF1ED" if blocked else tbg, r=10)
        text(x + 47, y + 49, "屏蔽" if blocked else "可见", 21, coral if blocked else teal, bold=True)
text(1514, 554, "A 无法读取 T", 23, coral, bold=True)
text(1514, 593, "前缀同样屏蔽 T", 19, sub)
path("M1386 635 H1640", line, 2)
text(1514, 687, "同一控制步", 24, ink, bold=True)
text(1514, 728, "A₁ 与 T₁ 时间对齐", 20, sub)
text(1514, 772, "独立高斯噪声", 21, sub)
text(1514, 811, "共享流时间 τ", 21, sub)
path("M1386 855 H1640", line, 2)
text(1514, 903, "8 + 8 个有效 Token", 21, ink, bold=True)
text(1514, 941, "原动作维度保持 7", 20, sub)
box(37, 1027, 1645, 124, gray, r=18)
text(67, 1075, "冻结训练", 24, teal, bold=True, align="start")
text(
    217,
    1075,
    "只更新橙色编码器和解码器。原动作模型保持冻结，容差损失仍通过 DiT 回传到容差编码器。",
    23,
    ink,
    bold=False,
    align="start",
)
text(67, 1120, "联合训练", 24, teal, bold=True, align="start")
text(
    217,
    1120,
    "动作损失 + λ × 容差损失 + 原世界模型损失。单向掩码限制前向读取，共享参数仍会收到容差梯度。",
    23,
    ink,
    bold=False,
    align="start",
)
svg.append("</svg>")
data = "\n".join(svg).encode()
(root / "architecture.svg").write_bytes(data)
handle = Rsvg.Handle.new_from_data(data)
for ext, scale in [("pdf", 0.6), ("png", 2)]:
    dest = root / f"architecture.{ext}"
    target = (
        cairo.PDFSurface(str(dest), W * scale, H * scale)
        if ext == "pdf"
        else cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W * scale), int(H * scale))
    )
    ctx = cairo.Context(target)
    ctx.scale(scale, scale)
    view = Rsvg.Rectangle()
    view.x = view.y = 0
    view.width = W
    view.height = H
    handle.render_document(ctx, view)
    if ext == "png":
        target.write_to_png(str(dest))
    target.finish()
