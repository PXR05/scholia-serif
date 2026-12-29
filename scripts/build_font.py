#!/usr/bin/env python3

from __future__ import annotations

import json
import string
from collections import defaultdict
from pathlib import Path

from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"

BASE_FONT_CANDIDATES = [
    Path("/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Regular.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"),
    Path("/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf"),
]

BOLD_FONT_CANDIDATES = [
    Path("/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Bold.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"),
    Path("/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf"),
]

LOWER_CHARS = list(string.ascii_lowercase)
UPPER_CHARS = list(string.ascii_uppercase)
DIGIT_CHARS = list(string.digits)
SPECIAL_CHARS = [" ", "-"]
PROP_EXTRA_CHARS = list(".,;:!?()[]{}\"'/%+=<>*&#@~^_") + [
    "\u2013",
    "\u2014",
    "\u2018",
    "\u2019",
    "\u201c",
    "\u201d",
]


def find_base_font() -> Path:
    for p in BASE_FONT_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find LiberationSerif-Regular.ttf in {BASE_FONT_CANDIDATES}"
    )


def make_wavy_underline_glyph(width: int, upm: int) -> Glyph:
    pen = TTGlyphPen(None)
    if width <= 0:
        return pen.glyph()

    scale = upm / 2048.0
    y_bot = round(-230.0 * scale)
    y_top = round(-105.0 * scale)
    x0 = round(-10.0 * scale)
    x1 = round(float(width) + 10.0 * scale)

    pen.moveTo((x0, y_bot))
    pen.lineTo((x0, y_top))
    pen.lineTo((x1, y_top))
    pen.lineTo((x1, y_bot))
    pen.closePath()
    return pen.glyph()


def make_dashed_underline_glyph(width: int, upm: int) -> Glyph:
    pen = TTGlyphPen(None)
    if width <= 0:
        return pen.glyph()

    scale = upm / 2048.0
    y_bot = round(-230.0 * scale)
    y_top = round(-105.0 * scale)
    dash = round(150.0 * scale)
    gap = round(130.0 * scale)
    stride = dash + gap

    x = 0
    while x < width:
        x0 = x
        x1 = min(width, x + dash)
        if x1 - x0 >= round(45.0 * scale):
            pen.moveTo((x0, y_bot))
            pen.lineTo((x0, y_top))
            pen.lineTo((x1, y_top))
            pen.lineTo((x1, y_bot))
            pen.closePath()
        x += stride
    return pen.glyph()


def make_scaled_glyph(
    font: TTFont, base_name: str, scale: float, y_offset: int
) -> Glyph:
    glyph_set = font.getGlyphSet()
    tt_pen = TTGlyphPen(glyph_set)
    t_pen = TransformPen(tt_pen, (scale, 0, 0, scale, 0, y_offset))
    glyph_set[base_name].draw(t_pen)
    return tt_pen.glyph()


def find_bold_font() -> Path | None:
    for p in BOLD_FONT_CANDIDATES:
        if p.exists():
            return p
    return None


def make_empty_glyph() -> Glyph:
    return TTGlyphPen(None).glyph()


def make_single_component_glyph(base_name: str) -> Glyph:
    g = Glyph()
    g.numberOfContours = -1
    c = GlyphComponent()
    c.glyphName = base_name
    c.x = 0
    c.y = 0
    c.flags = 0x0002 | 0x0004
    g.components = [c]
    return g


def make_composite_glyph(base_name: str, overlay_name: str) -> Glyph:
    g = Glyph()
    g.numberOfContours = -1
    g.components = []

    c1 = GlyphComponent()
    c1.glyphName = base_name
    c1.x = 0
    c1.y = 0
    c1.flags = 0x0002 | 0x0004

    c2 = GlyphComponent()
    c2.glyphName = overlay_name
    c2.x = 0
    c2.y = 0
    c2.flags = 0x0002 | 0x0004

    g.components.extend([c1, c2])
    return g


def rename_font(
    font: TTFont, family: str = "Scholia Serif", subfamily: str = "Regular"
) -> None:
    name_table = font["name"]
    ps_name = f"{family.replace(' ', '')}-{subfamily}"
    full_name = f"{family} {subfamily}"
    unique_id = f"1.000;SCHOLIA;{ps_name}"

    records = {
        1: family,
        2: subfamily,
        3: unique_id,
        4: full_name,
        5: "Version 1.000",
        6: ps_name,
        16: family,
        17: subfamily,
    }
    for name_id, value in records.items():
        name_table.setName(value, name_id, 3, 1, 0x0409)
        name_table.setName(value, name_id, 1, 0, 0)


def char_to_class(ch: str) -> str:
    if ch == " ":
        return "@c_sp"
    if ch == "-":
        return "@c_hy"
    if ch in string.ascii_lowercase:
        return f"@c_{ch}"
    raise ValueError(f"Unsupported phrase character: {ch!r}")


DELIM_CHARS = [" ", ".", ",", ";", ":", ")", "?", "!"]

MULTIWORD_REWRITE_GOALS = {
    "examine": "state focus",
    "explain": "state finding",
    "shows": "state result",
    "showing": "state result",
    "summarize": "state scope",
    "summarizes": "state scope",
    "use": "simplify phrasing",
    "uses": "simplify phrasing",
    "key": "state why key",
    "detail": "be specific",
}

EXPLICIT_REWRITE_CUES = {
    "be specific",
    "cite metrics",
    "describe steps",
    "name fields",
    "quantify",
    "quantify gain",
    "state effect",
    "state impact",
    "state focus",
    "state finding",
    "state result",
    "state scope",
    "simplify phrasing",
    "state why key",
    "be direct",
}


def classify_suggestion(
    phrase: str, raw_sug: str, is_soft: bool = False
) -> tuple[str, str]:
    s = raw_sug.strip().lower()
    if not s or not all(c in string.ascii_lowercase or c in {" ", "-"} for c in s):
        return ("rewrite", "be direct")
    if s == "rephrase":
        return ("rewrite", "be direct")
    if s.startswith("cut "):
        return ("cut", s[4:].strip())
    if s == "cut":
        return ("cut", "filler")
    if s in EXPLICIT_REWRITE_CUES:
        return ("rewrite", s)
    if not is_soft and " " in phrase and s in MULTIWORD_REWRITE_GOALS:
        return ("rewrite", MULTIWORD_REWRITE_GOALS[s])
    return ("replace", s)


def sug_char_to_glyph(ch: str, cmap: dict[int, str], suffix: str) -> str:
    if ch == " ":
        return "space.sug"
    if ch == "-":
        return f"hyphen.{suffix}"
    if ch in string.ascii_lowercase:
        return f"{cmap[ord(ch)]}.{suffix}"
    raise ValueError(f"Unsupported suggestion char: {ch!r}")


def format_suggestion_glyphs(kind: str, text: str, cmap: dict[int, str]) -> list[str]:
    suf = {"replace": "sug", "rewrite": "rew", "cut": "cut"}[kind]
    return [
        "space.sug",
        *[sug_char_to_glyph(c, cmap, suf) for c in text],
    ]


def build_fea(
    phrases_data: list[dict],
    soft_words_data: list[dict],
    cmap: dict[int, str],
    prop_glyphs: list[str],
) -> tuple[str, list[str]]:
    lines: list[str] = [
        "languagesystem DFLT dflt;",
        "languagesystem latn dflt;",
        "",
    ]

    for ch in LOWER_CHARS:
        g_lo = cmap[ord(ch)]
        g_up = cmap[ord(ch.upper())]
        lines.append(f"@c_{ch} = [{g_lo} {g_up}];")
        lines.append(f"@s_{ch} = [{g_lo}.s {g_up}.s];")
    lines.append(f"@c_sp = [{cmap[ord(' ')]}];")
    lines.append(f"@c_hy = [{cmap[ord('-')]}];")

    lines.append(f"@prop_plain = [{' '.join(prop_glyphs)}];")
    lines.append(f"@prop_state = [{' '.join(f'{g}.s' for g in prop_glyphs)}];")

    word_glyphs = []
    word_glyphs_s = []
    for ch in LOWER_CHARS + UPPER_CHARS:
        g = cmap[ord(ch)]
        word_glyphs.extend([g, f"{g}.t1", f"{g}.t2"])
        word_glyphs_s.extend([f"{g}.s", g, f"{g}.t1", f"{g}.t2"])
    for ch in DIGIT_CHARS:
        g = cmap[ord(ch)]
        word_glyphs.append(g)
        word_glyphs_s.extend([f"{g}.s", g])
    lines.append(f"@wordchar = [{' '.join(word_glyphs)}];")
    lines.append(f"@wordchar_s = [{' '.join(word_glyphs_s)}];")
    lines.append("")

    mark_chars = LOWER_CHARS + UPPER_CHARS + SPECIAL_CHARS
    for tier in (1, 2):
        lines.append(f"lookup mark_t{tier} {{")
        for ch in mark_chars:
            g = cmap[ord(ch)]
            lines.append(f"  sub {g} by {g}.t{tier};")
        lines.append(f"}} mark_t{tier};")
        lines.append("")

    lines.append("lookup mark_s_to_t2 {")
    for ch in LOWER_CHARS + UPPER_CHARS:
        g = cmap[ord(ch)]
        lines.append(f"  sub {g}.s by {g}.t2;")
    lines.append("} mark_s_to_t2;")
    lines.append("")

    lines.append("lookup mark_to_s {")
    for ch in LOWER_CHARS + UPPER_CHARS:
        g = cmap[ord(ch)]
        lines.append(f"  sub {g} by {g}.s;")
    lines.append("} mark_to_s;")
    lines.append("")

    by_first: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    sug_to_id: dict[tuple[str, str], int] = {}
    suggestions: list[tuple[str, str]] = []
    emit_needed: dict[tuple[int, int], set[str]] = defaultdict(set)
    emit_s_needed: dict[int, set[str]] = defaultdict(set)

    def get_sid(phrase: str, sug_str: str, is_soft: bool = False) -> int:
        key = classify_suggestion(phrase, sug_str, is_soft=is_soft)
        if key not in sug_to_id:
            sug_to_id[key] = len(suggestions)
            suggestions.append(key)
        return sug_to_id[key]

    seen = set()
    for item in phrases_data:
        p = item["phrase"].strip().lower()
        tier = int(item.get("tier", 1))
        if not p or p in seen:
            continue
        if not all(c in string.ascii_lowercase or c in {" ", "-"} for c in p):
            continue
        seen.add(p)
        sid = get_sid(p, item.get("suggestion", "rephrase"), is_soft=False)
        by_first[p[0]].append((p, tier, sid))
        emit_needed[(tier, sid)].add(p[-1])

    soft_by_first: dict[str, list[tuple[str, int]]] = defaultdict(list)
    seen_soft = set()
    for item in soft_words_data:
        w = item["word"].strip().lower()
        if not w or w in seen_soft or not all(c in string.ascii_lowercase for c in w):
            continue
        seen_soft.add(w)
        sid = get_sid(w, item.get("suggestion", "rephrase"), is_soft=True)
        soft_by_first[w[0]].append((w, sid))
        emit_s_needed[sid].add(w[-1])

    for (tier, sid), last_chars in sorted(emit_needed.items()):
        lines.append(f"lookup emit_t{tier}_s{sid} {{")
        for ch in sorted(last_chars):
            if ch in string.ascii_lowercase:
                g_lo = cmap[ord(ch)]
                g_up = cmap[ord(ch.upper())]
                lines.append(f"  sub {g_lo} by {g_lo}.t{tier} tag_s{sid};")
                lines.append(f"  sub {g_up} by {g_up}.t{tier} tag_s{sid};")
            else:
                g = cmap[ord(ch)]
                lines.append(f"  sub {g} by {g}.t{tier} tag_s{sid};")
        lines.append(f"}} emit_t{tier}_s{sid};")
        lines.append("")

    for sid, last_chars in sorted(emit_s_needed.items()):
        lines.append(f"lookup emit_soft_s{sid} {{")
        for ch in sorted(last_chars):
            g_lo = cmap[ord(ch)]
            g_up = cmap[ord(ch.upper())]
            lines.append(f"  sub {g_lo}.s by {g_lo}.t2 tag_s{sid};")
            lines.append(f"  sub {g_up}.s by {g_up}.t2 tag_s{sid};")
        lines.append(f"}} emit_soft_s{sid};")
        lines.append("")

    active_letters = sorted(by_first.keys())
    for letter in active_letters:
        group = sorted(by_first[letter], key=lambda x: (-len(x[0]), x[0]))
        lines.append(f"lookup calt_{letter} {{")
        lines.append(f"  ignore sub @wordchar @c_{letter}';")
        for phrase, tier, sid in group:
            tokens = [char_to_class(c) for c in phrase]
            marked_ignore = " ".join(f"{t}'" for t in tokens)
            if len(tokens) == 1:
                marked_sub = f"{tokens[0]}' lookup emit_t{tier}_s{sid}"
            else:
                head = " ".join(f"{t}' lookup mark_t{tier}" for t in tokens[:-1])
                tail = f"{tokens[-1]}' lookup emit_t{tier}_s{sid}"
                marked_sub = f"{head} {tail}"
            lines.append(f"  ignore sub {marked_ignore} @wordchar;")
            lines.append(f"  sub {marked_sub};")
        lines.append(f"}} calt_{letter};")
        lines.append("")

    soft_letters = sorted(soft_by_first.keys())
    for letter in soft_letters:
        group = sorted(soft_by_first[letter], key=lambda x: (-len(x[0]), x[0]))
        lines.append(f"lookup soft_first_{letter} {{")
        lines.append(f"  ignore sub @wordchar @c_{letter}';")
        for word, _ in group:
            tokens = [char_to_class(c) for c in word]
            marked_ignore = " ".join(f"{t}'" for t in tokens)
            head = " ".join(tokens[:-1])
            tail = f"{tokens[-1]}' lookup mark_to_s"
            lines.append(f"  ignore sub {marked_ignore} @wordchar;")
            lines.append(f"  sub {head} {tail};")
        lines.append(f"}} soft_first_{letter};")
        lines.append("")

    if soft_letters:
        lines.append("lookup soft_propagate {")
        lines.append("  sub @prop_state @prop_plain' by @prop_state;")
        lines.append("} soft_propagate;")
        lines.append("")

    for letter in soft_letters:
        group = sorted(soft_by_first[letter], key=lambda x: (-len(x[0]), x[0]))
        lines.append(f"lookup soft_second_{letter} {{")
        lines.append(f"  ignore sub @wordchar_s @s_{letter}';")
        for word, sid in group:
            tokens = [f"@s_{c}" for c in word]
            marked_ignore = " ".join(f"{t}'" for t in tokens)
            head = " ".join(f"{t}' lookup mark_s_to_t2" for t in tokens[:-1])
            tail = f"{tokens[-1]}' lookup emit_soft_s{sid}"
            lines.append(f"  ignore sub {marked_ignore} @wordchar_s;")
            lines.append(f"  sub {head} {tail};")
        lines.append(f"}} soft_second_{letter};")
        lines.append("")

    delim_glyphs: list[str] = []
    for ch in DELIM_CHARS:
        cp = ord(ch)
        if cp in cmap:
            g = cmap[cp]
            delim_glyphs.append(g)
            if g in prop_glyphs:
                delim_glyphs.append(f"{g}.s")
    lines.append(f"@sug_delim = [{' '.join(delim_glyphs)}];")
    lines.append("")

    for sid, (kind, text) in enumerate(suggestions):
        sug_glyphs = format_suggestion_glyphs(kind, text, cmap)
        sug_str = " ".join(sug_glyphs)
        lines.append(f"lookup emit_delim_s{sid} {{")
        for dg in delim_glyphs:
            lines.append(f"  sub {dg} by {sug_str} {dg};")
        lines.append(f"}} emit_delim_s{sid};")
        lines.append("")

    lines.append("lookup expand_suggestions {")
    for sid in range(len(suggestions)):
        lines.append(f"  sub tag_s{sid} @sug_delim' lookup emit_delim_s{sid};")
    lines.append("} expand_suggestions;")
    lines.append("")

    lines.append("feature calt {")
    for letter in active_letters:
        lines.append(f"  lookup calt_{letter};")
    for letter in soft_letters:
        lines.append(f"  lookup soft_first_{letter};")
    if soft_letters:
        lines.append("  lookup soft_propagate;")
    for letter in soft_letters:
        lines.append(f"  lookup soft_second_{letter};")
    lines.append("} calt;")
    lines.append("")

    lines.append("feature liga {")
    lines.append("  lookup expand_suggestions;")
    lines.append("} liga;")
    lines.append("")

    return "\n".join(lines), suggestions


def main():
    base_path = find_base_font()
    phrases_path = DIST_DIR / "phrases.json"
    soft_path = DIST_DIR / "soft_words.json"
    with open(phrases_path, "r", encoding="utf-8") as fh:
        phrases_data = json.load(fh)
    soft_words_data = (
        json.loads(soft_path.read_text(encoding="utf-8")) if soft_path.exists() else []
    )

    print(f"Base font: {base_path}")
    print(
        f"Loaded {len(phrases_data)} exact/template phrases and {len(soft_words_data)} soft-pair words"
    )

    font = TTFont(base_path)
    upm = font["head"].unitsPerEm
    cmap = font.getBestCmap()
    glyf = font["glyf"]
    hmtx = font["hmtx"]
    glyph_order = list(font.getGlyphOrder())

    ul_t1_by_width: dict[int, str] = {}
    ul_t2_by_width: dict[int, str] = {}
    colr_layers: dict[str, list[tuple[str, int]]] = {}

    target_chars = LOWER_CHARS + UPPER_CHARS + SPECIAL_CHARS
    for ch in target_chars:
        base_g = cmap[ord(ch)]
        adv, lsb = hmtx[base_g]

        if adv not in ul_t1_by_width:
            u1_name = f"ul_t1_w{adv}"
            glyf[u1_name] = make_wavy_underline_glyph(adv, upm)
            hmtx[u1_name] = (adv, 0)
            glyph_order.append(u1_name)
            ul_t1_by_width[adv] = u1_name

            u2_name = f"ul_t2_w{adv}"
            glyf[u2_name] = make_dashed_underline_glyph(adv, upm)
            hmtx[u2_name] = (adv, 0)
            glyph_order.append(u2_name)
            ul_t2_by_width[adv] = u2_name

        u1 = ul_t1_by_width[adv]
        u2 = ul_t2_by_width[adv]

        for tier, ul_name, pal_idx in ((1, u1, 0), (2, u2, 1)):
            var_name = f"{base_g}.t{tier}"
            if ch == " ":
                glyf[var_name] = (
                    make_wavy_underline_glyph(adv, upm)
                    if tier == 1
                    else make_dashed_underline_glyph(adv, upm)
                )
                colr_layers[var_name] = [(ul_name, pal_idx)]
            else:
                glyf[var_name] = make_composite_glyph(base_g, ul_name)
                colr_layers[var_name] = [(base_g, 0xFFFF), (ul_name, pal_idx)]
            hmtx[var_name] = (adv, lsb)
            glyph_order.append(var_name)

    bold_path = find_bold_font()
    sug_src_font = TTFont(bold_path) if bold_path else font
    sug_src_cmap = sug_src_font.getBestCmap()
    sug_src_hmtx = sug_src_font["hmtx"]
    sug_scale = 0.66
    sug_y = round(460 * (upm / 2048.0))

    def add_superscript_variants(src_ch: str, stem: str) -> None:
        src_g = sug_src_cmap[ord(src_ch)]
        adv, lsb = sug_src_hmtx[src_g]
        s_adv = max(1, round(adv * sug_scale))
        s_lsb = round(lsb * sug_scale)
        primary = f"{stem}.sug"
        glyf[primary] = make_scaled_glyph(sug_src_font, src_g, sug_scale, sug_y)
        hmtx[primary] = (s_adv, s_lsb)
        glyph_order.append(primary)
        colr_layers[primary] = [(primary, 2)]
        for suf, pal_idx in (("rew", 3), ("cut", 4)):
            vname = f"{stem}.{suf}"
            glyf[vname] = make_single_component_glyph(primary)
            hmtx[vname] = (s_adv, s_lsb)
            glyph_order.append(vname)
            colr_layers[vname] = [(primary, pal_idx)]

    for ch in LOWER_CHARS:
        base_g = cmap[ord(ch)]
        add_superscript_variants(ch, base_g)

    add_superscript_variants("-", "hyphen")

    sp_adv, _ = hmtx[cmap[ord(" ")]]
    glyf["space.sug"] = make_empty_glyph()
    hmtx["space.sug"] = (max(1, round(sp_adv * 0.65)), 0)
    glyph_order.append("space.sug")

    prop_chars = (
        LOWER_CHARS + UPPER_CHARS + DIGIT_CHARS + SPECIAL_CHARS + PROP_EXTRA_CHARS
    )
    prop_glyphs: list[str] = []
    seen_prop = set()
    for ch in prop_chars:
        cp = ord(ch)
        if cp not in cmap:
            continue
        base_g = cmap[cp]
        if base_g in seen_prop:
            continue
        seen_prop.add(base_g)
        prop_glyphs.append(base_g)
        s_name = f"{base_g}.s"
        adv, lsb = hmtx[base_g]
        if ch == " ":
            glyf[s_name] = make_empty_glyph()
        else:
            glyf[s_name] = make_single_component_glyph(base_g)
        hmtx[s_name] = (adv, lsb)
        glyph_order.append(s_name)

    fea_code, suggestions = build_fea(phrases_data, soft_words_data, cmap, prop_glyphs)
    print(f"Unique inline editorial suggestions: {len(suggestions)}")

    for sid in range(len(suggestions)):
        tname = f"tag_s{sid}"
        glyf[tname] = make_empty_glyph()
        hmtx[tname] = (0, 0)
        glyph_order.append(tname)

    font.setGlyphOrder(glyph_order)

    palettes = [
        [
            (0xDC / 255.0, 0x26 / 255.0, 0x26 / 255.0, 1.0),
            (0xF5 / 255.0, 0x9E / 255.0, 0x0B / 255.0, 1.0),
            (0x0F / 255.0, 0x76 / 255.0, 0x6E / 255.0, 1.0),
            (0x43 / 255.0, 0x38 / 255.0, 0xCA / 255.0, 1.0),
            (0xBE / 255.0, 0x12 / 255.0, 0x3C / 255.0, 1.0),
        ]
    ]
    font["CPAL"] = buildCPAL(palettes)
    font["COLR"] = buildCOLR(colr_layers)

    if "GSUB" in font:
        del font["GSUB"]

    addOpenTypeFeaturesFromString(font, fea_code, tables=["GSUB"])
    rename_font(font, family="Scholia Serif", subfamily="Regular")

    ttf_path = DIST_DIR / "ScholiaSerif.ttf"
    font.save(ttf_path)
    ttf_size = ttf_path.stat().st_size

    woff2_path = DIST_DIR / "ScholiaSerif.woff2"
    font.flavor = "woff2"
    font.save(woff2_path)
    woff2_size = woff2_path.stat().st_size

    print(f"Built {ttf_path} ({ttf_size / 1024:.1f} KB)")
    print(f"Built {woff2_path} ({woff2_size / 1024:.1f} KB)")
    print(f"Total glyphs: {len(font.getGlyphOrder())}")


if __name__ == "__main__":
    main()
