"""
Build the complete Psychophysiology (Wiley) submission package in:
  e:\\mi方向的\\submission_package_psychophysiology\\

Outputs:
  - manuscript_psychophysiology.docx  (APA 7th Word manuscript with Title Page,
    Impact Statement, Abstract, full text, Equations 1-4, Table 1, embedded 300 DPI
    Figures 1-7, and APA 7th References parsed from references.bib)
  - supplementary_materials_psychophysiology.docx & .pdf (Figs S1-S2, Tables S1-S5, Note)
  - cover_letter_psychophysiology.docx & .txt
  - impact_statement.txt
  - abstract_plain_text.txt
  - Figure_1.pdf .. Figure_7.pdf & Figure_1.png .. Figure_7.png (300 DPI)
  - Figure_S1.pdf, Figure_S2.pdf
  - Supplementary_Table_S1.csv, Supplementary_Table_S5_Split_Half_Reliability.csv
  - SUBMISSION_GUIDE_PSYCHOPHYSIOLOGY.txt (upload checklist + 5 suggested reviewers)
"""

import os
import re
import shutil
import unicodedata
from datetime import datetime
from pathlib import Path
import fitz
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

ROOT = Path(r"e:\mi方向的")
OUT = ROOT / "submission_package_psychophysiology"
OUT.mkdir(exist_ok=True)

IMPACT_STATEMENT = (
    "Across three public human EEG cohorts, motor execution and motor imagery showed "
    "a reproducible crossover between broadband aperiodic and periodic mu lateralization. "
    "Bilateral comparisons in the largest cohort (n = 109) showed that stronger imagery "
    "mu lateralization reflected relative preservation of ipsilateral mu rather than deeper "
    "contralateral suppression, and resting mu power tracked imagery lateralization in two "
    "cohorts. Separating rhythmic and broadband layers clarifies how motor EEG distinguishes "
    "covert imagery from overt movement."
)

FIG_MAP = {
    "figures/five_stage_pipeline_editable.pdf": "Figure_1",
    "figures/fig1_double_dissociation.pdf": "Figure_2",
    "figures/fig2_source_network.pdf": "Figure_3",
    "figures/fig3_modality_temporal.pdf": "Figure_4",
    "figures/fig4_trait_vs_state.pdf": "Figure_5",
    "figures/fig5_specificity_controls.pdf": "Figure_6",
    "figures/fig6_mechanism_editable.pdf": "Figure_7",
}


# ---------------------------------------------------------------------------
# 1. LaTeX accent & BibTeX parser -> APA 7th citations & references
# ---------------------------------------------------------------------------
LATEX_ACCENTS = {
    r"{\`e}": "è", r"\`e": "è",
    r"{\'e}": "é", r"{\'a}": "á", r"{\'i}": "í", r"{\'o}": "ó", r"{\'u}": "ú", r"{\'c}": "ć",
    r"{\"u}": "ü", r"{\"a}": "ä", r"{\"o}": "ö", r"{\"O}": "Ö",
    r"{\c{c}}": "ç", r"{\~n}": "ñ", r"{\v{s}}": "š",
    r"\'e": "é", r"\'a": "á", r"\'i": "í", r"\'o": "ó", r"\'c": "ć",
    r"\"u": "ü", r"\"a": "ä", r"\"o": "ö", r"\"O": "Ö",
    r"\c{c}": "ç", r"\~n": "ñ",
}


def decode_latex_accents(s: str) -> str:
    for k, v in LATEX_ACCENTS.items():
        s = s.replace(k, v)
    s = s.replace(r"\&", "&").replace("---", "—").replace("--", "–")
    s = re.sub(r"\$([^$]+)\$", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def parse_bibtex(bib_path: Path):
    text = bib_path.read_text(encoding="utf-8")
    entries = {}
    chunks = re.split(r"(?=@\w+\{)", text)
    for ch in chunks:
        ch = ch.strip()
        if not ch.startswith("@"):
            continue
        m = re.match(r"@(\w+)\{([^,]+),", ch)
        if not m:
            continue
        etype, key = m.group(1).lower(), m.group(2).strip()
        fields = {}
        i = m.end()
        n = len(ch)
        while i < n:
            fm = re.match(r"\s*(\w+)\s*=\s*\{", ch[i:])
            if not fm:
                i += 1
                continue
            fname = fm.group(1).lower()
            j = i + fm.end()
            depth = 1
            start_val = j
            while j < n and depth > 0:
                if ch[j] == "{":
                    depth += 1
                elif ch[j] == "}":
                    depth -= 1
                j += 1
            fields[fname] = ch[start_val : j - 1].strip()
            i = j
        entries[key] = {"type": etype, "key": key, "fields": fields}
    return entries


def split_authors(author_str: str):
    raw_list = [a.strip() for a in re.split(r"\s+and\s+", author_str) if a.strip()]
    parsed = []
    for a in raw_list:
        a_dec = decode_latex_accents(a)
        if "," in a_dec:
            last, first = [x.strip() for x in a_dec.split(",", 1)]
        else:
            parts = a_dec.split()
            last, first = parts[-1], " ".join(parts[:-1])
        # Build initials preserving hyphenated first names (e.g. Jean-Francois -> J.-F.)
        inits = []
        for tok in first.split():
            if "-" in tok:
                inits.append("-".join(p[0].upper() + "." for p in tok.split("-") if p))
            else:
                inits.append(tok[0].upper() + ".")
        parsed.append((last, " ".join(inits)))
    return parsed


def format_intext_single(entry) -> tuple[str, tuple]:
    authors = split_authors(entry["fields"]["author"])
    yr = entry["fields"]["year"]
    if len(authors) == 1:
        cite_str = f"{authors[0][0]}, {yr}"
    elif len(authors) == 2:
        cite_str = f"{authors[0][0]} & {authors[1][0]}, {yr}"
    else:
        cite_str = f"{authors[0][0]} et al., {yr}"
    sort_key = (authors[0][0].lower(), yr, entry["key"])
    return cite_str, sort_key


def build_apa_reference_runs(entry):
    """Return list of (text, italic) tuples for an APA 7th reference entry, plus sort_key."""
    f = entry["fields"]
    authors = split_authors(f["author"])
    yr = f["year"]
    title = decode_latex_accents(f["title"])

    # APA 7th author list (up to 20 authors; >20 uses first 19 ... last)
    fmt_auths = [f"{last}, {init}" for last, init in authors]
    if len(fmt_auths) == 1:
        auth_str = fmt_auths[0]
    elif len(fmt_auths) <= 20:
        auth_str = ", ".join(fmt_auths[:-1]) + ", & " + fmt_auths[-1]
    else:
        auth_str = ", ".join(fmt_auths[:19]) + ", ... " + fmt_auths[-1]

    runs = [(f"{auth_str} ({yr}). {title}. ", False)]
    if entry["type"] == "article":
        journal = decode_latex_accents(f["journal"])
        vol = f.get("volume", "")
        num = decode_latex_accents(f.get("number", ""))
        pages = decode_latex_accents(f.get("pages", ""))
        doi = f.get("doi", "")
        runs.append((journal, True))
        if vol:
            runs.append((", ", False))
            runs.append((vol, True))
        if num:
            runs.append((f"({num})", False))
        if pages:
            runs.append((f", {pages}.", False))
        else:
            runs.append((".", False))
        if doi:
            runs.append((f" https://doi.org/{doi}", False))
    else:
        # arXiv misc entry (Pascual-Marqui, 2007)
        how = decode_latex_accents(f.get("howpublished", ""))
        if "0710.3341" in how:
            runs.append(("arXiv", True))
            runs.append((". https://arxiv.org/abs/0710.3341", False))
        else:
            runs.append((how + ".", False))

    def _ascii_key(s: str) -> str:
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()

    second_last = _ascii_key(authors[1][0]) if len(authors) > 1 else ""
    sort_key = (_ascii_key(authors[0][0]), second_last, yr, _ascii_key(title))
    return runs, sort_key


# ---------------------------------------------------------------------------
# 2. LaTeX inline markup & math -> clean Word formatted runs
# ---------------------------------------------------------------------------
GREEK_MAP = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
    r"\chi": "χ", r"\mu": "μ", r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ",
    r"\omega": "ω", r"\Delta": "Δ", r"\lambda": "λ", r"\theta": "θ", r"\pi": "π",
    r"\times": "×", r"\pm": "±", r"\le": "≤", r"\leq": "≤", r"\ge": "≥", r"\geq": "≥",
    r"\to": "→", r"\rightarrow": "→", r"\sim": "~", r"\approx": "≈", r"\in": "∈",
    r"\mathbb{R}": "ℝ", r"\ast": "*", r"\dagger": "†", r"\dots": "...",
    r"\cdot": "·", r"\cap": "∩", r"\hat{\chi}": "χ̂", r"\tilde{X}": "X̃",
}


def resolve_refs_and_cites(text: str, bib: dict, label_map: dict, used_keys: set) -> str:
    # \texorpdfstring{a}{b} -> b (handles nested braces like {$1/f$})
    while r"\texorpdfstring{" in text:
        idx = text.find(r"\texorpdfstring{")
        pos = idx + len(r"\texorpdfstring")
        args_t = []
        for _ in range(2):
            pos = text.find("{", pos) + 1
            j, d = pos, 1
            while j < len(text) and d > 0:
                if text[j] == "{": d += 1
                elif text[j] == "}": d -= 1
                j += 1
            args_t.append(text[pos : j - 1])
            pos = j
        text = text[:idx] + args_t[1] + text[pos:]
    text = text.replace(r"\quad", "  ").replace(r"\cap", "∩")
    # Remove labels
    text = re.sub(r"\\label\{[^}]+\}", "", text)
    # Replace \ref{...}
    text = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_map.get(m.group(1), m.group(1)), text)

    # Narrative cites: "Chang et al.~\cite{chang2025multi}" -> "Chang et al. (2025)"
    def _narr(m):
        author_txt = m.group(1)
        keys = [k.strip() for k in m.group(2).split(",")]
        for k in keys:
            used_keys.add(k)
        yrs = ", ".join(bib[k]["fields"]["year"] for k in keys)
        return f"{author_txt} ({yrs})"

    text = re.sub(r"((?:Chang|Cho)\s+et\s+al\.)~?\\cite\{([^}]+)\}", _narr, text)

    # Standard parenthetical cites
    def _cite(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        items = []
        for k in keys:
            used_keys.add(k)
            items.append(format_intext_single(bib[k]))
        items.sort(key=lambda x: x[1])
        return "(" + "; ".join(c for c, _ in items) + ")"

    text = re.sub(r"\\cite\{([^}]+)\}", _cite, text)
    # \url{...}
    text = re.sub(r"\\url\{([^}]+)\}", r"\1", text)
    # Spacing macros
    text = text.replace(r"\allowbreak", "").replace(r"\{", "\uE001").replace(r"\}", "\uE002")
    text = text.replace("~", " ").replace(r"\ ", " ").replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_")
    text = text.replace("---", "—").replace("--", "–")
    text = re.sub(r"``([^']*)''", r"“\1”", text)
    text = re.sub(r"`([^']*)'", r"‘\1’", text)
    text = text.replace(r"\,", " ")
    return text


def tokenize_latex_runs(text: str):
    """
    Convert LaTeX inline markup (\textbf, \emph, \texttt, $...$) into a list of
    (text, bold, italic, mono, sup, sub) tuples for python-docx.
    """
    out = []

    def emit(txt, bold=False, italic=False, mono=False, sup=False, sub=False):
        if txt:
            out.append((txt, bold, italic, mono, sup, sub))

    def _replace_cmd_1(s, cmd, fn):
        while cmd + "{" in s:
            idx = s.find(cmd + "{")
            j, d = idx + len(cmd) + 1, 1
            while j < len(s) and d > 0:
                if s[j] == "{": d += 1
                elif s[j] == "}": d -= 1
                j += 1
            inner = s[idx + len(cmd) + 1 : j - 1]
            s = s[:idx] + fn(inner) + s[j:]
        return s

    def _replace_frac(s):
        while r"\frac{" in s:
            idx = s.find(r"\frac{")
            args = []
            pos = idx + 5
            for _ in range(2):
                pos = s.find("{", pos) + 1
                j, d = pos, 1
                while j < len(s) and d > 0:
                    if s[j] == "{": d += 1
                    elif s[j] == "}": d -= 1
                    j += 1
                args.append(s[pos : j - 1])
                pos = j
            den = f"({args[1]})" if (" " in args[1] or "_" in args[1]) and len(args[1]) > 2 else args[1]
            sep = "/" if (args[0] == "1" and den == "2") else " / "
            s = s[:idx] + f"{args[0]}{sep}{den}" + s[pos:]
        return s

    def parse_math(mstr, bold=False):
        s = mstr.strip()
        s = s.replace(r"\left(", "(").replace(r"\right)", ")").replace(r"\!", "").replace(r"\,", " ")
        s = s.replace(r"\{", "\uE001").replace(r"\}", "\uE002")
        s = s.replace(r"\hat{\chi}", "χ̂").replace(r"\tilde{X}", "X̃")
        s = _replace_frac(s)
        s = _replace_cmd_1(s, r"\sqrt", lambda x: f"√({x})")
        for k, v in sorted(GREEK_MAP.items(), key=lambda x: -len(x[0])):
            s = re.sub(re.escape(k) + r"(?![A-Za-z])", v, s)
        s = _replace_cmd_1(s, r"\text", lambda x: x)
        s = _replace_cmd_1(s, r"\texttt", lambda x: x)
        s = s.replace(r"\sum", "∑").replace(r"\exp", "exp").replace(r"\log", "log").replace(r"\cup", " ∪ ")
        s = s.replace(r"\qquad", "  ").replace(r"\quad", "  ")
        # Convert unary minus to proper minus when numeric/math or leading inside $...$
        s = re.sub(r"^\s*-", "−", s)
        s = re.sub(r"(?<![A-Za-z0-9])-(?=\d)", "−", s)
        s = s.replace(" - ", " − ").replace("(-", "(−").replace("Δ k", "Δk")
        s = re.sub(r"\s*×\s*10", "\u00A0×\u00A010", s)

        # Parse ^ and _ tokens sequentially (balanced braces for nested subscripts in superscripts)
        i = 0
        while i < len(s):
            if s[i] in ("^", "_") and i + 1 < len(s):
                is_sup = s[i] == "^"
                if s[i + 1] == "{":
                    depth, j = 1, i + 2
                    while j < len(s) and depth > 0:
                        if s[j] == "{":
                            depth += 1
                        elif s[j] == "}":
                            depth -= 1
                        j += 1
                    if depth == 0:
                        inner = s[i + 2 : j - 1].replace("{", "").replace("}", "").replace("\uE001", "{").replace("\uE002", "}")
                        if is_sup:
                            inner = inner.replace("_", "")
                        emit(inner, bold=bold, italic=False, sup=is_sup, sub=not is_sup)
                        i = j
                        continue
                else:
                    emit(s[i + 1], bold=bold, italic=False, sup=is_sup, sub=not is_sup)
                    i += 2
                    continue
            ch = s[i]
            if ch in "{ }":
                if ch == " ":
                    emit(" ", bold=bold)
                i += 1
                continue
            emit(ch, bold=bold)
            i += 1
        # Restore escaped set braces after math parsing
        for k in range(len(out)):
            if "\uE001" in out[k][0] or "\uE002" in out[k][0]:
                t, b, it, mo, sp, sb = out[k]
                out[k] = (t.replace("\uE001", "{").replace("\uE002", "}"), b, it, mo, sp, sb)

    def parse_prose(pstr, bold=False, italic=False):
        i = 0
        n = len(pstr)
        while i < n:
            if pstr[i] == "$":
                end = pstr.find("$", i + 1)
                if end != -1:
                    parse_math(pstr[i + 1 : end], bold=bold)
                    i = end + 1
                    continue
            if pstr.startswith(r"\textbf{", i):
                depth, j = 1, i + 8
                while j < n and depth > 0:
                    if pstr[j] == "{": depth += 1
                    elif pstr[j] == "}": depth -= 1
                    j += 1
                parse_prose(pstr[i + 8 : j - 1], bold=True, italic=italic)
                i = j
                continue
            if pstr.startswith(r"\emph{", i):
                depth, j = 1, i + 6
                while j < n and depth > 0:
                    if pstr[j] == "{": depth += 1
                    elif pstr[j] == "}": depth -= 1
                    j += 1
                parse_prose(pstr[i + 6 : j - 1], bold=bold, italic=True)
                i = j
                continue
            if pstr.startswith(r"\texttt{", i):
                depth, j = 1, i + 8
                while j < n and depth > 0:
                    if pstr[j] == "{": depth += 1
                    elif pstr[j] == "}": depth -= 1
                    j += 1
                emit(pstr[i + 8 : j - 1].replace(r"\_", "_").replace(r"\-", ""), bold=bold, italic=italic, mono=True)
                i = j
                continue
            # Regular character chunk until next special
            j = i + 1
            while j < n and pstr[j] != "$" and not pstr.startswith((r"\textbf{", r"\emph{", r"\texttt{"), j):
                j += 1
            chunk = pstr[i:j].replace(r"\-", "")
            emit(chunk, bold=bold, italic=italic)
            i = j

    parse_prose(text)
    return out


def add_formatted_runs(p, text: str, base_size=12, base_italic=False, base_bold=False):
    for txt, b, it, mono, sup, sub in tokenize_latex_runs(text):
        r = p.add_run(txt)
        r.font.name = "Consolas" if mono else "Times New Roman"
        r.font.size = Pt(base_size - 1 if mono else base_size)
        r.bold = base_bold or b
        r.italic = base_italic or it
        if sup:
            r.font.superscript = True
        if sub:
            r.font.subscript = True


# ---------------------------------------------------------------------------
# 3. DOCX styling helpers (APA 7th)
# ---------------------------------------------------------------------------
def set_clean_core_properties(doc: Document, title: str):
    cp = doc.core_properties
    cp.author = "Hongjie Chen; Fang Duan"
    cp.title = title
    cp.subject = "Psychophysiology Original Article Submission"
    cp.comments = ""
    cp.last_modified_by = "Fang Duan"
    now = datetime(2026, 12, 9, 12, 0, 0)
    cp.created = now
    cp.modified = now


def configure_apa_doc(doc: Document, running_head: str, line_numbers: bool = False):
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1.0)
    sec.different_first_page_header_footer = False
    if line_numbers:
        ln = OxmlElement("w:lnNumType")
        ln.set(qn("w:countBy"), "1")
        ln.set(qn("w:restart"), "continuous")
        sec._sectPr.append(ln)

    # Header: Running head left + page number right
    hdr = sec.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r1 = hp.add_run(running_head + "\t\t")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(10)
    r1.font.color.rgb = RGBColor(90, 90, 90)
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    hp._p.append(fld)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 2.0
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.space_before = Pt(0)


def set_cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side in ("top", "bottom", "left", "right"):
        el = OxmlElement(f"w:{side}")
        spec = top if side == "top" else (bottom if side == "bottom" else None)
        if spec:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), spec)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "none")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_table_row_pagination(row, *, header):
    properties = row._tr.get_or_add_trPr()
    properties.append(OxmlElement("w:cantSplit"))
    if header:
        properties.append(OxmlElement("w:tblHeader"))


def add_apa_heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 2.0
    p.paragraph_format.keep_with_next = True
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_formatted_runs(p, text, base_size=12, base_bold=True)
    elif level == 2:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_formatted_runs(p, text, base_size=12, base_bold=True)
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_formatted_runs(p, text, base_size=12, base_bold=True, base_italic=True)
    return p


def add_equation_row(doc, eq_text: str, eq_num: str):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width = Inches(5.9)
    c1.width = Inches(0.6)
    for c in (c0, c1):
        set_cell_borders(c)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.line_spacing = 1.5
    add_formatted_runs(p0, f"${eq_text}$", base_size=10.5 if len(eq_text) > 100 else 11)
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.line_spacing = 1.5
    r = p1.add_run(f"({eq_num})")
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    doc.add_paragraph()


def render_pdf_to_png(pdf_path: Path, png_path: Path, dpi: int = 300):
    doc = fitz.open(pdf_path)
    pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(png_path))


def extract_tabular_bodies(block: str):
    """Extract bodies of all \\begin{tabular}{...}...\\end{tabular} blocks,
    properly skipping balanced nested braces (e.g., @{...}, p{4.0cm}) in the column spec."""
    bodies = []
    pos = 0
    marker = r"\begin{tabular}"
    end_marker = r"\end{tabular}"
    while True:
        start = block.find(marker, pos)
        if start == -1:
            break
        i = start + len(marker)
        while i < len(block) and block[i].isspace():
            i += 1
        # Optional [pos] argument
        if i < len(block) and block[i] == "[":
            end_opt = block.find("]", i)
            if end_opt != -1:
                i = end_opt + 1
        while i < len(block) and block[i].isspace():
            i += 1
        # Skip balanced {...} column specification
        if i < len(block) and block[i] == "{":
            depth = 1
            i += 1
            while i < len(block) and depth > 0:
                if block[i] == "{":
                    depth += 1
                elif block[i] == "}":
                    depth -= 1
                i += 1
        end = block.find(end_marker, i)
        if end == -1:
            break
        bodies.append(block[i:end])
        pos = end + len(end_marker)
    return bodies


# ---------------------------------------------------------------------------
# 4. Main builder for manuscript_psychophysiology.docx
# ---------------------------------------------------------------------------
def build_main_package():
    bib = parse_bibtex(ROOT / "references.bib")
    tex = (ROOT / "manuscript.tex").read_text(encoding="utf-8")

    # Render / sync standalone figures
    fig_pngs = {}
    for rel_pdf, fig_name in FIG_MAP.items():
        src_pdf = ROOT / rel_pdf
        dst_pdf = OUT / f"{fig_name}.pdf"
        dst_png = OUT / f"{fig_name}.png"
        shutil.copy2(src_pdf, dst_pdf)
        render_pdf_to_png(src_pdf, dst_png, dpi=300)
        fig_pngs[rel_pdf] = dst_png

    for s_src, s_dst in [
        ("figures/figS1_adc_validation.pdf", "Figure_S1.pdf"),
        ("figures/figS2_cho2017_validation.pdf", "Figure_S2.pdf"),
    ]:
        shutil.copy2(ROOT / s_src, OUT / s_dst)

    label_map = {
        "sec:intro": "1",
        "sec:methods": "2",
        "sec:meth_src": "2.5",
        "sec:meth_ctrl": "2.7",
        "sec:results": "3",
        "sec:res_csd": "3.1",
        "sec:res_src": "3.2",
        "sec:res_cho": "3.3",
        "sec:res_conn": "3.4",
        "sec:res_modal": "3.5",
        "sec:res_temp": "3.6",
        "sec:res_trait": "3.7",
        "sec:res_ctrl": "3.8",
        "sec:discussion": "4",
        "sec:disc_interp": "4.3",
        "sec:conclusion": "5",
        "eq:adc_deskew": "1",
        "eq:specparam": "2",
        "eq:lat": "3",
        "eq:ctf": "4",
        "fig:analytical_pipeline": "1",
        "fig:double_dissociation": "2",
        "fig:source_network": "3",
        "fig:modality_temporal": "4",
        "fig:trait_vs_state": "5",
        "fig:specificity_controls": "6",
        "fig:conceptual_model": "7",
        "tab:core_summary": "1",
    }

    used_keys = set()
    doc = Document()
    set_clean_core_properties(
        doc,
        "Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate Motor Execution From Imagery",
    )
    configure_apa_doc(doc, "SPECTRAL DISSOCIATION OF EXECUTION AND IMAGERY", line_numbers=True)

    # ---- PAGE 1: TITLE PAGE + IMPACT STATEMENT ----
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.line_spacing = 1.2
    p_title.paragraph_format.space_before = Pt(12)
    p_title.paragraph_format.space_after = Pt(6)
    r = p_title.add_run("Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate Motor Execution From Imagery")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.line_spacing = 1.2
    p_auth.paragraph_format.space_after = Pt(2)
    p_auth.add_run("Hongjie Chen").font.size = Pt(12)
    r_s1 = p_auth.add_run("1")
    r_s1.font.superscript = True
    p_auth.add_run(", Fang Duan").font.size = Pt(12)
    r_s2 = p_auth.add_run("1*")
    r_s2.font.superscript = True

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.line_spacing = 1.2
    p_aff.paragraph_format.space_after = Pt(6)
    r_sup = p_aff.add_run("1")
    r_sup.font.superscript = True
    p_aff.add_run("College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China")

    p_cor = doc.add_paragraph()
    p_cor.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cor.paragraph_format.line_spacing = 1.15
    p_cor.paragraph_format.space_after = Pt(4)
    add_formatted_runs(
        p_cor,
        r"\textbf{*Corresponding author:} Fang Duan (nkfetsh@gmail.com). Co-author: Hongjie Chen (chenhj976@gmail.com).",
        base_size=11,
    )

    p_note = doc.add_paragraph()
    p_note.paragraph_format.line_spacing = 1.1
    p_note.paragraph_format.space_before = Pt(2)
    p_note.paragraph_format.space_after = Pt(4)
    add_formatted_runs(
        p_note,
        r"\textbf{Author Note.} \textbf{Ethics Statement:} All three datasets are publicly available, de-identified human EEG archives whose original data collection received institutional ethics approval and participant informed consent (see original publications); secondary analysis of de-identified public records with no new human data collection required no additional institutional ethics approval. \textbf{Data and Code Availability:} PhysioNet EEGBCI (https://physionet.org/content/eegmmidb/), Chang2025 (https://doi.org/10.6084/m9.figshare.28831730.v2), and Cho2017 (https://doi.org/10.5524/100295) are publicly archived; analysis scripts and participant-level CSVs are available at https://github.com/ujujuj3061831150/eeg-aperiodic-mu-dissociation. \textbf{CRediT:} Hongjie Chen: Conceptualization, Methodology, Software, Formal analysis, Visualization, Writing – original draft; Fang Duan: Conceptualization, Supervision, Project administration, Writing – review & editing. \textbf{Acknowledgements:} We thank the contributors of PhysioNet EEGBCI (NIH/NIBIB EB006356, EB00856), Chang2025, and Cho2017. \textbf{Funding:} None. \textbf{Conflict of Interest:} None declared.",
        base_size=9.5,
    )

    p_imp_h = add_apa_heading(doc, "Impact Statement", level=2)
    p_imp_h.paragraph_format.line_spacing = 1.15
    p_imp_h.paragraph_format.space_before = Pt(6)
    p_imp_h.paragraph_format.space_after = Pt(2)
    p_imp = doc.add_paragraph()
    p_imp.paragraph_format.line_spacing = 1.15
    p_imp.paragraph_format.space_after = Pt(4)
    add_formatted_runs(p_imp, IMPACT_STATEMENT.replace("(n = 109)", r"(\emph{n} = 109)"), base_size=11)

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.line_spacing = 1.15
    p_kw.paragraph_format.space_before = Pt(4)
    add_formatted_runs(
        p_kw,
        r"\textbf{\emph{Keywords:}} Electroencephalography; Spectral parameterization; Motor imagery; Motor execution; Aperiodic 1/f activity; Mu rhythm",
        base_size=11,
    )

    # ---- PAGE 2: ABSTRACT ----
    p_abs_h = add_apa_heading(doc, "Abstract", level=1)
    p_abs_h.paragraph_format.page_break_before = True
    abs_raw = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1).strip()
    abs_clean = resolve_refs_and_cites(abs_raw, bib, label_map, used_keys)
    p_abs = doc.add_paragraph()
    add_formatted_runs(p_abs, abs_clean, base_size=12)

    # Save plain text abstract & impact statement
    abs_plain = "".join(t for t, *_ in tokenize_latex_runs(abs_clean))
    abs_plain = re.sub(r"\s+", " ", abs_plain).strip()
    (OUT / "abstract_plain_text.txt").write_text(abs_plain + "\n", encoding="utf-8")
    (OUT / "impact_statement.txt").write_text(IMPACT_STATEMENT + "\n", encoding="utf-8")

    # ---- PAGE 3+: MAIN BODY ----
    body_start = tex.index(r"\section{Introduction}")
    body_end = tex.index(r"\section*{CRediT Authorship Contribution Statement}")
    body = tex[body_start:body_end]

    # Tokenize block elements in order: sections, subsections, figure*, table*, equation, align, paragraphs
    token_re = re.compile(
        r"(\\section\{[^\r\n]+\})"
        r"|(\\subsection\{[^\r\n]+\})"
        r"|(\\begin\{figure\*\}.*?\\end\{figure\*\})"
        r"|(\\begin\{table\*\}.*?\\end\{table\*\})"
        r"|(\\begin\{equation\}.*?\\end\{equation\})"
        r"|(\\begin\{align\}.*?\\end\{align\})",
        re.S,
    )

    pos = 0
    sec_num = 0
    sub_num = 0
    fig_counter = 0

    def emit_prose_chunk(chunk_txt):
        for para in re.split(r"\n\s*\n", chunk_txt):
            para = para.strip()
            if not para:
                continue
            # Strip leading \label{...}
            para = re.sub(r"^\\label\{[^}]+\}\s*", "", para).strip()
            if not para:
                continue
            para_res = resolve_refs_and_cites(para, bib, label_map, used_keys)
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Inches(0.3)
            add_formatted_runs(p, para_res, base_size=12)

    for m in token_re.finditer(body):
        if m.start() > pos:
            emit_prose_chunk(body[pos : m.start()])
        blk = m.group(0)
        if blk.startswith(r"\section{"):
            sec_num += 1
            sub_num = 0
            title = re.match(r"\\section\{(.+)\}", blk).group(1)
            title = resolve_refs_and_cites(title, bib, label_map, used_keys)
            h_sec = add_apa_heading(doc, f"{sec_num}. {title}", level=1)
            if sec_num == 1:
                h_sec.paragraph_format.page_break_before = True
        elif blk.startswith(r"\subsection{"):
            sub_num += 1
            title = re.match(r"\\subsection\{(.+)\}", blk).group(1)
            title = resolve_refs_and_cites(title, bib, label_map, used_keys)
            add_apa_heading(doc, f"{sec_num}.{sub_num} {title}", level=2)
        elif blk.startswith(r"\begin{equation}"):
            lbl_m = re.search(r"\\label\{([^}]+)\}", blk)
            eq_num = label_map[lbl_m.group(1)] if lbl_m else "?"
            eq_inner = re.sub(r"\\begin\{equation\}|\\end\{equation\}|\\label\{[^}]+\}", "", blk).strip()
            add_equation_row(doc, eq_inner, eq_num)
        elif blk.startswith(r"\begin{align}"):
            lbl_m = re.search(r"\\label\{([^}]+)\}", blk)
            eq_num = label_map[lbl_m.group(1)] if lbl_m else "3"
            add_equation_row(
                doc,
                r"\text{Contra} = \frac{1}{2}(X_{\text{RH},\,\text{L-hand}} + X_{\text{LH},\,\text{R-hand}}),\, "
                r"\text{Ipsi} = \frac{1}{2}(X_{\text{LH},\,\text{L-hand}} + X_{\text{RH},\,\text{R-hand}}),\, "
                r"\text{Lat} = \text{Contra} - \text{Ipsi}",
                eq_num,
            )
        elif blk.startswith(r"\begin{figure*}"):
            fig_counter += 1
            img_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", blk)
            cap_m = re.search(r"\\caption\{(.*)\}\s*\\label", blk, re.S)
            img_rel = img_m.group(1)
            cap_raw = cap_m.group(1).strip() if cap_m else ""
            cap_res = resolve_refs_and_cites(cap_raw, bib, label_map, used_keys)

            p_lbl = doc.add_paragraph()
            p_lbl.paragraph_format.space_before = Pt(10)
            p_lbl.paragraph_format.keep_with_next = True
            r_fl = p_lbl.add_run(f"Figure {fig_counter}")
            r_fl.bold = True

            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.line_spacing = 1.0
            p_img.paragraph_format.space_after = Pt(6)
            p_img.paragraph_format.keep_with_next = True
            p_img._p.get_or_add_pPr().append(OxmlElement("w:suppressLineNumbers"))
            p_img.add_run().add_picture(str(fig_pngs[img_rel]), width=Inches(6.4))

            p_cap = doc.add_paragraph()
            p_cap.paragraph_format.line_spacing = 1.5
            p_cap.paragraph_format.space_after = Pt(10)
            add_formatted_runs(p_cap, r"\emph{Note.} " + cap_res, base_size=10)
        elif blk.startswith(r"\begin{table*}"):
            cap_m = re.search(r"\\caption\{(.*)\}\s*\\label", blk, re.S)
            cap_res = resolve_refs_and_cites(cap_m.group(1).strip(), bib, label_map, used_keys)
            p_tl = doc.add_paragraph()
            p_tl.paragraph_format.space_before = Pt(10)
            p_tl.paragraph_format.keep_with_next = True
            p_tl.add_run("Table 1").bold = True

            p_tc = doc.add_paragraph()
            p_tc.paragraph_format.line_spacing = 1.5
            p_tc.paragraph_format.keep_with_next = True
            add_formatted_runs(p_tc, cap_res, base_size=10, base_italic=False)

            tab_m = extract_tabular_bodies(blk)[0]
            rows_raw = [r.strip() for r in tab_m.split(r"\\") if r.strip()]
            parsed_rows = []
            for rr in rows_raw:
                rr_clean = re.sub(r"\\toprule|\\midrule|\\bottomrule|\\addlinespace\[[^\]]+\]", "", rr).strip()
                if not rr_clean:
                    continue
                cols = [resolve_refs_and_cites(c.strip(), bib, label_map, used_keys) for c in re.split(r"(?<!\\)&", rr_clean)]
                parsed_rows.append(cols)

            tbl = doc.add_table(rows=len(parsed_rows), cols=7)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            col_widths = [Inches(1.68), Inches(0.75), Inches(0.37), Inches(0.62), Inches(1.18), Inches(0.55), Inches(1.35)]
            for r_idx, cols in enumerate(parsed_rows):
                set_table_row_pagination(tbl.rows[r_idx], header=r_idx == 0)
                for c_idx, cell_txt in enumerate(cols):
                    cell = tbl.rows[r_idx].cells[c_idx]
                    cell.width = col_widths[c_idx]
                    top_b = "12" if r_idx == 0 else ("6" if r_idx == 1 else None)
                    bot_b = "6" if r_idx == 0 else ("12" if r_idx == len(parsed_rows) - 1 else None)
                    set_cell_borders(cell, top=top_b, bottom=bot_b)
                    cp = cell.paragraphs[0]
                    cp.paragraph_format.line_spacing = 1.15
                    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx <= 1 else WD_ALIGN_PARAGRAPH.CENTER
                    add_formatted_runs(cp, cell_txt, base_size=9, base_bold=(r_idx == 0))
            note_m = re.search(r"\\textit\{Note\.\}\s*(.*?)\s*\\end\{minipage\}", blk, re.S)
            if note_m:
                note_res = resolve_refs_and_cites(note_m.group(1).strip(), bib, label_map, used_keys)
                p_note = doc.add_paragraph()
                p_note.paragraph_format.line_spacing = 1.5
                add_formatted_runs(p_note, r"\emph{Note.} " + note_res, base_size=10)

        pos = m.end()

    if pos < len(body):
        emit_prose_chunk(body[pos:])

    # ---- REFERENCES SECTION (APA 7th) ----
    add_apa_heading(doc, "References", level=1)
    ref_items = []
    for k in sorted(used_keys):
        runs, sk = build_apa_reference_runs(bib[k])
        ref_items.append((sk, runs))
    ref_items.sort(key=lambda x: x[0])

    for _, runs in ref_items:
        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.left_indent = Inches(0.5)
        p_ref.paragraph_format.first_line_indent = Inches(-0.5)
        p_ref.paragraph_format.line_spacing = 2.0
        for txt, it in runs:
            r = p_ref.add_run(txt)
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            r.italic = it

    out_docx = OUT / "manuscript_psychophysiology.docx"
    doc.save(str(out_docx))

    # QA assertions on main docx
    all_text = "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
        c.text for t in doc.tables for r in t.rows for c in r.cells
    )
    bad_toks = re.findall(r"\\cite|\\ref|\\label|\\textbf|\\emph|\\texttt|\\url|\\&|\\%|\\_|\\(?:alpha|beta|gamma|delta|chi|mu|rho|lambda|theta|pi|sigma|tau|omega|Delta|times|pm|le|ge|to|approx|sim|cdot|ast|dagger)\b|\$", all_text)
    assert not bad_toks, f"Residual LaTeX tokens in main docx: {bad_toks[:10]}"
    assert len(doc.inline_shapes) == 7, f"Expected 7 embedded figures, got {len(doc.inline_shapes)}"
    assert len(used_keys) == len(bib), f"Citation count mismatch: used={len(used_keys)} vs bib={len(bib)}"
    print(f"[MAIN DOCX] OK: {out_docx} | figures={len(doc.inline_shapes)} | refs={len(ref_items)} | abstract_words={len(abs_plain.split())} | impact_words={len(IMPACT_STATEMENT.split())}")
    return bib, label_map, len(abs_plain.split())


def build_supplementary_docx(bib, label_map):
    supp_tex = (ROOT / "supplementary_materials.tex").read_text(encoding="utf-8")
    dummy_keys = set()

    sdoc = Document()
    set_clean_core_properties(sdoc, "Supplementary Material: Spectral Dissociation of Execution and Imagery")
    configure_apa_doc(sdoc, "SUPPLEMENTARY MATERIAL: SPECTRAL DISSOCIATION")

    p_h = sdoc.add_paragraph()
    p_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_h.add_run("Supplementary Material")
    r.bold = True
    r.font.size = Pt(14)

    p_t = sdoc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.add_run("Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate Motor Execution From Imagery\nHongjie Chen, Fang Duan\nSupplementary Figures S1–S2, Supplementary Tables S1–S5, and Supplementary Note").font.size = Pt(11)

    # Embed Figs S1 & S2 + Note + Tables S2-S5 (referencing CSV for full 89-row Table S1)
    fig_s1_png = OUT / "_tmp_figS1.png"
    fig_s2_png = OUT / "_tmp_figS2.png"
    render_pdf_to_png(ROOT / "figures/figS1_adc_validation.pdf", fig_s1_png, dpi=300)
    render_pdf_to_png(ROOT / "figures/figS2_cho2017_validation.pdf", fig_s2_png, dpi=300)

    # Extract captions per figure/table environment cleanly
    cap_by_lbl = {}
    for env_blk in re.findall(r"\\begin\{(?:figure|table)\}.*?\\end\{(?:figure|table)\}", supp_tex, re.S):
        cm = re.search(r"\\caption\{(.*)\}\s*\\label\{([^}]+)\}", env_blk, re.S)
        if cm:
            cap_by_lbl[cm.group(2)] = resolve_refs_and_cites(cm.group(1).strip(), bib, label_map, dummy_keys)

    add_apa_heading(sdoc, "Supplementary Figure S1", level=2)
    p = sdoc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(fig_s1_png), width=Inches(6.3))
    pc = sdoc.add_paragraph(); pc.paragraph_format.line_spacing = 1.4
    add_formatted_runs(pc, cap_by_lbl["fig:adc_validation"], base_size=10)

    add_apa_heading(sdoc, "Supplementary Figure S2", level=2)
    p = sdoc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(fig_s2_png), width=Inches(6.3))
    pc = sdoc.add_paragraph(); pc.paragraph_format.line_spacing = 1.4
    add_formatted_runs(pc, cap_by_lbl["fig:cho2017_val"], base_size=10)

    # Supplementary Note
    add_apa_heading(sdoc, "Supplementary Note: Additional Results and Sensitivity Checks", level=2)
    note_m = re.search(r"\\textbf\{Supplementary Note: Additional Results and Sensitivity Checks\.\}(.*?)\\clearpage", supp_tex, re.S).group(1)
    for para in re.split(r"\n\s*\n", note_m):
        para = para.replace(r"\smallskip", "").replace(r"\noindent", "").strip()
        if not para:
            continue
        p = sdoc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        if re.match(r"\\emph\{\d+\.", para):
            p.paragraph_format.keep_with_next = True
        add_formatted_runs(p, resolve_refs_and_cites(para, bib, label_map, dummy_keys), base_size=10)

    # Parse tabular tables (Table S2, S3, S4, S5) and note S1 CSV
    add_apa_heading(sdoc, "Supplementary Tables S1–S5", level=2)
    p_s1 = sdoc.add_paragraph()
    p_s1.paragraph_format.line_spacing = 1.4
    add_formatted_runs(
        p_s1,
        r"\textbf{Supplementary Table S1} (89 primary-cohort contrasts across all families) is provided in full in the accompanying machine-readable file \texttt{Supplementary\_Table\_S1.csv}.",
        base_size=10,
    )

    tab_blocks = re.findall(r"\\begin\{table\}.*?\\end\{table\}", supp_tex, re.S)
    t_idx = 2
    for tb in tab_blocks:
        # Each \begin{table} may contain 1 or 2 tabulars (Table S2 has 2)
        lbl_m = re.search(r"\\label\{([^}]+)\}", tb)
        pt = sdoc.add_paragraph(); pt.paragraph_format.space_before = Pt(8); pt.paragraph_format.line_spacing = 1.4
        add_formatted_runs(pt, f"\\textbf{{Supplementary Table S{t_idx}.}} " + cap_by_lbl[lbl_m.group(1)], base_size=10)
        for tab_body in extract_tabular_bodies(tb):
            rows_raw = [r.strip() for r in tab_body.split(r"\\") if r.strip()]
            prows = []
            for rr in rows_raw:
                rr_c = re.sub(r"\\toprule|\\midrule|\\bottomrule|\\addlinespace(?:\[[^\]]+\])?", "", rr).strip()
                if not rr_c:
                    continue
                if rr_c.startswith(r"\multicolumn"):
                    # Find third {...} argument of \multicolumn{cols}{align}{content}
                    idx_mc = rr_c.find(r"\multicolumn") + len(r"\multicolumn")
                    args_mc = []
                    for _ in range(3):
                        idx_mc = rr_c.find("{", idx_mc) + 1
                        d, j = 1, idx_mc
                        while j < len(rr_c) and d > 0:
                            if rr_c[j] == "{": d += 1
                            elif rr_c[j] == "}": d -= 1
                            j += 1
                        args_mc.append(rr_c[idx_mc : j - 1])
                        idx_mc = j
                    prows.append([resolve_refs_and_cites(args_mc[2], bib, label_map, dummy_keys)])
                else:
                    prows.append([resolve_refs_and_cites(c.strip(), bib, label_map, dummy_keys) for c in re.split(r"(?<!\\)&", rr_c)])
            ncols = max(len(r) for r in prows)
            wtbl = sdoc.add_table(rows=len(prows), cols=ncols)
            wtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r_i, cols in enumerate(prows):
                set_table_row_pagination(wtbl.rows[r_i], header=r_i == 0)
                if len(cols) == 1 and ncols > 1:
                    c0 = wtbl.rows[r_i].cells[0]
                    c0.merge(wtbl.rows[r_i].cells[-1])
                    cp = c0.paragraphs[0]
                    cp.paragraph_format.line_spacing = 1.15
                    add_formatted_runs(cp, cols[0], base_size=8.5, base_bold=True)
                    set_cell_borders(c0, top="4")
                else:
                    for c_i, ctxt in enumerate(cols):
                        cell = wtbl.rows[r_i].cells[c_i]
                        top_b = "12" if r_i == 0 else ("6" if r_i == 1 else None)
                        bot_b = "6" if r_i == 0 else ("12" if r_i == len(prows) - 1 else None)
                        set_cell_borders(cell, top=top_b, bottom=bot_b)
                        cp = cell.paragraphs[0]
                        cp.paragraph_format.line_spacing = 1.15
                        add_formatted_runs(cp, ctxt, base_size=8.5, base_bold=(r_i == 0))
            sdoc.add_paragraph()
        t_idx += 1

    supp_docx = OUT / "supplementary_materials_psychophysiology.docx"
    sdoc.save(str(supp_docx))
    fig_s1_png.unlink(missing_ok=True)
    fig_s2_png.unlink(missing_ok=True)
    shutil.copy2(ROOT / "supplementary_materials.pdf", OUT / "supplementary_materials_psychophysiology.pdf")
    shutil.copy2(ROOT / "supplementary_table_s1.csv", OUT / "Supplementary_Table_S1.csv")
    shutil.copy2(ROOT / "phase5_split_half_reliability.csv", OUT / "Supplementary_Table_S5_Split_Half_Reliability.csv")
    assert len(sdoc.inline_shapes) == 2
    supp_all_text = "\n".join(p.text for p in sdoc.paragraphs) + "\n" + "\n".join(
        c.text for t in sdoc.tables for r in t.rows for c in r.cells
    )
    bad_supp = re.findall(r"@\{\}|p\{[0-9.]+cm\}|lccccccc|llcccc|\\begin\{tabular\}|\\cite|\\ref|\\textbf|\\emph|\\&|\\%|\\_|\\(?:alpha|beta|gamma|delta|chi|mu|rho|lambda|theta|pi|sigma|tau|omega|Delta|times|pm|le|ge|to|approx|sim|cdot|ast|dagger)\b|\$", supp_all_text)
    assert not bad_supp, f"Residual LaTeX/tabular tokens in supp docx: {bad_supp[:10]}"
    print(f"[SUPP DOCX] OK: {supp_docx} | figures={len(sdoc.inline_shapes)} | tables={t_idx-2}")


def build_cover_letter_and_guide(abs_words: int):
    # Structured rich paragraphs (LaTeX-style \emph{} / \textbf{} rendered in DOCX, stripped for plain TXT)
    cl_blocks = [
        "December 9, 2026",
        "Andreas Keil, PhD\nEditor-in-Chief, \\emph{Psychophysiology}",
        "Dear Dr. Keil,",
        (
            "Please consider our manuscript, \"Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate "
            "Motor Execution From Imagery,\" by Hongjie Chen and Fang Duan for publication as an Original "
            "Article in \\emph{Psychophysiology}. Conventional narrowband EEG analyses often treat covert "
            "motor imagery as attenuated execution because band-limited power conflates periodic rhythms "
            "with broadband aperiodic activity."
        ),
        (
            "Across three public human EEG cohorts (\\emph{N} = 189: EEGBCI, \\emph{n} = 109; Chang2025, "
            "\\emph{n} = 28; Cho2017 EEG–EMG, \\emph{N}\u00A0=\u00A052), spectral parameterization and cortical "
            "source imaging reveal a replicable 2 × 2 Task × Metric crossover in primary somatosensory (S1) "
            "and primary motor (M1) cortices: pooled means show greater broadband 1/f lateralization during "
            "execution and greater periodic mu lateralization during imagery. Rest-to-task decompositions in "
            "EEGBCI explain this counterintuitive pattern: execution suppresses M1 mu bilaterally, whereas "
            "imagery achieves stronger mu lateralization by preserving ipsilateral mu closer to rest rather "
            "than deepening contralateral suppression. In Chang2025, S1 1/f exponents during glove-driven "
            "robotic assistance were steeper contralaterally than ipsilaterally, consistent with a "
            "contribution from somatosensory feedback."
        ),
        (
            "• \\textbf{Muscular and methodological specificity:} The S1/M1 crossover replicated in Cho2017 "
            "after forearm-EMG screening and trial-count matching (\\emph{n} = 50), and the S1 contrast "
            "persisted in the primary cohorts after evoked-response subtraction and zero-lag "
            "orthogonalization. Separate simulations assessed source cross-talk and spectral-fitting bias.\n"
            "• \\textbf{Resting-state association and measurement reliability:} Standalone eyes-open resting "
            "M1 mu power was associated with imagery mu lateralization in two cohorts (EEGBCI "
            "\\emph{r} = −0.579; Cho2017 \\emph{r} = −0.573), backed by high split-half reliability for "
            "resting mu (0.963–0.974) and imagery lateralization (0.720–0.924), while the split-half "
            "reliability of individual crossover scores varied across regions and cohorts.\n"
            "• \\textbf{Frequency-domain reporting and ADC correction:} Reporting follows the journal's "
            "frequency-domain guidelines (Keil et al., 2022), provides exact sensitivity power analyses "
            "for all fixed cohorts, and demonstrates how sequential multiplexed ADC delays in EEGBCI "
            "inflate phase-lag connectivity prior to Fourier de-skewing."
        ),
        (
            "\\textbf{Suggested Reviewers} (independent experts with no co-authorship or institutional conflict):\n"
            "1. Thomas Donoghue, PhD (University of Manchester) – Spectral parameterization and periodic/aperiodic EEG modeling.\n"
            "2. Robert M. Hardwick, PhD (UCLouvain) – Motor imagery versus overt motor execution neuroimaging.\n"
            "3. Moritz Gerster, PhD (Charité – Universitätsmedizin Berlin / MPI CBS) – Separating oscillations from aperiodic 1/f EEG.\n"
            "4. Olaf Hauk, PhD (MRC CBU, University of Cambridge) – EEG/MEG source-imaging resolution and cross-talk analysis.\n"
            "5. Hohyun Cho, PhD (University of Alabama at Birmingham) – Simultaneous EEG–EMG execution and imagery."
        ),
        (
            "We confirm that this manuscript is original, has not been published previously, is not under "
            "consideration elsewhere, and has been approved by both authors. The authors declare no competing "
            "financial or non-financial interests. All datasets are publicly available, de-identified human EEG "
            "archives collected with institutional ethics approval in the original studies; analysis scripts and "
            "derived tables are archived at https://github.com/ujujuj3061831150/eeg-aperiodic-mu-dissociation."
        ),
        "Thank you for your time and consideration.",
        (
            "Sincerely,\n"
            "Fang Duan (Corresponding Author)\n"
            "College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China\n"
            "Email: nkfetsh@gmail.com | On behalf of co-author Hongjie Chen (chenhj976@gmail.com)"
        ),
    ]

    def _strip_markup(s: str) -> str:
        s = re.sub(r"\\(?:emph|textbf)\{([^}]*)\}", r"\1", s)
        return s

    cl_txt = "\n\n".join(_strip_markup(b) for b in cl_blocks) + "\n"
    (OUT / "cover_letter_psychophysiology.txt").write_text(cl_txt, encoding="utf-8")

    cdoc = Document()
    set_clean_core_properties(cdoc, "Cover Letter: Psychophysiology Submission")
    s = cdoc.sections[0]
    s.top_margin = s.bottom_margin = Inches(0.80)
    s.left_margin = s.right_margin = Inches(1.00)
    for b_idx, block in enumerate(cl_blocks):
        p = cdoc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5.0 if b_idx in (0, 1, 2, 8) else 6.0)
        p.paragraph_format.line_spacing = 1.12
        lines = block.split("\n")
        for j, line in enumerate(lines):
            if j > 0:
                p.add_run().add_break()
            add_formatted_runs(p, line, base_size=10.0)
    cdoc.save(str(OUT / "cover_letter_psychophysiology.docx"))

    # Standalone Impact Statement DOCX (Required upload slot on Wiley Research Exchange)
    idoc = Document()
    set_clean_core_properties(idoc, "Impact Statement: Psychophysiology Submission")
    isec = idoc.sections[0]
    isec.page_width = Inches(8.5)
    isec.page_height = Inches(11.0)
    isec.top_margin = isec.bottom_margin = Inches(1.0)
    isec.left_margin = isec.right_margin = Inches(1.0)
    ih = idoc.add_paragraph()
    ih.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ih.paragraph_format.space_before = Pt(0)
    ih.paragraph_format.space_after = Pt(12)
    ih.paragraph_format.line_spacing = 2.0
    add_formatted_runs(ih, r"\textbf{Impact Statement}", base_size=12.0)
    ip = idoc.add_paragraph()
    ip.paragraph_format.space_before = Pt(0)
    ip.paragraph_format.space_after = Pt(0)
    ip.paragraph_format.line_spacing = 2.0
    imp_rich = IMPACT_STATEMENT.replace("(n = 109)", r"(\emph{n} = 109)")
    add_formatted_runs(ip, imp_rich, base_size=12.0)
    idoc.save(str(OUT / "impact_statement_psychophysiology.docx"))

    cl_all_text = "\n".join(p.text for p in cdoc.paragraphs)
    assert not re.search(r"\\emph|\\textbf|p_FDR|r_SB|10\^-", cl_all_text), "Residual markup or ASCII tokens in cover letter!"

    imp_words = len(IMPACT_STATEMENT.split())
    guide = f"""Psychophysiology (Wiley Research Exchange) Submission Guide
=========================================================

1. Files in submission_package_psychophysiology/:
   - Main Manuscript (Word, APA 7th, double-spaced, continuous line numbers):
       manuscript_psychophysiology.docx
       (includes Title Page with Ethics Statement, {imp_words}-word Impact Statement,
        {abs_words}-word Abstract, Methods sensitivity power / demographic / ethics /
        AI / Keil 2022 / split-half sections, Equations 1-4, Table 1, embedded
        300 DPI Figures 1-7, and 49 APA 7th References)
   - Cover Letter (addressed to Editor-in-Chief Dr. Andreas Keil, with 5 suggested reviewers):
       cover_letter_psychophysiology.docx (or copy cover_letter_psychophysiology.txt)
   - Impact Statement (REQUIRED upload file, {imp_words} words; target 50-75 words):
       impact_statement_psychophysiology.docx (and plain text: impact_statement.txt)
   - Abstract (standalone form box):
       abstract_plain_text.txt
   - Standalone High-Resolution Figures (backups / separate upload if requested):
       Figure_1.pdf .. Figure_7.pdf  (vector PDFs)
       Figure_1.png .. Figure_7.png  (300 DPI PNGs)
   - Supporting Information (IMPORTANT: upload CSV files together with the DOCX/PDF!):
       supplementary_materials_psychophysiology.docx (Word version for Wiley production)
       supplementary_materials_psychophysiology.pdf  (Figs S1-S2, Tables S1-S5, Note)
       Supplementary_Table_S1.csv                    (REQUIRED alongside DOCX for full 89-row Table S1)
       Supplementary_Table_S5_Split_Half_Reliability.csv

2. Before Uploading — Quick User Checklist:
   - Open https://onlinelibrary.wiley.com/page/journal/14698986/homepage/forauthors.html
     in your personal browser to verify any latest portal-specific field prompts.
   - In the portal's Keywords step, select at least one term from the journal's
     Methods keyword list (e.g., EEG, Spectral analysis / Frequency-domain analysis).
   - Verify current official institutional email addresses (and zero co-authorship
     conflict) for at least 3 of the 5 suggested reviewers below before entering
     them into Wiley Research Exchange. (Note: Andreas Keil is the current
     Editor-in-Chief and has been removed from the reviewer list.)

3. Recommended Suggested Reviewers (5 independent authorities from our reference list):
   1) Thomas Donoghue, PhD (University of Manchester)
      Expertise: Spectral parameterization (specparam/FOOOF), separating periodic
      and aperiodic 1/f EEG activity (Donoghue et al., 2020, 2022).
   2) Robert M. Hardwick, PhD (UCLouvain)
      Expertise: Neural overlap and dissociation between motor imagery and overt
      movement execution (Hardwick et al., 2018; Van Caenegem et al., 2026).
   3) Moritz Gerster, PhD (Charité – Universitätsmedizin Berlin / Max Planck)
      Expertise: Methodological separation of cortical oscillations from 1/f
      aperiodic activity in human EEG (Gerster et al., 2022).
   4) Olaf Hauk, PhD (MRC Cognition and Brain Sciences Unit, University of Cambridge)
      Expertise: EEG/MEG source-imaging resolution and cross-talk function (CTF)
      spatial leakage analysis (Hauk et al., 2022).
   5) Hohyun Cho, PhD (University of Alabama at Birmingham)
      Expertise: Simultaneous EEG-EMG motor execution vs. imagery datasets and
      sensorimotor rhythm physiology (Cho et al., 2017).

4. Research Data & Code Links (for Data Availability form):
   - PhysioNet EEGBCI: https://physionet.org/content/eegmmidb/
   - Chang2025 Dataset: https://doi.org/10.6084/m9.figshare.28831730.v2
   - Cho2017 EEG-EMG Dataset: https://doi.org/10.5524/100295
   - Analysis Code & Derived CSVs: https://github.com/ujujuj3061831150/eeg-aperiodic-mu-dissociation
"""
    (OUT / "SUBMISSION_GUIDE_PSYCHOPHYSIOLOGY.txt").write_text(guide, encoding="utf-8")
    print(f"[COVER & GUIDE] OK: cover_letter_psychophysiology.docx ({len(cl_txt.split())} words)")


if __name__ == "__main__":
    bib, label_map, abs_words = build_main_package()
    build_supplementary_docx(bib, label_map)
    build_cover_letter_and_guide(abs_words)
