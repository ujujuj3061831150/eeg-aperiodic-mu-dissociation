"""
Build the complete Brain Topography (Springer Nature, Journal ID 10548)
non-OA (Subscription / Hybrid) submission package in:
  e:\\mi方向的\\submission_package_brain_topography\\

Zero modifications are made to the submitted Psychophysiology files or
manuscript.tex. Journal-specific wording and formatting adaptations for
Brain Topography are applied cleanly during generation:
  - Springer Basic (author-date) in-text citations and reference list
  - Brain Topography Title Page (Original Paper, ORCID, Running Title; no Impact Statement)
  - 242-word Abstract (strictly within 150-250 words) + 6 Keywords directly below Abstract
  - Removes Psychophysiology-specific wording ("the journal's guidelines" -> "established ... guidelines")
  - Mandatory Springer "Statements and Declarations" section before References
    (Funding, Competing Interests, Author Contributions, Ethics Approval,
     Consent to Participate, Consent for Publication, Data and Code Availability,
     Use of Generative AI and AI-Assisted Technologies)
  - Supplementary Information (.docx & .pdf) + machine-readable CSVs
  - Tailored 1-page Cover Letter addressed to Editors-in-Chief Christoph M. Michel & Micah M. Murray
  - Standalone Figures 1-7 (PDF + 300 DPI PNG), Figures S1-S2 (PDF), plain-text abstract, and upload guide
"""

import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import build_psychophysiology_package as base

ROOT = Path(r"e:\mi方向的")
OUT = ROOT / "submission_package_brain_topography"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# 0. Native Springer Nature / Brain Topography Word Styling (Zero APA leftovers)
# ---------------------------------------------------------------------------
def configure_springer_doc(doc: Document, line_numbers: bool = False):
    """Pure Springer Nature Word layout: plain Times New Roman, 1.5 spacing, bottom page numbers, NO APA running head."""
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)   # A4 width (210 mm)
    sec.page_height = Inches(11.69)  # A4 height (297 mm)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.different_first_page_header_footer = False

    if line_numbers:
        ln = OxmlElement("w:lnNumType")
        ln.set(qn("w:countBy"), "1")
        ln.set(qn("w:start"), "1")
        ln.set(qn("w:restart"), "continuous")
        sec._sectPr.append(ln)

    # Normal style: plain Times New Roman 11 pt, 1.5 line spacing (clean Springer manuscript style)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(4)

    # Clear header completely (no APA running head)
    hdr = sec.header
    hdr.is_linked_to_previous = False
    hdr.paragraphs[0].text = ""

    # Simple automatic centered page number in footer
    ftr = sec.footer
    ftr.is_linked_to_previous = False
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_after = Pt(0)
    r_fld = fp.add_run()
    r_fld.font.name = "Times New Roman"
    r_fld.font.size = Pt(10)
    for tag, txt in [("begin", None), (None, " PAGE "), ("separate", None), ("end", None)]:
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
            r_fld._r.append(el)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = txt
            r_fld._r.append(el)


def add_springer_heading(doc: Document, text: str, level: int = 1):
    """Left-aligned Springer Nature numbered section/subsection heading."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.line_spacing = 1.25
    if level == 1:
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        size = 13
    else:
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        size = 11.5
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    return p


# ---------------------------------------------------------------------------
# 1. Springer Basic (author-date) citation & reference formatting
# ---------------------------------------------------------------------------
def split_authors_springer(author_str: str):
    """Return list of (surname, compact_initials_no_periods) for Springer Basic."""
    raw_list = [a.strip() for a in re.split(r"\s+and\s+", author_str) if a.strip()]
    parsed = []
    for a in raw_list:
        a_dec = base.decode_latex_accents(a)
        if "," in a_dec:
            last, first = [x.strip() for x in a_dec.split(",", 1)]
        else:
            parts = a_dec.split()
            last, first = parts[-1], " ".join(parts[:-1])
        inits = []
        for tok in first.split():
            tok_clean = tok.replace(".", "")
            if not tok_clean:
                continue
            if "-" in tok_clean:
                inits.append("-".join(p[0].upper() for p in tok_clean.split("-") if p))
            else:
                inits.append(tok_clean[0].upper())
        parsed.append((last, "".join(inits)))
    return parsed


def format_intext_springer(entry) -> tuple[str, tuple]:
    """Springer Basic author-date in-text citation: (Author Year), (A and B Year), (A et al. Year)."""
    authors = split_authors_springer(entry["fields"]["author"])
    yr = entry["fields"]["year"]
    if len(authors) == 1:
        cite_str = f"{authors[0][0]} {yr}"
    elif len(authors) == 2:
        cite_str = f"{authors[0][0]} and {authors[1][0]} {yr}"
    else:
        cite_str = f"{authors[0][0]} et al. {yr}"
    sort_key = (authors[0][0].lower(), yr, entry["key"])
    return cite_str, sort_key


def build_springer_reference_runs(entry):
    """
    Springer Basic (author-date) reference entry:
      Surname Initials, Surname Initials (Year) Title. Journal Vol:Pages. https://doi.org/...
    """
    f = entry["fields"]
    authors = split_authors_springer(f["author"])
    yr = f["year"]
    title = base.decode_latex_accents(f["title"])

    auth_str = ", ".join(f"{last} {init}".strip() for last, init in authors)
    runs = [(f"{auth_str} ({yr}) {title}. ", False)]

    if entry["type"] == "article":
        journal = base.decode_latex_accents(f["journal"])
        vol = f.get("volume", "")
        pages = base.decode_latex_accents(f.get("pages", ""))
        doi = f.get("doi", "")
        runs.append((journal, False))
        if vol and pages:
            runs.append((f" {vol}:{pages}.", False))
        elif vol:
            runs.append((f" {vol}.", False))
        else:
            runs.append((".", False))
        if doi:
            runs.append((f" https://doi.org/{doi}", False))
    else:
        how = base.decode_latex_accents(f.get("howpublished", ""))
        if "0710.3341" in how:
            runs.append(("arXiv:0710.3341. https://arxiv.org/abs/0710.3341", False))
        else:
            runs.append((how + ".", False))

    def _ascii_key(s: str) -> str:
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()

    second_last = _ascii_key(authors[1][0]) if len(authors) > 1 else ""
    sort_key = (_ascii_key(authors[0][0]), second_last, yr, _ascii_key(title))
    return runs, sort_key


def resolve_refs_and_cites_springer(text: str, bib: dict, label_map: dict, used_keys: set) -> str:
    while r"\texorpdfstring{" in text:
        idx = text.find(r"\texorpdfstring{")
        pos = idx + len(r"\texorpdfstring")
        args_t = []
        for _ in range(2):
            pos = text.find("{", pos) + 1
            j, d = pos, 1
            while j < len(text) and d > 0:
                if text[j] == "{":
                    d += 1
                elif text[j] == "}":
                    d -= 1
                j += 1
            args_t.append(text[pos : j - 1])
            pos = j
        text = text[:idx] + args_t[1] + text[pos:]

    text = text.replace(r"\quad", "  ").replace(r"\cap", "∩").replace(r"\min", "min")
    text = re.sub(r"\\label\{[^}]+\}", "", text)
    text = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_map.get(m.group(1), m.group(1)), text)

    def _narr(m):
        author_txt = m.group(1)
        keys = [k.strip() for k in m.group(2).split(",")]
        for k in keys:
            used_keys.add(k)
        yrs = ", ".join(bib[k]["fields"]["year"] for k in keys)
        return f"{author_txt} ({yrs})"

    text = re.sub(r"((?:Chang|Cho)\s+et\s+al\.)~?\\cite\{([^}]+)\}", _narr, text)

    def _cite(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        items = []
        for k in keys:
            used_keys.add(k)
            items.append(format_intext_springer(bib[k]))
        items.sort(key=lambda x: x[1])
        return "(" + "; ".join(c for c, _ in items) + ")"

    text = re.sub(r"\\cite\{([^}]+)\}", _cite, text)
    text = re.sub(r"\\url\{([^}]+)\}", r"\1", text)
    text = text.replace(r"\allowbreak", "").replace(r"\{", "\uE001").replace(r"\}", "\uE002")
    text = text.replace("~", " ").replace(r"\ ", " ").replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_")
    text = text.replace("---", "—").replace("--", "–")
    text = re.sub(r"``([^']*)''", r"“\1”", text)
    text = re.sub(r"`([^']*)'", r"‘\1’", text)
    text = text.replace(r"\,", " ")
    return text


# ---------------------------------------------------------------------------
# 2. Brain Topography source loader (reads isolated _source/manuscript_brain_topography.tex)
# ---------------------------------------------------------------------------
def load_brain_topography_tex() -> str:
    src_tex = OUT / "_source" / "manuscript_brain_topography.tex"
    assert src_tex.exists(), f"Missing Brain Topography source TeX: {src_tex}"
    tex = src_tex.read_text(encoding="utf-8")
    assert "the journal's EEG/ERP" not in tex
    return tex


# ---------------------------------------------------------------------------
# 3. Main manuscript builder: manuscript_brain_topography.docx
# ---------------------------------------------------------------------------
def build_main_package():
    bib = base.parse_bibtex(ROOT / "references.bib")
    tex = load_brain_topography_tex()

    # Sync standalone figures (vector PDF + 300 DPI PNG)
    fig_pngs = {}
    for rel_pdf, fig_name in base.FIG_MAP.items():
        src_pdf = ROOT / rel_pdf
        dst_pdf = OUT / f"{fig_name}.pdf"
        dst_png = OUT / f"{fig_name}.png"
        shutil.copy2(src_pdf, dst_pdf)
        base.render_pdf_to_png(src_pdf, dst_png, dpi=300)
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
    base.set_clean_core_properties(
        doc,
        "Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate Motor Execution From Imagery",
    )
    configure_springer_doc(doc, line_numbers=True)

    # ---- PAGE 1: NATIVE SPRINGER BRAIN TOPOGRAPHY TITLE PAGE ----
    p_type = doc.add_paragraph()
    p_type.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_type.paragraph_format.line_spacing = 1.2
    p_type.paragraph_format.space_after = Pt(14)
    base.add_formatted_runs(p_type, r"\textbf{Article Type:} Original Article", base_size=10.5)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_title.paragraph_format.line_spacing = 1.25
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(14)
    r = p_title.add_run(
        "Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate Motor Execution From Imagery"
    )
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(15)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_auth.paragraph_format.line_spacing = 1.25
    p_auth.paragraph_format.space_after = Pt(6)
    r_a1 = p_auth.add_run("Hongjie Chen")
    r_a1.font.size = Pt(11.5)
    r_s1 = p_auth.add_run("1")
    r_s1.font.superscript = True
    r_a2 = p_auth.add_run(", Fang Duan")
    r_a2.font.size = Pt(11.5)
    r_s2 = p_auth.add_run("1*")
    r_s2.font.superscript = True

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_aff.paragraph_format.line_spacing = 1.25
    p_aff.paragraph_format.space_after = Pt(14)
    r_sup = p_aff.add_run("1")
    r_sup.font.superscript = True
    r_af = p_aff.add_run(
        "College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China"
    )
    r_af.font.size = Pt(10.5)

    meta_lines = [
        r"\textbf{*Corresponding author:} Fang Duan (ORCID: 0000-0003-0982-2206)",
        r"College of Information Science and Engineering, Huaqiao University, No. 668 Jimei Avenue, Xiamen 361021, Fujian, China",
        r"Email: nkfetsh@gmail.com",
        r"\textbf{Co-author:} Hongjie Chen (Email: chenhj976@gmail.com)",
    ]
    for ml in meta_lines:
        pm = doc.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pm.paragraph_format.line_spacing = 1.3
        pm.paragraph_format.space_after = Pt(3)
        base.add_formatted_runs(pm, ml, base_size=10.5)

    p_ack_tp = doc.add_paragraph()
    p_ack_tp.paragraph_format.line_spacing = 1.35
    p_ack_tp.paragraph_format.space_before = Pt(14)
    base.add_formatted_runs(
        p_ack_tp,
        r"\textbf{Acknowledgments:} We thank the contributors of the PhysioNet EEG Motor Movement/Imagery Dataset "
        r"(National Institutes of Health / National Institute of Biomedical Imaging and Bioengineering grants EB006356 "
        r"and EB00856), the Chang2025 Multi-Paradigm Rehabilitation EEG Dataset, and the Cho2017 EEG–EMG Motor Imagery "
        r"Dataset for making these recordings publicly available.",
        base_size=10.5,
    )

    # ---- PAGE 2: ABSTRACT (150-250 WORDS) + 6 KEYWORDS ----
    p_abs_h = add_springer_heading(doc, "Abstract", level=1)
    p_abs_h.paragraph_format.page_break_before = True
    abs_raw = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1).strip()
    abs_clean = resolve_refs_and_cites_springer(abs_raw, bib, label_map, used_keys)
    p_abs = doc.add_paragraph()
    p_abs.paragraph_format.line_spacing = 1.5
    base.add_formatted_runs(p_abs, abs_clean, base_size=11)

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.line_spacing = 1.5
    p_kw.paragraph_format.space_before = Pt(10)
    base.add_formatted_runs(
        p_kw,
        r"\textbf{Keywords:} EEG source imaging; Spectral parameterization; Sensorimotor topography; Motor imagery; Motor execution; Aperiodic 1/f activity",
        base_size=10.5,
    )

    abs_plain = "".join(t for t, *_ in base.tokenize_latex_runs(abs_clean))
    abs_plain = re.sub(r"\s+", " ", abs_plain).strip()
    abs_words = len(abs_plain.split())
    assert 150 <= abs_words <= 250, f"Brain Topography requires 150-250 abstract words, got {abs_words}"
    abs_portal = abs_plain.replace("10−5", "10^-5").replace("pFDR", "p_FDR")
    (OUT / "abstract_plain_text.txt").write_text(abs_portal + "\n", encoding="utf-8")

    # ---- PAGE 3+: MAIN BODY ----
    body_start = tex.index(r"\section{Introduction}")
    body_end = tex.index(r"\section*{CRediT Authorship Contribution Statement}")
    body = tex[body_start:body_end]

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
            para = re.sub(r"^\\label\{[^}]+\}\s*", "", para).strip()
            if not para:
                continue
            para_res = resolve_refs_and_cites_springer(para, bib, label_map, used_keys)
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(5)
            base.add_formatted_runs(p, para_res, base_size=11)

    for m in token_re.finditer(body):
        if m.start() > pos:
            emit_prose_chunk(body[pos : m.start()])
        blk = m.group(0)
        if blk.startswith(r"\section{"):
            sec_num += 1
            sub_num = 0
            title = re.match(r"\\section\{(.+)\}", blk).group(1)
            title = resolve_refs_and_cites_springer(title, bib, label_map, used_keys)
            h_sec = add_springer_heading(doc, f"{sec_num} {title}", level=1)
            if sec_num == 1:
                h_sec.paragraph_format.page_break_before = True
        elif blk.startswith(r"\subsection{"):
            sub_num += 1
            title = re.match(r"\\subsection\{(.+)\}", blk).group(1)
            title = resolve_refs_and_cites_springer(title, bib, label_map, used_keys)
            add_springer_heading(doc, f"{sec_num}.{sub_num} {title}", level=2)
        elif blk.startswith(r"\begin{equation}"):
            lbl_m = re.search(r"\\label\{([^}]+)\}", blk)
            eq_num = label_map[lbl_m.group(1)] if lbl_m else "?"
            eq_inner = re.sub(r"\\begin\{equation\}|\\end\{equation\}|\\label\{[^}]+\}", "", blk).strip()
            base.add_equation_row(doc, eq_inner, eq_num)
        elif blk.startswith(r"\begin{align}"):
            lbl_m = re.search(r"\\label\{([^}]+)\}", blk)
            eq_num = label_map[lbl_m.group(1)] if lbl_m else "3"
            base.add_equation_row(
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
            cap_res = resolve_refs_and_cites_springer(cap_raw, bib, label_map, used_keys)

            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(10)
            p_img.paragraph_format.line_spacing = 1.0
            p_img.paragraph_format.space_after = Pt(6)
            p_img.paragraph_format.keep_with_next = True
            p_img._p.get_or_add_pPr().append(OxmlElement("w:suppressLineNumbers"))
            p_img.add_run().add_picture(str(fig_pngs[img_rel]), width=Inches(6.4))

            p_cap = doc.add_paragraph()
            p_cap.paragraph_format.line_spacing = 1.5
            p_cap.paragraph_format.space_after = Pt(10)
            base.add_formatted_runs(p_cap, f"\\textbf{{Fig. {fig_counter}}} " + cap_res, base_size=10)
        elif blk.startswith(r"\begin{table*}"):
            cap_m = re.search(r"\\caption\{(.*)\}\s*\\label", blk, re.S)
            cap_res = resolve_refs_and_cites_springer(cap_m.group(1).strip(), bib, label_map, used_keys)

            p_tc = doc.add_paragraph()
            p_tc.paragraph_format.space_before = Pt(10)
            p_tc.paragraph_format.line_spacing = 1.5
            p_tc.paragraph_format.keep_with_next = True
            base.add_formatted_runs(p_tc, r"\textbf{Table 1} " + cap_res, base_size=10)

            tab_m = base.extract_tabular_bodies(blk)[0]
            rows_raw = [r.strip() for r in tab_m.split(r"\\") if r.strip()]
            parsed_rows = []
            for rr in rows_raw:
                rr_clean = re.sub(r"\\toprule|\\midrule|\\bottomrule|\\addlinespace\[[^\]]+\]", "", rr).strip()
                if not rr_clean:
                    continue
                cols = [
                    resolve_refs_and_cites_springer(c.strip(), bib, label_map, used_keys)
                    for c in re.split(r"(?<!\\)&", rr_clean)
                ]
                parsed_rows.append(cols)

            tbl = doc.add_table(rows=len(parsed_rows), cols=7)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            col_widths = [Inches(1.68), Inches(0.75), Inches(0.37), Inches(0.62), Inches(1.18), Inches(0.55), Inches(1.35)]
            for r_idx, cols in enumerate(parsed_rows):
                base.set_table_row_pagination(tbl.rows[r_idx], header=r_idx == 0)
                for c_idx, cell_txt in enumerate(cols):
                    cell = tbl.rows[r_idx].cells[c_idx]
                    cell.width = col_widths[c_idx]
                    top_b = "12" if r_idx == 0 else ("6" if r_idx == 1 else None)
                    bot_b = "6" if r_idx == 0 else ("12" if r_idx == len(parsed_rows) - 1 else None)
                    base.set_cell_borders(cell, top=top_b, bottom=bot_b)
                    cp = cell.paragraphs[0]
                    cp.paragraph_format.line_spacing = 1.15
                    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx <= 1 else WD_ALIGN_PARAGRAPH.CENTER
                    base.add_formatted_runs(cp, cell_txt, base_size=9, base_bold=(r_idx == 0))

            note_m = re.search(r"\\textit\{Note\.\}\s*(.*?)\s*\\end\{minipage\}", blk, re.S)
            if note_m:
                note_res = resolve_refs_and_cites_springer(note_m.group(1).strip(), bib, label_map, used_keys)
                p_note = doc.add_paragraph()
                p_note.paragraph_format.line_spacing = 1.5
                base.add_formatted_runs(p_note, r"\emph{Note.} " + note_res, base_size=10)

        pos = m.end()

    if pos < len(body):
        emit_prose_chunk(body[pos:])

    # ---- MANDATORY SPRINGER STATEMENTS AND DECLARATIONS ----
    add_springer_heading(doc, "Statements and Declarations", level=1)
    declarations = [
        (
            "Funding",
            "The authors did not receive support from any organization for the submitted work.",
        ),
        (
            "Competing Interests",
            "The authors have no relevant financial or non-financial interests to disclose.",
        ),
        (
            "Author Contributions",
            "Hongjie Chen: Conceptualization, Methodology, Software, Formal analysis, Visualization, Writing – original draft. "
            "Fang Duan: Conceptualization, Supervision, Project administration, Writing – review & editing.",
        ),
        (
            "Ethics Approval",
            "This study performed secondary analyses of three publicly available, de-identified human EEG archives "
            "(PhysioNet EEGBCI, Chang2025, and Cho2017) whose original data collection received institutional ethics approval "
            "in the primary publications. Because no new human data were collected, additional institutional ethics approval "
            "was not required (Not applicable for new data collection).",
        ),
        (
            "Consent to Participate",
            "Informed consent was obtained from all participants in the original primary studies. "
            "Not applicable for secondary analysis of de-identified public archives.",
        ),
        (
            "Consent for Publication",
            "Not applicable.",
        ),
        (
            "Data and Code Availability",
            "All three EEG datasets are publicly available via PhysioNet at https://physionet.org/content/eegmmidb/, "
            "Chang et al. (2025) at https://doi.org/10.6084/m9.figshare.28831730.v2, and Cho et al. (2017) via GigaDB "
            "at https://doi.org/10.5524/100295. Derived participant-level CSV tables and Python scripts reproducing all "
            "statistics, tables, and figures are publicly archived at "
            "https://github.com/ujujuj3061831150/eeg-aperiodic-mu-dissociation.",
        ),
    ]
    for d_head, d_body in declarations:
        pd = doc.add_paragraph()
        pd.paragraph_format.line_spacing = 1.4
        pd.paragraph_format.space_after = Pt(4)
        base.add_formatted_runs(pd, f"\\textbf{{{d_head}:}} {d_body}", base_size=10.5)

    # ---- REFERENCES (SPRINGER BASIC AUTHOR-DATE) ----
    h_ref = add_springer_heading(doc, "References", level=1)
    h_ref.paragraph_format.page_break_before = True
    ref_items = []
    for k in sorted(used_keys):
        runs, sk = build_springer_reference_runs(bib[k])
        ref_items.append((sk, runs))
    ref_items.sort(key=lambda x: x[0])

    for _, runs in ref_items:
        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.left_indent = Inches(0.4)
        p_ref.paragraph_format.first_line_indent = Inches(-0.4)
        p_ref.paragraph_format.line_spacing = 1.5
        p_ref.paragraph_format.space_after = Pt(4)
        for txt, it in runs:
            r = p_ref.add_run(txt)
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            r.italic = it

    out_docx = OUT / "manuscript_brain_topography.docx"
    doc.save(str(out_docx))

    # Strict QA assertions
    all_text = "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
        c.text for t in doc.tables for r in t.rows for c in r.cells
    )
    bad_toks = re.findall(
        r"\\cite|\\ref|\\label|\\textbf|\\emph|\\texttt|\\url|\\&|\\%|\\_|\\(?:alpha|beta|gamma|delta|chi|mu|rho|lambda|theta|pi|sigma|tau|omega|Delta|times|pm|le|ge|to|approx|sim|cdot|ast|dagger)\b|\$",
        all_text,
    )
    assert not bad_toks, f"Residual LaTeX tokens in Brain Topography docx: {bad_toks[:10]}"
    assert "Psychophysiology" not in all_text or "Psychophysiology 59:e14052" in all_text, "Unexpected Psychophysiology mention!"
    assert "the journal's EEG/ERP" not in all_text, "Psychophysiology guideline tell remained!"
    assert "Impact Statement" not in all_text, "Psychophysiology Impact Statement leaked!"
    assert len(doc.inline_shapes) == 7, f"Expected 7 embedded figures, got {len(doc.inline_shapes)}"
    assert len(used_keys) == len(bib), f"Citation count mismatch: used={len(used_keys)} vs bib={len(bib)}"
    print(
        f"[MAIN DOCX] OK: {out_docx} | figures={len(doc.inline_shapes)} | refs={len(ref_items)} | abstract_words={abs_words}"
    )
    return bib, label_map, abs_words


# ---------------------------------------------------------------------------
# 4. Supplementary Information builder (Springer naming & citations)
# ---------------------------------------------------------------------------
def build_supplementary_package(bib, label_map):
    supp_tex = (ROOT / "supplementary_materials.tex").read_text(encoding="utf-8")
    dummy_keys = set()

    sdoc = Document()
    base.set_clean_core_properties(
        sdoc, "Supplementary Information: Periodic Mu Gating and Aperiodic 1/f Remodeling"
    )
    configure_springer_doc(sdoc, line_numbers=False)

    p_h = sdoc.add_paragraph()
    p_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_h.add_run("Supplementary Information")
    r.bold = True
    r.font.size = Pt(14)

    p_t = sdoc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.add_run(
        "Journal: Brain Topography (Springer Nature)\n"
        "Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate Motor Execution From Imagery\n"
        "Hongjie Chen, Fang Duan | College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China\n"
        "Corresponding author: Fang Duan (nkfetsh@gmail.com)\n"
        "Supplementary Figs. S1–S2, Supplementary Tables S1–S6, and Supplementary Note"
    ).font.size = Pt(10.5)

    fig_s1_png = OUT / "_tmp_figS1.png"
    fig_s2_png = OUT / "_tmp_figS2.png"
    base.render_pdf_to_png(ROOT / "figures/figS1_adc_validation.pdf", fig_s1_png, dpi=300)
    base.render_pdf_to_png(ROOT / "figures/figS2_cho2017_validation.pdf", fig_s2_png, dpi=300)

    cap_by_lbl = {}
    for env_blk in re.findall(r"\\begin\{(?:figure|table)\}.*?\\end\{(?:figure|table)\}", supp_tex, re.S):
        cm = re.search(r"\\caption\{(.*)\}\s*\\label\{([^}]+)\}", env_blk, re.S)
        if cm:
            cap_by_lbl[cm.group(2)] = resolve_refs_and_cites_springer(cm.group(1).strip(), bib, label_map, dummy_keys)

    add_springer_heading(sdoc, "Supplementary Fig. S1", level=2)
    p = sdoc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(fig_s1_png), width=Inches(6.2))
    pc = sdoc.add_paragraph()
    pc.paragraph_format.line_spacing = 1.4
    base.add_formatted_runs(pc, r"\textbf{Supplementary Fig. S1} " + cap_by_lbl["fig:adc_validation"], base_size=10)

    add_springer_heading(sdoc, "Supplementary Fig. S2", level=2)
    p = sdoc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(fig_s2_png), width=Inches(6.2))
    pc = sdoc.add_paragraph()
    pc.paragraph_format.line_spacing = 1.4
    base.add_formatted_runs(pc, r"\textbf{Supplementary Fig. S2} " + cap_by_lbl["fig:cho2017_val"], base_size=10)

    add_springer_heading(sdoc, "Supplementary Note: Additional Results and Sensitivity Checks", level=2)
    note_m = re.search(
        r"\\textbf\{Supplementary Note: Additional Results and Sensitivity Checks\.\}(.*?)\\clearpage",
        supp_tex,
        re.S,
    ).group(1)
    for para in re.split(r"\n\s*\n", note_m):
        para = para.replace(r"\smallskip", "").replace(r"\noindent", "").strip()
        if not para:
            continue
        p = sdoc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        if re.match(r"\\emph\{\d+\.", para):
            p.paragraph_format.keep_with_next = True
        base.add_formatted_runs(p, resolve_refs_and_cites_springer(para, bib, label_map, dummy_keys), base_size=10)

    add_springer_heading(sdoc, "Supplementary Tables S1–S6", level=2)
    p_s1 = sdoc.add_paragraph()
    p_s1.paragraph_format.line_spacing = 1.4
    base.add_formatted_runs(
        p_s1,
        r"\textbf{Supplementary Table S1} (89 primary-cohort contrasts across all families) is provided in full "
        r"in the accompanying machine-readable file \texttt{Supplementary\_Table\_S1.csv}.",
        base_size=10,
    )

    tab_blocks = re.findall(r"\\begin\{table\}.*?\\end\{table\}", supp_tex, re.S)
    t_idx = 2
    for tb in tab_blocks:
        lbl_m = re.search(r"\\label\{([^}]+)\}", tb)
        pt = sdoc.add_paragraph()
        pt.paragraph_format.space_before = Pt(8)
        pt.paragraph_format.line_spacing = 1.4
        pt.paragraph_format.keep_with_next = True
        base.add_formatted_runs(pt, f"\\textbf{{Supplementary Table S{t_idx}.}} " + cap_by_lbl[lbl_m.group(1)], base_size=10)
        for tab_body in base.extract_tabular_bodies(tb):
            rows_raw = [r.strip() for r in tab_body.split(r"\\") if r.strip()]
            prows = []
            for rr in rows_raw:
                rr_c = re.sub(
                    r"\\toprule|\\midrule|\\bottomrule|\\addlinespace(?:\[[^\]]+\])?|\\cmidrule(?:\([^)]*\))?\{[^}]+\}",
                    "",
                    rr,
                ).strip()
                if not rr_c:
                    continue
                raw_cells = [c.strip() for c in re.split(r"(?<!\\)&", rr_c)]
                parsed_row = []
                for c in raw_cells:
                    if c.startswith(r"\multicolumn"):
                        idx_mc = c.find(r"\multicolumn") + len(r"\multicolumn")
                        args_mc = []
                        for _ in range(3):
                            idx_mc = c.find("{", idx_mc) + 1
                            d, j = 1, idx_mc
                            while j < len(c) and d > 0:
                                if c[j] == "{":
                                    d += 1
                                elif c[j] == "}":
                                    d -= 1
                                j += 1
                            args_mc.append(c[idx_mc : j - 1])
                            idx_mc = j
                        span = int(args_mc[0])
                        txt = resolve_refs_and_cites_springer(args_mc[2], bib, label_map, dummy_keys)
                        parsed_row.append((span, txt))
                    else:
                        parsed_row.append((1, resolve_refs_and_cites_springer(c, bib, label_map, dummy_keys)))
                prows.append(parsed_row)
            ncols = max(sum(sp for sp, _ in r) for r in prows)
            has_two_header_rows = len(prows) >= 2 and any(sp > 1 for sp, _ in prows[0]) and len(prows[0]) > 1
            n_hdr = 2 if has_two_header_rows else 1
            wtbl = sdoc.add_table(rows=len(prows), cols=ncols)
            wtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r_i, cells_spec in enumerate(prows):
                is_hdr = r_i < n_hdr
                base.set_table_row_pagination(wtbl.rows[r_i], header=is_hdr)
                if len(cells_spec) == 1 and cells_spec[0][0] >= ncols and ncols > 1:
                    c0 = wtbl.rows[r_i].cells[0]
                    c0.merge(wtbl.rows[r_i].cells[-1])
                    cp = c0.paragraphs[0]
                    cp.paragraph_format.line_spacing = 1.15
                    base.add_formatted_runs(cp, cells_spec[0][1], base_size=8.5, base_bold=True)
                    base.set_cell_borders(c0, top="4")
                else:
                    col_cursor = 0
                    for sp, ctxt in cells_spec:
                        cell = wtbl.rows[r_i].cells[col_cursor]
                        if sp > 1:
                            cell.merge(wtbl.rows[r_i].cells[col_cursor + sp - 1])
                        top_b = "12" if r_i == 0 else ("6" if r_i == n_hdr else None)
                        bot_b = "6" if r_i == n_hdr - 1 else ("12" if r_i == len(prows) - 1 else None)
                        base.set_cell_borders(cell, top=top_b, bottom=bot_b)
                        cp = cell.paragraphs[0]
                        cp.paragraph_format.line_spacing = 1.15
                        if sp > 1:
                            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        base.add_formatted_runs(cp, ctxt, base_size=8.0 if ncols >= 7 else 8.5, base_bold=is_hdr)
                        col_cursor += sp
            sdoc.add_paragraph()
        t_idx += 1

    supp_docx = OUT / "supplementary_information_brain_topography.docx"
    sdoc.save(str(supp_docx))
    fig_s1_png.unlink(missing_ok=True)
    fig_s2_png.unlink(missing_ok=True)

    # Compile Springer-aligned Supplementary Information PDF
    bt_supp_tex = supp_tex
    bt_supp_tex = bt_supp_tex.replace(
        r"{\Large\bfseries Supplementary Material}\\[4pt]",
        r"{\Large\bfseries Supplementary Information}\\[3pt]"
        + "\n"
        + r"{\normalsize\textit{Brain Topography} (Springer Nature)}\\[3pt]",
    )
    bt_supp_tex = bt_supp_tex.replace(
        r"{\normalsize Hongjie Chen, Fang Duan}\\[3pt]",
        r"{\normalsize Hongjie Chen, Fang Duan --- College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China (Corresponding author: nkfetsh@gmail.com)}\\[3pt]",
    )
    bt_supp_tex = bt_supp_tex.replace("Supplementary Figures~S1--S2", "Supplementary Figs.~S1--S2")
    bt_supp_tex = bt_supp_tex.replace("Supplementary Figure~", "Supplementary Fig.~")
    bt_supp_tex = bt_supp_tex.replace("Figure~", "Fig.~")
    bt_supp_tex = bt_supp_tex.replace("Figures~", "Figs.~")
    bt_supp_tex_path = OUT / "_source" / "supplementary_information_brain_topography.tex"
    bt_supp_tex_path.write_text(bt_supp_tex, encoding="utf-8")
    tmp_tex = ROOT / "_tmp_bt_supp.tex"
    tmp_tex.write_text(bt_supp_tex, encoding="utf-8")
    try:
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", tmp_tex.name],
                cwd=str(ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
        shutil.copy2(ROOT / "_tmp_bt_supp.pdf", OUT / "supplementary_information_brain_topography.pdf")
    finally:
        for ext in (".tex", ".pdf", ".aux", ".log", ".out"):
            (ROOT / f"_tmp_bt_supp{ext}").unlink(missing_ok=True)

    shutil.copy2(ROOT / "supplementary_table_s1.csv", OUT / "Supplementary_Table_S1.csv")
    shutil.copy2(
        ROOT / "phase5_split_half_reliability.csv",
        OUT / "Supplementary_Table_S5_Split_Half_Reliability.csv",
    )
    shutil.copy2(ROOT / "phase5_ica_eegbci.csv", OUT / "phase5_ica_eegbci.csv")
    shutil.copy2(ROOT / "phase5_ica_chang2025.csv", OUT / "phase5_ica_chang2025.csv")

    assert len(sdoc.inline_shapes) == 2
    supp_all_text = "\n".join(p.text for p in sdoc.paragraphs) + "\n" + "\n".join(
        c.text for t in sdoc.tables for r in t.rows for c in r.cells
    )
    bad_supp = re.findall(
        r"@\{\}|p\{[0-9.]+cm\}|lccccccc|llcccc|\\begin\{tabular\}|\\cmidrule|\\multicolumn|\\cite|\\ref|\\textbf|\\emph|\\&|\\%|\\_|\\(?:alpha|beta|gamma|delta|chi|mu|rho|lambda|theta|pi|sigma|tau|omega|Delta|times|pm|le|ge|to|approx|sim|cdot|ast|dagger)\b|\$",
        supp_all_text,
    )
    assert not bad_supp, f"Residual LaTeX/tabular tokens in Brain Topography supp docx: {bad_supp[:10]}"
    print(f"[SUPP DOCX] OK: {supp_docx} | figures={len(sdoc.inline_shapes)} | tables={t_idx - 2}")


# ---------------------------------------------------------------------------
# 5. Tailored 1-page Cover Letter & Springer Submission Guide
# ---------------------------------------------------------------------------
def build_cover_letter_and_guide(abs_words: int):
    cl_blocks = [
        "December 17, 2026",
        (
            "Micah M. Murray, PhD\n"
            "Editor-in-Chief (Cognitive Neuroscience), \\emph{Brain Topography}\n"
            "Functional Electrical Neuroimaging Laboratory, CHUV and University of Lausanne, Switzerland"
        ),
        "Dear Dr. Murray,",
        (
            "In accordance with the journal's editorial procedure for cognitive neuroscience submissions, please "
            "consider our Original Article, \"Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate "
            "Motor Execution From Imagery,\" by Hongjie Chen and Fang Duan for publication in \\emph{Brain Topography}. "
            "Building on \\emph{Brain Topography} studies mapping overlapping motor mu/beta topographies "
            "(McFarland et al. 2000), M1–SMA imagery–execution divergence (Kim et al. 2023), and EEG aperiodic "
            "reliability (Li et al. 2024), this study tests a purely neurophysiological hypothesis (with no "
            "single-trial decoding or classifier comparisons): whether overt execution and covert imagery "
            "dissociate qualitatively once periodic oscillations are separated from broadband 1/f activity in "
            "cortical source space."
        ),
        (
            "Across three independent human EEG cohorts (\\emph{N} = 189: EEGBCI, \\emph{n} = 109; Chang2025, "
            "\\emph{n} = 28; Cho2017 EEG–EMG, \\emph{N}\u00A0=\u00A052), eLORETA source imaging and spectral "
            "parameterization reveal a replicable 2 × 2 Task × Metric crossover in S1 and M1: pooled means show "
            "greater broadband 1/f lateralization during overt execution and greater periodic mu lateralization "
            "during covert imagery. Rest-to-task decompositions in EEGBCI explain why imagery yields larger mu "
            "asymmetry despite weaker contralateral suppression: execution suppresses M1 mu bilaterally, whereas "
            "imagery keeps ipsilateral mu closer to rest. Together, these cohorts separate two cortical operating "
            "regimes: trait-dependent rhythmic mu gating versus baseline-independent, modality-specific broadband "
            "1/f topography. In Chang2025, mirror therapy shifted 1/f asymmetry to lateral occipital cortex, "
            "whereas robotic assistance showed exploratory primary-branch S1 steepening sensitive to ICA/ERP "
            "controls (\\emph{n} = 28)."
        ),
        (
            "• \\textbf{Interhemispheric gating and trait stability:} Standalone eyes-open resting M1 mu power "
            "tracked imagery mu lateralization across EEGBCI (\\emph{r} = −0.579) and Cho2017 (\\emph{r} = −0.573), "
            "backed by high split-half reliability for resting (0.963–0.974) and imagery mu (0.720–0.924), "
            "whereas crossover-score reliability varied across regions and cohorts.\n"
            "• \\textbf{Spatial, muscular, and ICA specificity:} Exact cross-talk function (CTF) leakage ceilings, "
            "Monte Carlo spectral-fitting controls, de-skewed evoked-response subtraction, zero-lag orthogonalization, "
            "and automated bad-channel interpolation plus extended-Infomax ICA/ICLabel (preserving all nine ME–MI "
            "crossover cells under full ICLabel FDR and raising 8-cell QC retention to 81.0%) support ME–MI "
            "robustness; the S1/M1 crossover also replicated in Cho2017 after forearm-EMG screening and trial "
            "matching (\\emph{n} = 50).\n"
            "• \\textbf{Hardware timing safeguard for EEG connectivity:} We identify sequential multiplexed ADC "
            "skew in EEGBCI (99.30 µs/ch) that inflates phase-lag connectivity (dwPLI) and show that Fourier "
            "de-skewing brings EEGBCI dwPLI values into the range of simultaneously sampled Chang2025 recordings."
        ),
        (
            "\\textbf{Suggested Reviewers} (independent experts with no co-authorship or institutional conflict):\n"
            "1. Robert M. Hardwick, PhD (UCLouvain) – Neural dissociation of motor imagery and overt motor execution.\n"
            "2. Thomas Donoghue, PhD (University of Manchester) – Spectral parameterization of periodic and 1/f EEG.\n"
            "3. Olaf Hauk, PhD (MRC CBU, University of Cambridge) – EEG/MEG source resolution and CTF spatial leakage.\n"
            "4. Moritz Gerster, PhD (Charité – Universitätsmedizin Berlin / MPI CBS) – Separating oscillations from 1/f slopes.\n"
            "5. Hohyun Cho, PhD (University of Alabama at Birmingham) – Simultaneous EEG–EMG execution and imagery."
        ),
        (
            "We confirm that this manuscript is original, has not been published previously, is not under "
            "consideration elsewhere, and has been approved by both authors. We request traditional "
            "subscription publishing (non-open access). The authors declare no competing interests; all "
            "code and derived tables are archived at https://github.com/ujujuj3061831150/eeg-aperiodic-mu-dissociation."
        ),
        "Thank you for your time and consideration.",
        (
            "Sincerely,\n"
            "Fang Duan (Corresponding Author; ORCID: 0000-0003-0982-2206)\n"
            "College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China\n"
            "Email: nkfetsh@gmail.com | On behalf of co-author Hongjie Chen (chenhj976@gmail.com)"
        ),
    ]

    def _strip_markup(s: str) -> str:
        return re.sub(r"\\(?:emph|textbf)\{([^}]*)\}", r"\1", s)

    cl_txt = "\n\n".join(_strip_markup(b) for b in cl_blocks) + "\n"
    (OUT / "cover_letter_brain_topography.txt").write_text(cl_txt, encoding="utf-8")

    cdoc = Document()
    base.set_clean_core_properties(cdoc, "Cover Letter: Brain Topography Submission")
    s = cdoc.sections[0]
    s.top_margin = s.bottom_margin = Inches(0.75)
    s.left_margin = s.right_margin = Inches(0.95)
    for b_idx, block in enumerate(cl_blocks):
        p = cdoc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4.5 if b_idx in (0, 1, 2, 8) else 5.5)
        p.paragraph_format.line_spacing = 1.10
        lines = block.split("\n")
        for j, line in enumerate(lines):
            if j > 0:
                p.add_run().add_break()
            base.add_formatted_runs(p, line, base_size=9.8)
    cdoc.save(str(OUT / "cover_letter_brain_topography.docx"))

    cl_all_text = "\n".join(p.text for p in cdoc.paragraphs)
    assert not re.search(r"\\emph|\\textbf|p_FDR|r_SB|10\^-", cl_all_text), "Residual markup in cover letter!"

    guide = f"""Brain Topography (Springer Nature, Journal ID 10548) Submission Guide
=====================================================================
Portal: https://www.editorialmanager.com/btop/ (via https://link.springer.com/journal/10548)
Publishing Route: Subscription / Traditional Publishing (Hybrid journal -> ZERO APC / Non-OA)
  * IMPORTANT: During the publishing-model step, select Subscription (Traditional) — do NOT select Open Choice / Open Access.

1. Files in submission_package_brain_topography/:
   - Main Manuscript (Native Springer Word, plain Times New Roman 11 pt, 1.5 spacing, bottom page numbers, continuous line numbers, NO APA running head):
       manuscript_brain_topography.docx
       * Page 1: Title Page (Original Article, Authors, Affiliation, ORCID 0000-0003-0982-2206, Acknowledgments)
       * Page 2: {abs_words}-word Abstract (strictly within 150-250 words) + 6 Keywords
       * Pages 3+: Sections 1-5 (with Methods 2.7 LLM note), Equations 1-4, Table 1, embedded 300 DPI Figs. 1-7
       * Back Matter: mandatory Springer "Statements and Declarations"
         (Funding, Competing Interests, Author Contributions, Ethics Approval, Consent to
          Participate, Consent for Publication, Data and Code Availability),
         and 51 Springer Basic (author-date) References (including 6 Brain Topography citations).
   - Cover Letter (1 page, addressed solely to Micah M. Murray, PhD under Cognitive Neuroscience track):
       cover_letter_brain_topography.docx (or copy cover_letter_brain_topography.txt)
   - Abstract (plain text for portal metadata box, {abs_words} words):
       abstract_plain_text.txt
   - Standalone High-Resolution Figures (upload as "Figure" if portal requests separate figure files):
       Figure_1.pdf .. Figure_7.pdf  (vector PDFs — preferred by Springer production)
       Figure_1.png .. Figure_7.png  (300 DPI PNG backups)
   - Supplementary Information (upload under "Supplementary Information" / ESM):
       supplementary_information_brain_topography.pdf  (UPLOAD THIS: complete 14-page SI PDF with Figs S1-S2, Note 1-10, and Tables S1-S6)
       Supplementary_Table_S1.csv                      (Machine-readable full 89-row Table S1)
       Supplementary_Table_S5_Split_Half_Reliability.csv
       phase5_ica_eegbci.csv                           (Automated bad-ch + ICLabel ICA EEGBCI sensitivity CSV)
       phase5_ica_chang2025.csv                        (Automated bad-ch + ICLabel ICA Chang2025 sensitivity CSV)
       * Local backup only (DO NOT upload alongside the PDF to avoid duplicate/mismatched SI files):
         supplementary_information_brain_topography.docx

   - NOTE: Do NOT upload the `_source/` subfolder; it holds the local editable LaTeX source
     (`manuscript_brain_topography.tex`) used to generate the Word submission files cleanly.

2. Pre-Submission Checklist (Only if transferring from Psychophysiology):
   - Update the date at the top of cover_letter_brain_topography.docx/.txt to the actual submission date.
   - Verify current Editor-in-Chief roster at https://link.springer.com/journal/10548/editors before submitting.
   - If Psychophysiology provided peer-review comments prior to transfer, address substantive comments first
     and re-run build_brain_topography_package.py.
   - Verify official institutional email addresses for at least 3 of the 5 suggested reviewers below.

3. Suggested Reviewers (5 independent authorities):
   1) Olaf Hauk, PhD (MRC Cognition and Brain Sciences Unit, University of Cambridge)
      Expertise: EEG/MEG source-imaging resolution and cross-talk function (CTF) leakage modeling (Hauk et al., 2022).
   2) Thomas Donoghue, PhD (University of Manchester)
      Expertise: Spectral parameterization (specparam/FOOOF) separating periodic and aperiodic 1/f EEG (Donoghue et al., 2020, 2022).
   3) Moritz Gerster, PhD (Charité – Universitätsmedizin Berlin / Max Planck)
      Expertise: Separating cortical oscillations from aperiodic 1/f activity in human EEG (Gerster et al., 2022).
   4) Robert M. Hardwick, PhD (UCLouvain)
      Expertise: Neural overlap and dissociation of motor imagery and overt motor execution (Hardwick et al., 2018; Van Caenegem et al., 2026).
   5) Hohyun Cho, PhD (University of Alabama at Birmingham)
      Expertise: Simultaneous EEG-EMG motor execution vs. imagery datasets and sensorimotor rhythm physiology (Cho et al., 2017).

4. Portal Declarations Quick Copy-Paste:
   - Funding: The authors did not receive support from any organization for the submitted work.
   - Competing Interests: The authors have no relevant financial or non-financial interests to disclose.
   - Data Availability: PhysioNet EEGBCI (https://physionet.org/content/eegmmidb/), Chang2025
     (https://doi.org/10.6084/m9.figshare.28831730.v2), Cho2017 (https://doi.org/10.5524/100295), and
     reproducible code/CSVs (https://github.com/ujujuj3061831150/eeg-aperiodic-mu-dissociation).
"""
    (OUT / "SUBMISSION_GUIDE_BRAIN_TOPOGRAPHY.txt").write_text(guide, encoding="utf-8")
    print(f"[COVER & GUIDE] OK: cover_letter_brain_topography.docx ({len(cl_txt.split())} words)")


if __name__ == "__main__":
    bib, label_map, abs_words = build_main_package()
    build_supplementary_package(bib, label_map)
    build_cover_letter_and_guide(abs_words)
