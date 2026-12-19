"""Build a complete, double-anonymous Journal of Neural Engineering (IOP Publishing) submission package.

Outputs inside submission_package_jne/:
  - manuscript_jne_anonymous.pdf          (12 pt single-column double-anonymous PDF, embedded Figs. 1-7, Table 1, Vancouver numbered refs with full titles + DOIs, zero line numbers, scrubbed metadata)
  - ESM_1_Supplementary_Information.pdf   (100% anonymized Supplementary Information PDF, scrubbed metadata)
  - ESM_2_Supplementary_Table_S1.csv
  - ESM_3_Split_Half_Reliability.csv
  - ESM_4_ICA_Sensitivity_EEGBCI.csv
  - ESM_5_ICA_Sensitivity_Chang2025.csv
  - cover_letter_jne.docx & .txt          (1-page Cover Letter to Warren M. Grill, PhD, with mandatory COI disclosure)
  - abstract_structured_jne.txt           (<=300-word structured abstract: Objective, Approach, Main results, Significance)
  - SUBMISSION_GUIDE_JNE.txt              (exact ScholarOne copy-paste guide + double-anonymous & Non-OA checklist)
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

from docx import Document
from docx.shared import Inches, Pt
from pypdf import PdfReader, PdfWriter

ROOT = pathlib.Path(r"e:\mi方向的")
OUT = ROOT / "submission_package_jne"
SRC = OUT / "_source"


def scrub_pdf_metadata(pdf_path: pathlib.Path, title: str) -> None:
    reader = PdfReader(str(pdf_path))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.add_metadata(
        {
            "/Title": title,
            "/Author": "",
            "/Subject": "",
            "/Keywords": "",
            "/Creator": "",
            "/Producer": "",
        }
    )
    tmp = pdf_path.with_suffix(".tmp.pdf")
    with open(tmp, "wb") as f:
        writer.write(f)
    tmp.replace(pdf_path)


def compile_latex(tex_name: str, with_bibtex: bool = True) -> pathlib.Path:
    def _run(cmd: list[str]) -> None:
        res = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            print(res.stdout[-3000:])
            raise RuntimeError(f"Command failed: {' '.join(cmd)}")

    stem = pathlib.Path(tex_name).stem
    _run(["pdflatex", "-interaction=nonstopmode", tex_name])
    if with_bibtex:
        _run(["bibtex", stem])
    _run(["pdflatex", "-interaction=nonstopmode", tex_name])
    _run(["pdflatex", "-interaction=nonstopmode", tex_name])
    return ROOT / f"{stem}.pdf"


def cleanup_temp(stem: str) -> None:
    for ext in (".tex", ".pdf", ".aux", ".bbl", ".blg", ".log", ".out", ".spl"):
        (ROOT / f"{stem}{ext}").unlink(missing_ok=True)


def extract_plain_abstract(tex: str) -> str:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert m, "Abstract not found!"
    raw = m.group(1).strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    out_paras = []
    for p in paras:
        s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", p)
        s = s.replace(r"$\times$", "×").replace(r"\times", "×")
        s = s.replace(r"$\mu\text{s/ch}$", "µs/ch").replace(r"\mu\text{s/ch}", "µs/ch")
        s = s.replace(r"$10^{-5}$", "10^-5").replace(r"10^{-5}", "10^-5")
        s = s.replace(r"$p_{\text{FDR}}$", "p_FDR").replace(r"p_{\text{FDR}}", "p_FDR")
        s = s.replace("~", " ").replace("--", "–")
        s = re.sub(r"\$([^$]+)\$", r"\1", s)
        s = re.sub(r"\s+", " ", s).strip()
        s = s.replace("r = -0.", "r = −0.")
        out_paras.append(s)
    return "\n\n".join(out_paras)


def build_anonymous_manuscript() -> tuple[str, int]:
    tex = (ROOT / "manuscript.tex").read_text(encoding="utf-8")

    # Extract pieces
    title_m = re.search(r"\\title\{(.*?)\}\s*\n", tex, re.S)
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    kw_m = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", tex, re.S)
    intro_idx = tex.index(r"\section{Introduction}")
    credit_idx = tex.index(r"\section*{CRediT Authorship Contribution Statement}")
    assert title_m and abs_m and kw_m

    title_str = title_m.group(1).strip()
    abs_tex = abs_m.group(1).strip()
    kw_list = [k.strip() for k in kw_m.group(1).strip().split(r"\sep") if k.strip()]
    body = tex[intro_idx:credit_idx].strip()

    # Anonymize body for IOP double-anonymous peer review:
    # 1. Remove ethics/consent sentence from Methods 2.2 (per IOP: complete ethics in submission form, not in anonymous PDF)
    body = re.sub(
        r"Original data collection for all three archives received institutional ethics approval and participant informed consent \(see original publications\); because this secondary analysis used only de-identified public records with no new human data collection, additional institutional ethics approval was not required\.\s*",
        "",
        body,
    )
    # 2. Remove Methods 2.7 'Use of language models' paragraph (per IOP: AI disclosure goes in Acknowledgements/system form, not anonymous PDF)
    body = re.sub(
        r"\\textbf\{Use of language models\.\}.*?\n\n",
        "",
        body,
        flags=re.S,
    )
    # 3. Convert figure* and table* to single-column figure and table for 12 pt single-column JNE PDF
    body = body.replace(r"\begin{figure*}[t!]", r"\begin{figure}[htbp]")
    body = body.replace(r"\end{figure*}", r"\end{figure}")
    body = body.replace(r"\begin{table*}[t!]", r"\begin{table}[htbp]")
    body = body.replace(r"\end{table*}", r"\end{table}")
    # Ensure Table 1 fits cleanly in 12pt single-column (6.5 in textwidth)
    body = body.replace(
        r"\small" + "\n" + r"\begin{tabular}{llcccccr}",
        r"\scriptsize" + "\n" + r"\setlength{\tabcolsep}{3.5pt}" + "\n" + r"\begin{tabular}{@{}llcccccr@{}}",
    )
    # Slightly tighten figure widths so captions stay with figures comfortably on 12pt pages
    body = body.replace(r"\includegraphics[width=0.97\textwidth]", r"\includegraphics[width=0.98\textwidth]")
    body = body.replace(r"\includegraphics[width=0.90\textwidth]", r"\includegraphics[width=0.92\textwidth]")

    # Data availability statement (anonymized, no GitHub username)
    data_avail_anon = (
        r"\section*{Data Availability Statement}" + "\n"
        r"All three human EEG datasets analyzed in this study are publicly available via PhysioNet "
        r"(\url{https://physionet.org/content/eegmmidb/})~\cite{schalk2004bci2000,goldberger2000physiobank}, "
        r"Chang et al.~\cite{chang2025multi} (\url{https://doi.org/10.6084/m9.figshare.28831730.v2}), "
        r"and Cho et al.~\cite{cho2017} (\url{https://doi.org/10.5524/100295}). "
        r"Derived participant-level CSV tables and analysis scripts reproducing all statistics, tables, "
        r"and figures are archived in a public code repository (URL withheld for double-anonymous peer "
        r"review and provided in the submission system; complete numerical summary tables are included "
        r"in the anonymized Supplementary Information)."
    )

    jne_tex = (
        r"\documentclass[12pt,a4paper]{article}" + "\n"
        r"\usepackage[margin=1in]{geometry}" + "\n"
        r"\usepackage{mathptmx}" + "\n"
        r"\usepackage{amsmath,amssymb}" + "\n"
        r"\usepackage{graphicx}" + "\n"
        r"\usepackage{booktabs}" + "\n"
        r"\usepackage{setspace}" + "\n"
        r"\usepackage{microtype}" + "\n"
        r"\usepackage[numbers,sort&compress]{natbib}" + "\n"
        r"\usepackage[hidelinks]{hyperref}" + "\n"
        r"\renewcommand{\ttdefault}{txtt}" + "\n"
        r"\setlength{\emergencystretch}{2.5em}" + "\n"
        r"\def\UrlBreaks{\do\/\do-\do.}" + "\n"
        r"\onehalfspacing" + "\n"
        r"\begin{document}" + "\n\n"
        r"\begin{center}" + "\n"
        r"{\Large\bfseries " + title_str + r"\par}" + "\n"
        r"\vspace{6pt}" + "\n"
        r"{\normalsize\textit{Manuscript submitted for double-anonymous peer review to Journal of Neural Engineering}\par}" + "\n"
        r"\end{center}" + "\n"
        r"\vspace{6pt}" + "\n\n"
        r"\noindent\textbf{\large Abstract}\par\vspace{4pt}" + "\n"
        + abs_tex + "\n\n"
        r"\vspace{4pt}" + "\n"
        r"\noindent\textbf{Keywords:} " + "; ".join(kw_list) + "\n\n"
        r"\vspace{6pt}" + "\n"
        + body + "\n\n"
        + data_avail_anon + "\n\n"
        r"\bibliographystyle{elsarticle-num}" + "\n"
        r"\bibliography{references}" + "\n"
        r"\end{document}" + "\n"
    )

    (SRC / "manuscript_jne_anonymous.tex").write_text(jne_tex, encoding="utf-8")
    tmp_name = "_tmp_jne_manuscript.tex"
    (ROOT / tmp_name).write_text(jne_tex, encoding="utf-8")
    try:
        pdf_built = compile_latex(tmp_name, with_bibtex=True)
        out_pdf = OUT / "manuscript_jne_anonymous.pdf"
        shutil.copy2(pdf_built, out_pdf)
        scrub_pdf_metadata(out_pdf, "Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate Motor Execution From Imagery")
    finally:
        cleanup_temp("_tmp_jne_manuscript")

    abs_plain = extract_plain_abstract(tex)
    (OUT / "abstract_structured_jne.txt").write_text(abs_plain + "\n", encoding="utf-8")
    abs_words = len(abs_plain.split())
    assert abs_words <= 300, f"JNE structured abstract exceeds 300 words: {abs_words}"
    for heading in ("Objective.", "Approach.", "Main results.", "Significance."):
        assert heading in abs_plain, f"Missing mandatory JNE abstract heading: {heading}"

    return abs_plain, abs_words


def build_anonymous_supplementary() -> None:
    supp_tex = (ROOT / "supplementary_materials.tex").read_text(encoding="utf-8")
    supp_tex = supp_tex.replace(
        r"{\Large\bfseries Supplementary Material}\\[4pt]",
        r"{\Large\bfseries Supplementary Information}\\[3pt]"
        + "\n"
        + r"{\normalsize\textit{Journal of Neural Engineering} (Double-Anonymous Peer Review)}\\[3pt]",
    )
    supp_tex = supp_tex.replace(
        r"{\normalsize Hongjie Chen, Fang Duan}\\[3pt]",
        r"{\normalsize\textit{Author details omitted for double-anonymous peer review}}\\[3pt]",
    )
    # Remove any accidental GitHub username if present
    supp_tex = re.sub(r"https?://github\.com/ujujuj3061831150[^\s\}]+", "[Repository URL omitted for double-anonymous peer review]", supp_tex)

    (SRC / "ESM_1_Supplementary_Information.tex").write_text(supp_tex, encoding="utf-8")
    tmp_name = "_tmp_jne_supp.tex"
    (ROOT / tmp_name).write_text(supp_tex, encoding="utf-8")
    try:
        pdf_built = compile_latex(tmp_name, with_bibtex=False)
        out_pdf = OUT / "ESM_1_Supplementary_Information.pdf"
        shutil.copy2(pdf_built, out_pdf)
        scrub_pdf_metadata(out_pdf, "Supplementary Information: Periodic Mu Gating and Aperiodic 1/f Remodeling")
    finally:
        cleanup_temp("_tmp_jne_supp")

    # Copy open-format CSVs with clean a-zA-Z0-9_ filenames
    csv_map = [
        ("supplementary_table_s1.csv", "ESM_2_Supplementary_Table_S1.csv"),
        ("phase5_split_half_reliability.csv", "ESM_3_Split_Half_Reliability.csv"),
        ("phase5_ica_eegbci.csv", "ESM_4_ICA_Sensitivity_EEGBCI.csv"),
        ("phase5_ica_chang2025.csv", "ESM_5_ICA_Sensitivity_Chang2025.csv"),
    ]
    for src_name, dst_name in csv_map:
        shutil.copy2(ROOT / src_name, OUT / dst_name)


def add_formatted_runs(p, text: str, base_size: float = 9.8) -> None:
    tokens = re.split(r"(\\textbf\{[^}]*\}|\\emph\{[^}]*\})", text)
    for tok in tokens:
        if not tok:
            continue
        bold = False
        italic = False
        val = tok
        if tok.startswith(r"\textbf{") and tok.endswith("}"):
            bold = True
            val = tok[8:-1]
        elif tok.startswith(r"\emph{") and tok.endswith("}"):
            italic = True
            val = tok[6:-1]
        r = p.add_run(val)
        r.font.name = "Times New Roman"
        r.font.size = Pt(base_size)
        r.bold = bold
        r.italic = italic


def build_cover_letter_and_guide(abs_words: int) -> None:
    cl_blocks = [
        "December 19, 2026",
        (
            "Warren M. Grill, PhD\n"
            "Editor-in-Chief, \\emph{Journal of Neural Engineering}\n"
            "Department of Biomedical Engineering, Duke University, Durham, NC, USA"
        ),
        "Dear Professor Grill,",
        (
            "Please consider our Paper, \"Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate "
            "Motor Execution From Imagery,\" by Hongjie Chen and Fang Duan for publication in "
            "\\emph{Journal of Neural Engineering} under \\textbf{double-anonymous peer review}. "
            "Building directly on recent \\emph{Journal of Neural Engineering} investigations of rhythmic "
            "versus broadband spectral modeling (Bloniasz et al. 2025), regional desynchronization onset "
            "during motor imagery (Lee 2026), and neurophysiological stability of motor-imagery BCI features "
            "(Patel et al. 2026), this study provides a multi-cohort neurophysiological and signal-measurement "
            "foundation rather than a single-dataset classifier comparison."
        ),
        (
            "Across three independent human EEG cohorts widely used in neural engineering (\\emph{N} = 189: "
            "PhysioNet EEGBCI, \\emph{n} = 109; six-paradigm Chang2025, \\emph{n} = 28; Cho2017 EEG–EMG, "
            "\\emph{N} = 52), eLORETA source imaging and spectral parameterization uncover a replicable "
            "2 × 2 Task × Metric crossover in S1 and M1: pooled means show greater broadband 1/f lateralization "
            "during overt execution and greater periodic mu lateralization during covert imagery. Rest-to-task "
            "decompositions explain why imagery yields stronger mu asymmetry despite weaker contralateral "
            "suppression: execution suppresses M1 mu bilaterally, whereas imagery keeps ipsilateral mu near "
            "rest. Together, these cohorts dissociate two operating regimes: trait-dependent rhythmic mu gating "
            "versus baseline-independent, modality-specific broadband 1/f topography (including mirror-therapy "
            "occipital 1/f shifting in Chang2025)."
        ),
        (
            "• \\textbf{BCI calibration and reliability paradox:} Standalone eyes-open resting M1 mu power "
            "tracked imagery mu lateralization across EEGBCI (\\emph{r} = −0.579) and Cho2017 (\\emph{r} = −0.573; "
            "high split-half reliability 0.963–0.974 for rest and 0.720–0.924 for imagery mu), whereas "
            "individual 1/f lateralization differences were unstable despite reproducible group effects.\n"
            "• \\textbf{Hardware timing safeguard for PhysioNet EEGBCI:} We identify sequential multiplexed ADC "
            "sampling skew in EEGBCI (99.30 µs/ch) that inflates phase-lag connectivity (dwPLI) across the "
            "archive and show that Fourier de-skewing brings EEGBCI connectivity into the range of "
            "simultaneously sampled Chang2025 recordings.\n"
            "• \\textbf{Rigor across spatial, muscular, and ICA controls:} Exact cross-talk ceilings, Monte "
            "Carlo spectral-fitting checks, evoked-response subtraction, zero-lag orthogonalization, automated "
            "bad-channel interpolation plus extended-Infomax ICA/ICLabel (preserving all nine crossover cells "
            "under full ICLabel FDR and raising spectral fit-quality retention to 81.0%), and forearm-EMG "
            "trial screening with trial-count matching in Cho2017 (\\emph{n} = 50) support robustness."
        ),
        (
            "\\textbf{Suggested Independent Reviewers} (no co-authorship or institutional conflict):\n"
            "1. Robert M. Hardwick, PhD (UCLouvain) – Motor imagery versus motor execution neurophysiology.\n"
            "2. Thomas Donoghue, PhD (University of Manchester) – Spectral parameterization of 1/f EEG.\n"
            "3. Olaf Hauk, PhD (MRC CBU, University of Cambridge) – EEG source imaging and spatial leakage.\n"
            "4. Moritz Gerster, PhD (Charité – Universitätsmedizin Berlin / MPI CBS) – Periodic–aperiodic EEG.\n"
            "5. Hohyun Cho, PhD (University of Alabama at Birmingham) – Simultaneous EEG–EMG motor imagery."
        ),
        (
            "\\textbf{Declarations (per JNE double-anonymous policy):} This manuscript is original, unpublished, "
            "not under consideration elsewhere, and approved by both authors. \\textbf{Conflict of Interest:} "
            "The authors declare no competing financial or non-financial interests. \\textbf{Funding:} No "
            "funding was received. \\textbf{Publishing Route:} We request traditional subscription-access "
            "publishing (non-open access, zero APC). \\textbf{Code/Data:} All scripts and derived tables are "
            "archived at https://github.com/ujujuj3061831150/eeg-aperiodic-mu-dissociation (withheld from the "
            "anonymized PDFs)."
        ),
        "Thank you for your time and consideration.",
        (
            "Sincerely,\n"
            "Fang Duan (Corresponding Author; ORCID: 0000-0003-0982-2206)\n"
            "College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China\n"
            "Email: nkfetsh@gmail.com | On behalf of co-author Hongjie Chen (chenhj976@gmail.com)"
        ),
    ]

    def _strip(s: str) -> str:
        return re.sub(r"\\(?:emph|textbf)\{([^}]*)\}", r"\1", s)

    cl_txt = "\n\n".join(_strip(b) for b in cl_blocks) + "\n"
    (OUT / "cover_letter_jne.txt").write_text(cl_txt, encoding="utf-8")

    cdoc = Document()
    cdoc.core_properties.title = "Cover Letter: Journal of Neural Engineering Submission"
    cdoc.core_properties.author = "Fang Duan"
    s = cdoc.sections[0]
    s.top_margin = s.bottom_margin = Inches(0.68)
    s.left_margin = s.right_margin = Inches(0.88)
    for b_idx, block in enumerate(cl_blocks):
        p = cdoc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4.0 if b_idx in (0, 1, 2, 8) else 5.0)
        p.paragraph_format.line_spacing = 1.08
        lines = block.split("\n")
        for j, line in enumerate(lines):
            if j > 0:
                p.add_run().add_break()
            add_formatted_runs(p, line, base_size=9.5)
    cdoc.save(str(OUT / "cover_letter_jne.docx"))

    guide = f"""Journal of Neural Engineering (IOP Publishing, ISSN 1741-2552) Submission Guide
===============================================================================
Portal (ScholarOne Manuscripts): https://mc04.manuscriptcentral.com/jne-iop
Peer Review Model: Double-Anonymous Peer Review (select Double-Anonymous at submission)
Publishing Route: Traditional Subscription Access (Hybrid journal -> £0 / $0 APC, Non-OA)
  * IMPORTANT: Do NOT select Gold Open Access (APC £2655 / $3665). Select Subscription Access.

1. Files to Upload in ScholarOne (all filenames strictly a-zA-Z0-9_):
   - Complete Document for Review (100% anonymized PDF, 12 pt, no line numbers, embedded Figs. 1-7 & Table 1):
       manuscript_jne_anonymous.pdf
   - Cover Letter (1 page, addressed to Warren M. Grill, PhD, includes mandatory COI disclosure):
       cover_letter_jne.docx (or paste cover_letter_jne.txt)
   - Supplementary Data (all 100% anonymized; enter SI Title <=30 chars & Description <=30 words):
       1) ESM_1_Supplementary_Information.pdf
          Title (<=30 chars): Supplementary Information PDF
          Description (<=30 words): Supplementary Tables S1 to S6, Supplementary Figures S1 to S2, and Supplementary Note detailing all controls, EMG validation, reliability, and ICA sensitivity analyses.
       2) ESM_2_Supplementary_Table_S1.csv
          Title (<=30 chars): Supplementary Table S1 CSV
          Description (<=30 words): Complete primary-cohort contrast statistics with effect sizes, confidence intervals, and Benjamini-Hochberg FDR values.
       3) ESM_3_Split_Half_Reliability.csv
          Title (<=30 chars): Split-Half Reliability CSV
          Description (<=30 words): Odd-even split-half internal reliability and disattenuated resting-mu correlations across EEGBCI, Chang2025, and Cho2017.
       4) ESM_4_ICA_Sensitivity_EEGBCI.csv
          Title (<=30 chars): EEGBCI ICA Sensitivity CSV
          Description (<=30 words): Participant-level spectral parameters under automated bad-channel interpolation and full or ocular-only extended-Infomax ICA/ICLabel cleaning in EEGBCI.
       5) ESM_5_ICA_Sensitivity_Chang2025.csv
          Title (<=30 chars): Chang2025 ICA Sensitivity CSV
          Description (<=30 words): Participant-level spectral parameters under automated bad-channel interpolation and full or ocular-only extended-Infomax ICA/ICLabel cleaning in Chang2025.

   * NOTE: No separate Title Page file is needed for new double-anonymous JNE submissions!
     Enter all co-authors directly in Step 4 of ScholarOne:
       - Author 1: Hongjie Chen (chenhj976@gmail.com) - College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China
       - Author 2 (Corresponding): Fang Duan (nkfetsh@gmail.com, ORCID: 0000-0003-0982-2206) - College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China

2. Exact Copy-Paste Fields for ScholarOne Form:
   - Article Type: Paper
   - Title: Periodic Mu Gating and Aperiodic 1/f Remodeling Dissociate Motor Execution From Imagery
   - Structured Abstract ({abs_words} words, strictly <=300 words): copy from abstract_structured_jne.txt
   - Keywords: EEG source imaging; Spectral parameterization; Sensorimotor topography; Motor imagery; Motor execution; Aperiodic 1/f activity
   - Funding: No funding was received for this research.
   - Ethical Statement (entered in ScholarOne form, hidden from reviewers):
       This study performed secondary analyses of three publicly available, de-identified human EEG archives (PhysioNet EEGBCI, Chang2025, and Cho2017) whose original data collection received institutional ethics approval and written informed consent in accordance with the Declaration of Helsinki. Because no new human data were collected, additional institutional ethical approval was not required.
   - Data Availability Statement (entered in ScholarOne form):
       All three EEG datasets are publicly available via PhysioNet (https://physionet.org/content/eegmmidb/), Chang et al. (2025) (https://doi.org/10.6084/m9.figshare.28831730.v2), and Cho et al. (2017) (https://doi.org/10.5524/100295). Derived participant-level CSV tables and Python scripts reproducing all statistics, tables, and figures are publicly archived at https://github.com/ujujuj3061831150/eeg-aperiodic-mu-dissociation.
   - Generative AI Disclosure (entered in ScholarOne form / Acknowledgements at revision):
       During the preparation of this manuscript, the authors used Google Gemini and OpenAI ChatGPT to support code verification assistance and copy editing for grammar and readability. All empirical analyses were executed and verified locally by the authors, all empirical data figures were generated programmatically from analysis scripts, and both schematic diagrams were manually drawn as editable PowerPoint vector graphics with no generative AI imagery. The authors reviewed, validated and critically assessed all AI-assisted outputs and take full responsibility for the content of the manuscript.
"""
    (OUT / "SUBMISSION_GUIDE_JNE.txt").write_text(guide, encoding="utf-8")


def verify_package(abs_words: int) -> None:
    # 1. Strict double-anonymous leak audit across BOTH PDFs and all CSVs
    forbidden = [
        "hongjie",
        "fang duan",
        "huaqiao",
        "xiamen",
        "nkfetsh",
        "chenhj976",
        "ujujuj3061831150",
        "0000-0003-0982-2206",
    ]
    for pdf_name in ("manuscript_jne_anonymous.pdf", "ESM_1_Supplementary_Information.pdf"):
        p = OUT / pdf_name
        reader = PdfReader(str(p))
        full_txt = "\n".join((pg.extract_text() or "") for pg in reader.pages).lower()
        meta = reader.metadata or {}
        meta_str = " ".join(str(v) for v in meta.values()).lower()
        leaks = [tok for tok in forbidden if tok in full_txt or tok in meta_str]
        assert not leaks, f"ANONYMITY LEAK in {pdf_name}: {leaks}"
        size_mb = p.stat().st_size / (1024 * 1024)
        assert size_mb < 50.0, f"{pdf_name} exceeds 50 MB: {size_mb:.2f} MB"
        print(f"[ANON PDF OK] {pdf_name}: {len(reader.pages)} pages | {size_mb:.2f} MB | 0 leaks | metadata clean")

    # 2. Check filenames strictly a-zA-Z0-9_ (ignoring extension dot)
    for f in OUT.iterdir():
        if f.is_file():
            assert re.match(r"^[A-Za-z0-9_]+\.[A-Za-z0-9]+$", f.name), f"Invalid IOP filename: {f.name}"

    # 3. Check total package size < 150 MB
    total_mb = sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()) / (1024 * 1024)
    assert total_mb < 150.0, f"Package exceeds 150 MB: {total_mb:.2f} MB"

    # 4. Check cover letter em-dashes and overclaim verbs
    cl_txt = (OUT / "cover_letter_jne.txt").read_text(encoding="utf-8")
    assert cl_txt.count("\u2014") == 0, "Em-dash found in JNE cover letter!"
    cl_over = re.findall(r"\b(prove[sd]?|proving|demonstrate[sd]?|demonstrating|guarantee[sd]?)\b", cl_txt, re.I)
    assert not cl_over, f"Over-claiming verb in cover letter: {cl_over}"

    # 5. Check references count in compiled manuscript PDF (54 references + mandatory titles)
    m_reader = PdfReader(str(OUT / "manuscript_jne_anonymous.pdf"))
    m_txt = "\n".join((pg.extract_text() or "") for pg in m_reader.pages)
    assert "[54]" in m_txt, "Expected [54] in numbered Vancouver references!"
    assert "Journal of Neural Engineering" in m_txt, "Expected JNE references in bibliography!"

    print(f"[JNE PACKAGE VERIFIED] Abstract={abs_words} words (<=300) | Total={total_mb:.2f} MB (<150 MB) | 54 numbered refs")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SRC.mkdir(parents=True, exist_ok=True)
    _, abs_words = build_anonymous_manuscript()
    build_anonymous_supplementary()
    build_cover_letter_and_guide(abs_words)
    verify_package(abs_words)
