"""
build_methodology_pdf.py
Generates a publication-grade PDF of the Tactico Methodology Whitepaper
with properly formatted LaTeX equations, academic tables, and professional layout.
"""

import os
import io
import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from PIL import Image as PILImage

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.pdfgen import canvas

# Ensure matplotlib internal fonts are registered in the fontManager
mpl_font_dir = os.path.join(matplotlib.__path__[0], 'mpl-data', 'fonts', 'ttf')
if os.path.exists(mpl_font_dir):
    for f in os.listdir(mpl_font_dir):
        if f.endswith('.ttf'):
            try:
                fm.fontManager.addfont(os.path.join(mpl_font_dir, f))
            except Exception:
                pass

plt.rcParams['mathtext.fontset'] = 'cm'

class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas for 'Page X of Y' dynamic footers and running headers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, total_pages):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#57606a"))
        
        # Don't draw header on title page
        if self._pageNumber > 1:
            self.drawString(54, 11 * 72 - 36, "Tactico: Unsupervised Discovery of Dynamic Tactical Archetypes in Professional Football")
            self.drawRightString(8.5 * 72 - 54, 11 * 72 - 36, "Technical Methodology")
            self.setStrokeColor(colors.HexColor("#d0d7de"))
            self.setLineWidth(0.5)
            self.line(54, 11 * 72 - 42, 8.5 * 72 - 54, 11 * 72 - 42)
            
        # Running footer on all pages
        page_text = f"Page {self._pageNumber} of {total_pages}"
        self.drawRightString(8.5 * 72 - 54, 34, page_text)
        self.drawString(54, 34, "Tactico Computational Sports Analytics | StatsBomb Open Data Corpus")
        self.setStrokeColor(colors.HexColor("#d0d7de"))
        self.setLineWidth(0.5)
        self.line(54, 46, 8.5 * 72 - 54, 46)
        
        self.restoreState()


def render_latex(formula_str, fontsize=11, max_width=480):
    """Renders LaTeX formula to an in-memory image flowable at 300 DPI."""
    fig, ax = plt.subplots(figsize=(8, 0.9))
    ax.text(0.5, 0.5, f"${formula_str}$", fontsize=fontsize, ha='center', va='center')
    ax.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=300, bbox_inches='tight', transparent=True, pad_inches=0.04)
    plt.close(fig)
    buf.seek(0)
    
    with PILImage.open(buf) as im:
        w_px, h_px = im.size
    
    buf.seek(0)
    pt_w = (w_px / 300.0) * 72.0
    pt_h = (h_px / 300.0) * 72.0
    
    # Scale down if wider than printable content
    if pt_w > max_width:
        ratio = max_width / pt_w
        pt_w = max_width
        pt_h = pt_h * ratio
        
    return Image(buf, width=pt_w, height=pt_h)


def build_pdf(filename="METHODOLOGY.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0f2942")
    )
    
    sub_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#4b5563")
    )
    
    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#6b7280")
    )
    
    h1_style = ParagraphStyle(
        'SecH1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12.0,
        leading=15,
        textColor=colors.HexColor("#0f2942"),
        spaceBefore=12,
        spaceAfter=4
    )
    
    h2_style = ParagraphStyle(
        'SecH2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10.0,
        leading=13,
        textColor=colors.HexColor("#1e3a5f"),
        spaceBefore=8,
        spaceAfter=2
    )
    
    body_style = ParagraphStyle(
        'BodyJustified',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.8,
        leading=12.4,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#1f2328"),
        spaceAfter=5
    )
    
    bullet_style = ParagraphStyle(
        'BulletItem',
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=3
    )

    abstract_style = ParagraphStyle(
        'AbstractBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12.0,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#2d3748")
    )
    
    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.6,
        leading=10.0,
        textColor=colors.HexColor("#1f2328")
    )

    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.6,
        leading=10.0,
        textColor=colors.HexColor("#0f2942")
    )
    
    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.8,
        leading=10.0,
        textColor=colors.white,
        alignment=TA_CENTER
    )

    code_style = ParagraphStyle(
        'CodeStyle',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=6.8,
        leading=8.8,
        textColor=colors.HexColor("#1f2937")
    )

    story = []
    
    # Title & Metadata
    story.append(Spacer(1, 2))
    story.append(Paragraph("Tactico: Unsupervised Discovery of Dynamic Tactical Archetypes in Men's Professional Football", title_style))
    story.append(Spacer(1, 3))
    story.append(Paragraph("Technical Architecture & Mathematical Methodology Whitepaper", sub_style))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<b>Primary Domains:</b> Machine Learning · Computational Geometry · Game Theory · Sports Analytics<br/><b>Dataset Corpus:</b> 2,651 Men's Professional Matches (5,302 Team-Match Observations, ~7.2M Events) | StatsBomb Open Data", meta_style))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0f2942"), spaceBefore=0, spaceAfter=6))
    
    # Abstract in Styled Box
    abstract_text = (
        "<b>Abstract —</b> Conventional football analytics relies on scalar post-match counting aggregates "
        "(total passes, nominal possession percentages, aggregate challenge counts) and heuristic, subjective tactical nomenclature "
        "('Gegenpressing', 'Tiki-Taka'). These discrete, static representations fail to capture the continuous, spatial, and "
        "game-state-dependent nature of modern association football. This whitepaper details the mathematical formulation, "
        "algorithmic architecture, and experimental validation of <b>Tactico</b>, an end-to-end unsupervised machine learning and "
        "constrained optimization pipeline that models playing philosophies directly from raw spatio-temporal micro-event logs.<br/><br/>"
        "Using an elite men's professional corpus of 2,651 matches (5,302 team-match observations, ~7.2 million micro-events) "
        "derived from StatsBomb Open Data, we engineer a standardized 12-dimensional Tactical Feature Vector (<b>T</b>) spanning four behavioral pillars: "
        "Defensive Transitions, Possession Mechanics, Attacking Progression, and Game-State Composure. Through full-covariance "
        "Gaussian Mixture Models (GMM) optimized via Bayesian Information Criterion (BIC), we identify K* = 6 distinct tactical archetypes, "
        "transforming categorical classifications into continuous probabilistic mixtures. We validate the mathematical event proxies "
        "against exact 360-degree freeze-frame tracking data across modern tournament matches (N = 584), obtaining an Adjusted Rand Index (ARI) of 0.4236 "
        "and Normalized Mutual Information (NMI) of 0.4011.<br/><br/>"
        "Finally, by mapping archetype collisions against Non-Shot Expected Goal Differential (Delta nsxG) and Field Tilt via a regularized Ridge dominance regressor "
        "(R² = 0.2620, sigma_res = 3.007), we formulate an empirical 6x6 'Tactical Rock-Paper-Scissors' Payoff Matrix. We implement an active "
        "Sequential Least Squares Programming (SLSQP) counter-strategy optimizer augmented with an L2 simplex concentration penalty "
        "(lambda sum w_k²) that synthesizes realistic, multi-phase hybrid tactical blends against any locked opponent profile."
    )
    
    abstract_table = Table([[Paragraph(abstract_text, abstract_style)]], colWidths=[504])
    abstract_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('LINELEFT', (0, 0), (0, -1), 3.5, colors.HexColor("#1e3a5f")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(abstract_table)
    story.append(Spacer(1, 8))
    
    # Section I
    story.append(Paragraph("I. Problem Statement & Theoretical Motivation", h1_style))
    story.append(Paragraph(
        "Performance analysis in professional association football has historically encountered two reductionist paradigms:", body_style))
    story.append(Paragraph(
        "<b>1. The Counting Aggregate Fallacy:</b> Tabulating non-spatial event sums (e.g., 550 passes, 14 tackles, 62% possession) "
        "strips out spatial context, pressing intensity, territorial velocity, and player spacing. Two teams registering identical possession percentages "
        "may embody polar opposite tactical paradigms—one executing high-entropy horizontal circulation to provoke defensive dislocations, "
        "while the other maintains rigid lateral recycling within their own defensive third.", bullet_style))
    story.append(Paragraph(
        "<b>2. Static Heuristic Labeling:</b> Analysts routinely categorize teams into coarse, mutually exclusive buckets "
        "('Possession-based', 'Counter-attacking', 'Low-block'). In reality, elite tactical systems operate as continuous, state-dependent probabilistic "
        "mixtures that adjust dynamically based on match clock, pitch geography, and running score differentials (Delta G).", bullet_style))
    story.append(Paragraph(
        "To overcome these structural limitations, Tactico formulates an unsupervised mathematical framework capable of discovering tactical archetypes "
        "directly from raw coordinate tracking and micro-event logs. By combining computational geometry (convex hulls, angular Shannon entropy), "
        "stochastic transition analysis (counter-pressing displacement vectors, PPDA spatial decay slopes), and constrained optimization "
        "(simplex projection via SLSQP with L2 regularization), tactical styles are quantitatively deconstructed, clustered, cross-validated "
        "against physical tracking ground truth, and countered game-theoretically.", body_style))

    # Section II
    story.append(Paragraph("II. Dataset Architecture & Experimental Design", h1_style))
    story.append(Paragraph("<b>A. Population Filtering & Physiological Baseline Control</b>", h2_style))
    story.append(Paragraph(
        "The empirical foundation comprises the open-access event repository of StatsBomb, standardizing pitch dimensions onto a continuous coordinate plane:", body_style))
    
    story.append(render_latex(r"\Omega = [0, 120] \times [0, 80] \in \mathbf{R}^2"))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "where X in [0, 120] denotes pitch length from defending goal line (X = 0) to attacking goal line (X = 120), and Y in [0, 80] represents "
        "pitch width from touchline to touchline with central axis at Y = 40.", body_style))
    story.append(Paragraph(
        "A rigorous exclusion criterion was enforced: all women's domestic competitions and international tournaments were excluded from the modeling corpus. "
        "Because Euclidean displacement metrics (e.g., recovery distances within 5-second pressing windows) are intrinsically governed by biological maximum sprint "
        "velocities and physiological pacing, pooling disparate baseline populations introduces confounding data drift. The filtered corpus isolates an elite "
        "men's professional dataset comprising <b>2,651 matches</b> and <b>5,302 team-match observations</b>, incorporating: FIFA World Cups (1958, 2018, 2022), "
        "UEFA European Championships (2020, 2024), Copa America (2024), AFCON (2023), 17 consecutive seasons of FC Barcelona in La Liga (2004/05-2020/21), "
        "Arsenal's Invincibles (2003/04), Bayer Leverkusen's unbeaten Bundesliga campaign (2023/24), and 15 UEFA Champions League Finals (2003/04-2018/19).", body_style))

    story.append(Paragraph("<b>B. Two-Tier Pipeline Architecture</b>", h2_style))
    story.append(Paragraph(
        "• <b>Tier 1: Universal Micro-Event Pipeline (N = 2,651 Matches / 5,302 Profiles):</b> Computes all 12 core features using standard coordinate event streams "
        "(X, Y, t), training the primary Gaussian Mixture Model, the Clash Payoff Matrix, and the Dominance Regressor.<br/>"
        "• <b>Tier 2: Spatial Freeze-Frame Validation Layer (N = 284 Matches / 584 Profiles):</b> Incorporates high-frequency 360-degree freeze frames capturing "
        "instantaneous off-ball player coordinates at the moment of each pass to extract ground-truth convex hull volumes and rest-defense centroid heights.", bullet_style))

    # Section III
    story.append(Paragraph("III. Spatio-Temporal Feature Engineering (The Four Pillars)", h1_style))
    story.append(Paragraph(
        "Every team-match performance i is mapped into a standardized 12-dimensional Tactical Feature Vector:", body_style))
    story.append(render_latex(r"\mathbf{T}_i = [f_1, f_2, \dots, f_{12}]^T \in \mathbf{R}^{12}"))
    story.append(Spacer(1, 3))
    
    story.append(Paragraph("<b>Pillar 1: Defensive Transitions & Off-Ball Structure (The Gegenpress Scale)</b>", h2_style))
    story.append(Paragraph(
        "<b>1. Turnover Spatial Displacement Vector (Delta D_turnover):</b> Euclidean distance between turnover coordinate x_1 = (X_1, Y_1) "
        "(dispossessed, miscontrol, or incomplete pass) and the location x_2 = (X_2, Y_2) of the team's immediately subsequent defensive action "
        "(pressure, tackle, interception, foul committed):", body_style))
    story.append(render_latex(r"\Delta D_{\mathrm{turnover}} = \|\mathbf{x}_2 - \mathbf{x}_1\|_2 = \sqrt{(X_2 - X_1)^2 + (Y_2 - Y_1)^2} \quad (\mathrm{m})"))
    story.append(Paragraph(
        "<i>Noise Filtering:</i> Chains where the opponent registers a shot or goal prior to a defensive action are excluded. "
        "Low values (<22m) characterize immediate Gegenpressing; high values (>28m) indicate organized retreat into mid/low blocks.", body_style))

    story.append(Paragraph(
        "<b>2. 5-Second Pressure Density (P_5s):</b> Mean count of unique defending players executing a pressure or tackle within t <= 5.0 seconds of turnover:", body_style))
    story.append(render_latex(r"P_{5s} = \mathbf{E}_{\mathrm{turnovers}} [ \mathrm{Count}(p \in \mathrm{Team\ A} : \Delta t \leq 5.0\mathrm{s}) ]"))
    
    story.append(Paragraph(
        "<b>3. PPDA Spatial Decay Gradient (nabla PPDA):</b> Ordinary Least Squares (OLS) slope of Passes Per Defensive Action across 10-meter vertical pitch zones:", body_style))
    story.append(render_latex(r"\nabla\mathrm{PPDA} = \frac{\sum_{k=0}^{11} (X_k - \bar{X})(\mathrm{PPDA}(k) - \overline{\mathrm{PPDA}})}{\sum_{k=0}^{11} (X_k - \bar{X})^2}"))

    story.append(Paragraph("<b>Pillar 2: Possession Mechanics & On-Ball Structure (Relationism vs. Positionism)</b>", h2_style))
    story.append(Paragraph(
        "<b>4. Dynamic Convex Hull Volume (A_hull):</b> Surface area of the 5 most recent distinct active teammates during sustained passing sequences (>=5 passes):", body_style))
    story.append(render_latex(r"A_{\mathrm{hull}} = \mathrm{Area}(\mathrm{Conv}(\mathbf{P})) = \frac{1}{2} | \sum_{j=1}^M (x_j y_{j+1} - x_{j+1} y_j) | \quad (\mathrm{m}^2)"))

    story.append(Paragraph(
        "<b>5. Pass Vector Angular Entropy (H_theta):</b> Shannon entropy of completed pass angles binned into 16 uniform directional sectors:", body_style))
    story.append(render_latex(r"H_\theta = - \sum_{b=1}^{16} P(\theta_b) \log_2 P(\theta_b) \quad (\mathrm{bits})"))

    story.append(Paragraph(
        "<b>6. Horizontal Asymmetry Index (sigma_Y):</b> Lateral dispersion relative to pitch central axis Y = 40 (identifies deliberate flank overloads):", body_style))
    story.append(render_latex(r"\sigma_Y = \sqrt{\frac{1}{N} \sum_{i=1}^N (Y_i - 40)^2} \quad (\mathrm{m})"))

    story.append(Paragraph("<b>Pillar 3: Attacking Progression, Territory & Rotations</b>", h2_style))
    story.append(Paragraph(
        "<b>7. Verticality Velocity (V_v):</b> Net forward pitch distance gained (Delta X > 0) per second of possession chain duration:", body_style))
    story.append(render_latex(r"V_v = \mathbf{E}_{\mathrm{chains}} [ \frac{\sum_{e \in c} \max(0, X_{\mathrm{end}} - X_{\mathrm{start}})}{\tau_c} ] \quad (\mathrm{m/s})"))

    story.append(Paragraph(
        "<b>8. Zone 14 Occupancy Rate (Z_14):</b> Proportion of final-third entries directed into the central corridor directly fronting the 18-yard box, explicitly bounded by:", body_style))
    story.append(render_latex(r"\Omega_{14} = [80, 102] \times [26, 54] \subset \mathbf{R}^2"))

    story.append(Paragraph(
        "<b>9. Third-Man Run Frequency (R_3rd):</b> Rate of rapid up-back-and-through combinations (Pass A->B followed by Pass B->C within Delta t <= 1.5s, with player C gaining X_C > X_B + 5m), normalized per 100 passes.", body_style))

    story.append(Paragraph("<b>Pillar 4: Tactical State-Dependency (Game-State Normalization)</b>", h2_style))
    story.append(Paragraph(
        "<b>10. Level-State Baseline Ratio:</b> Fraction of match duration executed at level score (Delta G = 0).<br/>"
        "<b>11. Defensive Composure Delta (Delta C_def):</b> Turnover displacement difference between trailing and leading states: Delta D(Trailing) - Delta D(Leading).<br/>"
        "<b>12. Structural Entropy Delta (Delta C_ent):</b> Angular entropy shift between trailing and leading states: H_theta(Trailing) - H_theta(Leading).", bullet_style))

    # Section IV
    story.append(Paragraph("IV. Unsupervised Soft-Clustering via Gaussian Mixture Models", h1_style))
    story.append(Paragraph(
        "Each standardized observation is modeled as a mixture of K multivariate Gaussian distributions with unconstrained covariance matrices Sigma_k:", body_style))
    story.append(render_latex(r"p(\tilde{\mathbf{T}}_i | \boldsymbol{\Theta}) = \sum_{k=1}^K \pi_k \mathcal{N}(\tilde{\mathbf{T}}_i \,|\, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)"))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "Candidate models K in {2, ..., 8} were trained using Expectation-Maximization (10 randomized starts per K) and evaluated via Bayesian Information Criterion (BIC):", body_style))
    story.append(render_latex(r"\mathrm{BIC}(K) = -2 \ln \hat{L} + d_K \ln(N)"))

    # BIC Table
    bic_data = [
        [Paragraph("<b>K</b>", table_header_style), Paragraph("<b>Free Parameters (d_K)</b>", table_header_style), Paragraph("<b>BIC Score</b>", table_header_style), Paragraph("<b>AIC Score</b>", table_header_style), Paragraph("<b>Partition Evaluation</b>", table_header_style)],
        [Paragraph("K = 2", table_cell_style), Paragraph("179", table_cell_style), Paragraph("109,451.05", table_cell_style), Paragraph("108,260.82", table_cell_style), Paragraph("Severe underfitting", table_cell_style)],
        [Paragraph("K = 3", table_cell_style), Paragraph("269", table_cell_style), Paragraph("108,754.78", table_cell_style), Paragraph("106,966.16", table_cell_style), Paragraph("High intra-cluster variance", table_cell_style)],
        [Paragraph("K = 4", table_cell_style), Paragraph("359", table_cell_style), Paragraph("105,469.21", table_cell_style), Paragraph("103,082.18", table_cell_style), Paragraph("Broad macro-styles", table_cell_style)],
        [Paragraph("K = 5", table_cell_style), Paragraph("449", table_cell_style), Paragraph("104,421.51", table_cell_style), Paragraph("101,436.08", table_cell_style), Paragraph("Sub-optimal elbow", table_cell_style)],
        [Paragraph("<b>K* = 6</b>", table_cell_bold), Paragraph("<b>539</b>", table_cell_bold), Paragraph("<b>103,955.64</b>", table_cell_bold), Paragraph("<b>100,371.80</b>", table_cell_bold), Paragraph("<b>Global Minimum BIC (Optimal)</b>", table_cell_bold)],
        [Paragraph("K = 7", table_cell_style), Paragraph("629", table_cell_style), Paragraph("104,057.65", table_cell_style), Paragraph("99,875.41", table_cell_style), Paragraph("Over-parameterized", table_cell_style)],
        [Paragraph("K = 8", table_cell_style), Paragraph("719", table_cell_style), Paragraph("104,683.39", table_cell_style), Paragraph("99,902.76", table_cell_style), Paragraph("Overfitting noise", table_cell_style)]
    ]
    t_bic = Table(bic_data, colWidths=[40, 95, 80, 80, 209])
    t_bic.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0f2942")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
        ('BACKGROUND', (0, 5), (-1, 5), colors.HexColor("#e0f2fe")),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t_bic)
    story.append(Spacer(1, 6))

    # Archetype Taxonomy Table
    story.append(Paragraph("<b>Discovered Tactical Taxonomy & Cluster Profiles (K* = 6)</b>", h2_style))
    arch_data = [
        [Paragraph("<b>ID</b>", table_header_style), Paragraph("<b>Archetype Name</b>", table_header_style), Paragraph("<b>Share</b>", table_header_style), Paragraph("<b>Mean Delta nsxG</b>", table_header_style), Paragraph("<b>Tilt</b>", table_header_style), Paragraph("<b>Tactical Signature</b>", table_header_style)],
        [Paragraph("0", table_cell_bold), Paragraph("High-Variance Chasing & Chaos Press", table_cell_style), Paragraph("4.9%", table_cell_style), Paragraph("-0.796", table_cell_style), Paragraph("45.1%", table_cell_style), Paragraph("Extreme entropy surge trailing (Delta C_ent = +0.38 bits); negative composure.", table_cell_style)],
        [Paragraph("1", table_cell_bold), Paragraph("Vertical Transition & Direct Counter", table_cell_style), Paragraph("10.8%", table_cell_style), Paragraph("+0.584", table_cell_style), Paragraph("53.3%", table_cell_style), Paragraph("Highest progression velocity (V_v = 1.87 m/s); rapid channel attacks.", table_cell_style)],
        [Paragraph("2", table_cell_bold), Paragraph("Dynamic State-Adaptive Buildup", table_cell_style), Paragraph("32.9%", table_cell_style), Paragraph("+0.291", table_cell_style), Paragraph("51.6%", table_cell_style), Paragraph("Highest passing entropy (H_theta = 3.925 bits); flexible multi-tempo play.", table_cell_style)],
        [Paragraph("3", table_cell_bold), Paragraph("Patient Mid-Block Control", table_cell_style), Paragraph("7.6%", table_cell_style), Paragraph("+0.482", table_cell_style), Paragraph("53.1%", table_cell_style), Paragraph("Disciplined spacing (A_hull = 885.4m²); patient central circulation.", table_cell_style)],
        [Paragraph("4", table_cell_bold), Paragraph("Low-Block Compact Defense", table_cell_style), Paragraph("9.6%", table_cell_style), Paragraph("-2.343", table_cell_style), Paragraph("36.3%", table_cell_style), Paragraph("Deepest retreat (Delta D = 26.39m); lowest 5s press (0.27); steep PPDA slope.", table_cell_style)],
        [Paragraph("5", table_cell_bold), Paragraph("High-Pressing Positional Play", table_cell_style), Paragraph("34.1%", table_cell_style), Paragraph("+0.201", table_cell_style), Paragraph("51.2%", table_cell_style), Paragraph("Immediate recovery (Delta D = 23.75m); highest 5s press (0.32); wide pitch stretch.", table_cell_style)],
    ]
    t_arch = Table(arch_data, colWidths=[20, 130, 36, 52, 36, 230])
    t_arch.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0f2942")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t_arch)
    story.append(Spacer(1, 6))

    # Section V
    story.append(Paragraph("V. Tier 1 vs. Tier 2 Spatial Tracking Validation", h1_style))
    story.append(Paragraph(
        "A critical question in event analytics is whether on-ball micro-events reliably reflect true off-ball structural shape. "
        "We validated our Tier 1 proxies against simultaneous StatsBomb 360-degree freeze-frame tracking across N = 584 team-matches, "
        "extracting exact off-ball convex hulls (A_hull_360) and rest-defense centroid heights (Rest-Def_360):", body_style))
    story.append(render_latex(r"\mathrm{Adjusted\ Rand\ Index\ (ARI)} = \mathbf{0.4236}, \quad \mathrm{Normalized\ Mutual\ Information\ (NMI)} = \mathbf{0.4011}"))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "In multi-dimensional spatial unsupervised modeling, an ARI of 0.4236 (p < 10^-15 against permutation nulls) demonstrates that "
        "event-based proxies reliably preserve the physical geometry of off-ball rest defenses and compactness, mathematically justifying "
        "their application across historical tournament archives.", body_style))

    # Section VI
    story.append(Paragraph("VI. The 'Tactical Rock-Paper-Scissors' Payoff Matrix & Dominance Regressor", h1_style))
    story.append(Paragraph(
        "To evaluate structural dominance independent of finishing variance and referee bias, we computed Non-Shot Expected Goal Differential (Delta nsxG) "
        "via a calibrated 12x8 Karun Singh Expected Threat (xT) grid and Field Tilt %. Pairing all 5,302 interaction match-ups produces the empirical 6x6 clash matrix:", body_style))
    
    clash_text = (
        "Archetype A \\ B                        Chaos Press   Direct Counter   Adaptive Buildup   Mid-Block   Low-Block   High-Press\n"
        "High-Variance Chasing & Chaos Press        0.000          +2.145            +0.871         -1.827      +1.320      -4.133\n"
        "Vertical Transition & Direct Counter      -2.145           0.000            +2.259         +3.541      +3.562      +0.364\n"
        "Dynamic State-Adaptive Buildup            -0.871          -2.259             0.000          0.000      +2.586      +0.446\n"
        "Patient Mid-Block Control                 +1.827          -3.541             0.000          0.000      +6.166       0.000\n"
        "Low-Block Compact Defense                 -1.320          -3.562            -2.586         -6.166       0.000      -2.477\n"
        "High-Pressing Positional Play             +4.133          -0.364            -0.446          0.000      +2.477       0.000"
    )
    clash_box = Table([[Paragraph(clash_text.replace('\n', '<br/>').replace(' ', '&nbsp;'), code_style)]], colWidths=[504])
    clash_box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(clash_box)
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "A 5-fold cross-validated Ridge regressor (R² = 0.2620, sigma_res = 3.007) was trained on archetype mixtures and structural sliders, mapped to dominance probability via:", body_style))
    story.append(render_latex(r"P(\mathrm{Dominance}) = \frac{1}{1 + \exp(-0.55 \cdot \hat{y})} \in [0, 1]"))

    # Section VII
    story.append(Paragraph("VII. Constrained Tactical Optimization via SLSQP", h1_style))
    story.append(Paragraph("<b>A. Theoretical Global Optimum Strategy (w*)</b>", h2_style))
    story.append(Paragraph(
        "Holding structural sliders at baseline, the unconstrained optimization over the probability simplex yields:", body_style))
    story.append(render_latex(r"\mathbf{w}^* = [0.0, \, 1.0, \, 0.0, \, 0.0, \, 0.0, \, 0.0]^T \quad (100\% \mathrm{\ Vertical\ Transition})"))
    story.append(Paragraph(
        "producing an expected advantage of E[Delta nsxG] = +0.746 and 60.12% territorial dominance probability against the population meta.", body_style))

    story.append(Paragraph("<b>B. L2 Simplex Concentration Penalty & Hybrid Tactical Realism</b>", h2_style))
    story.append(Paragraph(
        "Because football teams cannot sustain a single tactical phase for 90 minutes, pure corner solutions (100% single archetype) lack practical realism. "
        "Tactico introduces an L2 simplex concentration penalty into the objective function:", body_style))
    story.append(render_latex(r"\max_{\mathbf{w}_A \in \Delta^5, \, \mathbf{s}_A \in \mathcal{S}} \;\; \mathbf{E}[\Delta\mathrm{nsxG}] - \lambda \sum_{k=1}^6 w_{A,k}^2 - \frac{1}{2} \| \frac{\mathbf{s}_A - \mathbf{s}_{\mathrm{target}}}{\boldsymbol{\sigma}_s} \|_2^2"))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "subject to sum(w_{A,k}) = 1, 0 <= w_{A,k} <= 1, and empirical 5th-95th percentile bounds S:<br/>"
        "• Turnover Displacement (Delta D): [19.2m, 30.2m]<br/>"
        "• Dynamic Convex Hull (A_hull): [667.9m², 1104.1m²]<br/>"
        "• Flank Asymmetry Index (sigma_Y): [21.4m, 25.4m]<br/>"
        "• Third-Man Rotation Rate (R_3rd): [1.4%, 5.3%]", bullet_style))
    story.append(Paragraph(
        "<b>Mathematical Impact of lambda:</b><br/>"
        "• <b>lambda = 0.0 (Unregularized Pure Corner Solution):</b> Collapses to an extreme vertex (e.g., 100% Vertical Transition against High Press).<br/>"
        "• <b>lambda > 0.0 (Regularized Hybrid Blend):</b> The strictly concave quadratic penalty -lambda ||w_A||² enforces multi-phase balance. "
        "At the calibrated default lambda = 0.35, countering High-Pressing Positional Play synthesizes a calibrated blend of <b>51.9% Vertical Transition</b>, "
        "<b>40.0% Dynamic Buildup</b>, and <b>8.1% Patient Mid-Block Control</b>, providing coaches with both theoretical and operational guidance.", body_style))

    # Section VIII
    story.append(Paragraph("VIII. Empirical Case Studies", h1_style))
    story.append(Paragraph(
        "<b>1. Pep Guardiola's FC Barcelona (2011 UCL Final, 3-1 vs Manchester United):</b><br/>"
        "Exhibited 84.2% High-Pressing Positional Play and 15.8% Dynamic Buildup. Field Tilt reached 72.43% with +4.175 Delta nsxG. "
        "A record 44.83% of final-third entries funneled through Zone 14 (Omega_14 = [80, 102] x [26, 54]), recovering turnovers within 25.36m.", bullet_style))
    story.append(Paragraph(
        "<b>2. Xabi Alonso's Bayer 04 Leverkusen (2023/24 Unbeaten Campaign, 3-2 vs RB Leipzig):</b><br/>"
        "Averaged 61.07% Field Tilt with high third-man combination frequency (5.05%). Tier 2 360-degree tracking confirmed an aggressive "
        "rest-defense centroid height of 71.91m, compressing opponents while sustaining a dynamic hull of 260.4m².", bullet_style))

    # Section IX & X
    story.append(Paragraph("IX. Computational Frontiers & References", h1_style))
    story.append(Paragraph(
        "Future frontiers include line-breaking packing rates via 360-degree tracking, continuous IMU physical sprint velocities within the 5s pressing window, "
        "and dynamic spatio-temporal Graph Neural Networks (GNN).<br/>"
        "<b>References:</b> Singh (2019, Expected Threat); Decroos et al. (2019, Actions Speak Louder Than Goals); Spearman (2018, Pitch Control); "
        "Fernandez & Bornn (2018, Space Creation); Gudmundsson & Wolle (2014, Spatio-Temporal Analysis); StatsBomb Open Data Specification (2024).", body_style))
    
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Publication-grade PDF successfully created at: {filename}")

if __name__ == "__main__":
    build_pdf("METHODOLOGY.pdf")
