"""Generate the Word report from the saved artifacts, so every number comes from the run.

    python -m basketiq.report
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402

from . import config as C  # noqa: E402

BLUE, AMBER, GREEN, GREY = "#2a6f97", "#e9a03b", "#5a9e6f", "#9aa5b1"
TITLE = ("BasketIQ: A Hybrid, Segment-Aware Product Recommendation System Using Association Rule "
         "Mining and Collaborative Filtering for Retail Cross-Selling")


# ------------------------------------------------------------------ analysis helpers
def bundle_scenarios(rules, products, summary, accept=0.05, min_conf=0.15, topn=8) -> pd.DataFrame:
    price = products.set_index("stock_code")["avg_price"]
    desc = products.set_index("stock_code")["description"]
    n_months = max(summary["n_months"], 1.0)
    r = rules[(rules["q_value"] < 0.05) & (rules["confidence"] >= min_conf) & (rules["antecedent_len"] == 1)].copy()
    r["per_month"] = r["n_antecedent"] / n_months
    r["uplift"] = r["per_month"] * (1 - r["confidence"]) * accept * r["consequent"].map(price)
    r = r.sort_values("uplift", ascending=False).head(topn)
    r["If customer buys"] = r["antecedents"].map(lambda a: desc.get(a, a).title())
    r["Recommend"] = r["consequent"].map(lambda c: desc.get(c, c).title())
    return r


def segment_overindex(seg_pop, customers, products, topn=3) -> dict:
    desc = products.set_index("stock_code")["description"]
    sizes = customers["segment"].value_counts()
    overall = seg_pop.mul(sizes.reindex(seg_pop.index), axis=0).sum() / sizes.sum()
    out = {}
    for seg in seg_pop.index:
        t = pd.DataFrame({"share": seg_pop.loc[seg], "overall": overall})
        t = t[t["share"] >= 0.05]
        t["idx"] = t["share"] / t["overall"]
        out[seg] = [(desc.get(i, i).title(), r.share, r.idx) for i, r in t.sort_values("idx", ascending=False).head(topn).iterrows()]
    return out


# ------------------------------------------------------------------ figures
def _style():
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold"})


def make_figures(M, rules, customers, diag, fig_dir: Path) -> dict[str, Path]:
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    f = {}
    eda = M["eda"]

    mon = pd.DataFrame(eda["monthly"])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.plot(mon["month"], mon["revenue"], color=BLUE, marker="o", ms=3)
    ax.set_title("Monthly revenue")
    ax.set_xticks(range(0, len(mon), max(len(mon) // 8, 1)))
    ax.set_xticklabels(mon["month"][::max(len(mon) // 8, 1)], rotation=45, ha="right")
    fig.tight_layout(); f["monthly"] = fig_dir / "monthly.png"; fig.savefig(f["monthly"]); plt.close(fig)

    bs = pd.Series(eda["basket_size_hist"]); bs.index = bs.index.astype(int)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.bar(bs.index, bs.values, color=BLUE)
    ax.set_title("Basket-size distribution (distinct products; 40 = 40+)"); ax.set_xlabel("Products per basket")
    fig.tight_layout(); f["basket"] = fig_dir / "basket.png"; fig.savefig(f["basket"]); plt.close(fig)

    s = rules.head(2000)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    sc = ax.scatter(s["support"], s["confidence"], c=np.log2(s["lift"]), s=10, cmap="viridis", alpha=0.7)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("log2(lift)")
    ax.set_xlabel("Support"); ax.set_ylabel("Confidence"); ax.set_title("Association rules: support vs confidence")
    fig.tight_layout(); f["rules"] = fig_dir / "rules.png"; fig.savefig(f["rules"]); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for seg, g in customers.groupby("segment"):
        g = g.sample(min(len(g), 1500), random_state=1)
        ax.scatter(g["pc1"], g["pc2"], s=7, alpha=0.6, label=f"{seg} ({len(customers[customers.segment == seg]):,})")
    ax.set_xlabel(f"PC1 ({M['segmentation']['pca_explained'][0]:.0%})")
    ax.set_ylabel(f"PC2 ({M['segmentation']['pca_explained'][1]:.0%})")
    ax.set_title("Customer segments in PCA space"); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); f["pca"] = fig_dir / "pca.png"; fig.savefig(f["pca"]); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.plot(diag["k"], diag["inertia"], color=BLUE, marker="o"); ax.set_xlabel("k"); ax.set_ylabel("Inertia", color=BLUE)
    ax2 = ax.twinx(); ax2.plot(diag["k"], diag["silhouette"], color=AMBER, marker="s")
    ax2.set_ylabel("Silhouette", color=AMBER); ax2.spines["top"].set_visible(False)
    ax.set_title("Choosing k: elbow and silhouette")
    fig.tight_layout(); f["k"] = fig_dir / "k.png"; fig.savefig(f["k"]); plt.close(fig)

    meth = M["evaluation"]["methods"]
    names = list(meth)
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(x - w / 2, [meth[n]["@5"]["hit_rate"] for n in names], w, color=GREY, label="HitRate@5")
    h10 = [meth[n]["@10"]["hit_rate"] for n in names]
    lo = [h - meth[n]["@10"]["ci_lo"] for h, n in zip(h10, names)]
    hi = [meth[n]["@10"]["ci_hi"] - h for h, n in zip(h10, names)]
    ax.bar(x + w / 2, h10, w, color=BLUE, label="HitRate@10", yerr=[lo, hi], capsize=3)
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=7)
    ax.set_ylabel("Hit rate"); ax.set_title("Held-out basket completion (test window)"); ax.legend(frameon=False)
    fig.tight_layout(); f["eval"] = fig_dir / "eval.png"; fig.savefig(f["eval"]); plt.close(fig)
    return f


# ------------------------------------------------------------------ docx helpers
def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _table(doc, df: pd.DataFrame, widths=None, font=8.5):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(c)); run.bold = True; run.font.size = Pt(font)
        run.font.color.rgb = RGBColor(255, 255, 255)
        _shade(cell, "2A6F97")
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v)); run.font.size = Pt(font)
    if widths:
        for row in t.rows:
            for i, wd in enumerate(widths):
                row.cells[i].width = Inches(wd)
    doc.add_paragraph()
    return t


def _fig(doc, path: Path, caption: str, width=6.0):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(caption); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        r.italic = True; r.font.size = Pt(8.5)


def _page_number_footer(doc):
    p = doc.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("BasketIQ  |  Page ")
    run.font.size = Pt(8)
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run(); r.font.size = Pt(8)
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag); r._r.append(el)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text; r._r.append(el)


# ------------------------------------------------------------------ main builder
def build_report(art_dir: Path = C.ART_DIR, out_dir: Path = C.REPORT_DIR) -> Path:
    art_dir, out_dir = Path(art_dir), Path(out_dir)
    M = json.loads((art_dir / "metrics.json").read_text())
    products = pd.read_parquet(art_dir / "products.parquet")
    rules = pd.read_parquet(art_dir / "rules.parquet")
    customers = pd.read_parquet(art_dir / "customers.parquet")
    prof = pd.read_parquet(art_dir / "segment_profile.parquet")
    diag = pd.read_parquet(art_dir / "segment_diagnostics.parquet")
    seg_pop = pd.read_parquet(art_dir / "segment_popularity.parquet").set_index("segment")
    figs = make_figures(M, rules, customers, diag, out_dir / "figures")

    meta, S, ev, sm, rm = M["meta"], M["eda"]["summary"], M["evaluation"], M["segmentation"], M["rule_mining"]
    synthetic = meta["data_source"] == "synthetic"
    meth = ev["methods"]
    pop_h10 = meth["Popularity (baseline)"]["@10"]["hit_rate"]
    hy = meth["Hybrid (tuned)"]
    seg_h10 = meth["Segment popularity"]["@10"]["hit_rate"]
    singles = ["Association rules", "Item-based CF", "Segment popularity"]
    best_single = max(singles, key=lambda n: meth[n]["@10"]["hit_rate"])
    bs_h10 = meth[best_single]["@10"]["hit_rate"]
    mc = ev["mcnemar_hybrid_vs_popularity"]
    data_name = "synthetic transaction data generated for development" if synthetic else \
        "the UCI Online Retail II dataset"

    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Inches(1); sec.top_margin = sec.bottom_margin = Inches(0.9)
    _page_number_footer(doc)

    def H(text, lvl=1): doc.add_heading(text, level=lvl)
    def P(text, bold=False, italic=False):
        p = doc.add_paragraph(); r = p.add_run(text); r.bold, r.italic = bold, italic; return p
    def B(text): doc.add_paragraph(text, style="List Bullet")

    # ---- title page
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("BUSINESS ANALYTICS  |  DIGITAL ASSESSMENT"); r.bold = True; r.font.size = Pt(11); r.font.color.rgb = RGBColor(0x2A, 0x6F, 0x97)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(TITLE); r.bold = True; r.font.size = Pt(22)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Recommendation System Project"); r.font.size = Pt(13)
    doc.add_paragraph()
    for line in ["Name: [your name]", "Register number: [your register number]", "Course / Slot: [course and slot]",
                 "Faculty: [faculty name]", f"Date: {date.today():%d %B %Y}"]:
        p = doc.add_paragraph(line); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if synthetic:
        doc.add_paragraph()
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run("DRAFT: every number in this report was computed on SYNTHETIC data. Re-run "
                      "`python -m basketiq.pipeline --source real --raw <file>` and the report regenerates "
                      "with real results.")
        r.bold = True; r.font.color.rgb = RGBColor(0xB0, 0x2A, 0x2A)
    doc.add_page_break()

    # ---- abstract
    H("Abstract")
    P(f"Retailers rarely know which products their customers buy together, so cross-sell prompts, bundles and "
      f"shelf placement are generic. BasketIQ is a hybrid recommender that, given a shopping cart, ranks "
      f"complementary products using association rules (support, confidence, lift), item-based collaborative "
      f"filtering, and customer segments built with RFM analysis and K-means. It was built and evaluated on "
      f"{data_name}: {S['invoices']:,} baskets, {S['customers']:,} customers and {S['products']:,} products "
      f"between {S['date_min']} and {S['date_max']}. Models were fitted on a training window and evaluated on "
      f"a later test window by hiding one product per basket and checking whether it is recovered in the top-K. "
      f"The tuned hybrid reached a HitRate@10 of {hy['@10']['hit_rate']:.1%} against {pop_h10:.1%} for a "
      f"popularity baseline. A full-stack web application (FastAPI backend, JavaScript frontend) exposes the cart recommender, rule explorer, "
      f"segments, evaluation and a cross-sell revenue scenario tool.")
    if synthetic:
        P("Note: because these figures come from synthetic data with deliberately planted product bundles, they "
          "demonstrate that the pipeline works and are NOT evidence about real shoppers.", italic=True)

    # ---- 1 intro
    H("1. Introduction and Problem Statement")
    P("Retail merchandisers and e-commerce managers must decide which products to bundle, which items to "
      "suggest at checkout, and which promotions to send to which customers. Without evidence about what is "
      "actually purchased together, these decisions rely on intuition and best-seller lists, which favour "
      "products customers would have bought anyway.")
    P("Problem statement: Given the items currently in a customer's cart (and, when known, the customer's "
      "segment), recommend a ranked list of complementary products that the customer is most likely to add, "
      "and explain why each is recommended.", bold=True)
    P("Intended users: retail merchandisers, e-commerce managers and CRM teams who need transparent, "
      "actionable recommendations rather than a black-box score.")

    # ---- 2 objectives
    H("2. Objectives and Scope")
    for t in ["Mine reliable, statistically tested product associations from historical baskets.",
              "Build item-based collaborative filtering and customer segments to complement the rules.",
              "Combine the signals into a hybrid recommender and tune its weights on held-out data.",
              "Evaluate honestly against a popularity baseline on a later time window.",
              "Translate associations into specific cross-sell recommendations with a transparent revenue scenario.",
              "Deliver a working, deployable web application."]:
        B(t)
    P("Scope: the system recommends products for baskets in an offline setting. It does not claim causal effects, "
      "and it does not model price, stock, margins or seasonality beyond what appears in the transactions.")

    # ---- 3 data
    H("3. Dataset and Preprocessing")
    if synthetic:
        P("Data source (development run): a synthetic generator that mimics the schema of the UCI Online Retail II "
          "dataset (invoices, stock codes, descriptions, quantities, dates, prices, customer ids, countries) and "
          "includes cancellations, fee rows, guest checkouts and duplicates. It plants themed product bundles and "
          "four customer types so the pipeline can be tested end to end.")
    else:
        P("Data source: UCI Machine Learning Repository, Online Retail II (D. Chen), containing all transactions "
          "of a UK-based online gift and homeware retailer, much of whose business is wholesale, between "
          "December 2009 and December 2011.")
    var = pd.DataFrame([
        ["Invoice", "Basket identifier; a leading 'C' marks a cancellation"],
        ["StockCode / Description", "Product identifier and name"],
        ["Quantity / Price", "Units purchased and unit price (GBP)"],
        ["InvoiceDate", "Timestamp of the invoice"],
        ["Customer ID", "Customer identifier (missing for guest checkouts)"],
        ["Country", "Customer country"]], columns=["Variable", "Meaning"])
    _table(doc, var, [1.8, 4.7])
    P("Cleaning steps and their effect on row counts:")
    log = pd.DataFrame(M["cleaning_log"])[["step", "rows_before", "rows_after", "removed"]]
    for c in ("rows_before", "rows_after", "removed"):
        log[c] = log[c].map(lambda v: f"{int(v):,}")
    _table(doc, log.rename(columns={"step": "Step", "rows_before": "Rows before", "rows_after": "Rows after",
                                    "removed": "Removed"}), [3.6, 1.0, 1.0, 0.9])
    P(f"Guest checkouts ({S['guest_invoice_share']:.1%} of baskets) are retained for rule mining because they are "
      "valid baskets, but excluded from customer-level methods (collaborative filtering and RFM). To keep the "
      f"model tractable and the rules statistically stable, recommendations are restricted to the top "
      f"{meta['n_items']:,} products by basket frequency. Quantities are converted to binary purchase indicators.")

    # ---- 4 methodology
    H("4. Methodology and Rationale")
    H("4.1 Association rule mining", 2)
    P("Baskets are encoded as a binary invoice-by-product matrix. Frequent itemsets (up to three items) are mined "
      f"with the FP-Growth algorithm, which finds exactly the same itemsets as Apriori but is faster. Rules A → B "
      f"with a single-item consequent are scored with:")
    B("Support(A→B) = P(A ∩ B): how often the combination occurs.")
    B("Confidence = P(B | A): how often B appears when A does.")
    B("Lift = Confidence / P(B): how much more often B is bought with A than expected if purchases were "
      "independent. Lift > 1 indicates positive association; confidence alone is misleading for popular products.")
    B("Leverage and conviction as supplementary measures.")
    P(f"Thresholds: minimum support {meta['params']['min_support']:.3f}, minimum confidence "
      f"{meta['params']['min_confidence']:.2f}, minimum lift {meta['params']['min_lift']:.1f}. Each rule is also "
      "tested with a chi-square test of independence on its 2x2 contingency table, and p-values are adjusted for "
      "multiple testing with the Benjamini-Hochberg procedure (q-values), because thousands of rules are tested "
      "at once. Rules are ranked by lift-adjusted confidence, Confidence x log2(1 + Lift), which rewards rules "
      "that are both reliable and non-obvious.")
    H("4.2 Item-based collaborative filtering", 2)
    P("Association rules look at items bought in the same basket. Collaborative filtering adds a customer-level "
      "view: products are similar if the same customers buy them over time. Cosine similarity is computed between "
      f"product columns of the binary customer-by-product matrix, keeping the top {meta['params']['cf_neighbors']} "
      "neighbours per product. A candidate's CF score is the sum of its similarities to the cart items.")
    H("4.3 RFM segmentation", 2)
    P("Each customer is described by Recency (days since last purchase), Frequency (number of invoices) and "
      "Monetary value (total spend). These are heavily right-skewed, so they are log-transformed and standardised "
      "before K-means clustering. The number of clusters is chosen by silhouette score (with the elbow plot as a "
      "check). PCA projects the three standardised features to two dimensions for visualisation. A Kruskal-Wallis "
      "test checks whether spending differs between segments without assuming normality.")
    H("4.4 Hybrid scoring", 2)
    P("For a cart, every product receives four signals, each scaled to [0, 1] across the candidate set: the best "
      "matching rule score, the CF score, the share of the customer's segment that buys the product, and overall "
      "popularity. The final score is a weighted sum. Weights are chosen by grid search (step 0.1) to maximise "
      "HitRate@10 on a validation window, never on the test window.")
    H("4.5 Evaluation protocol", 2)
    P(f"Baskets are split by time: training up to {ev['split']['train_end']}, validation up to "
      f"{ev['split']['valid_end']}, and test afterwards. All models are fitted on the training window only. For "
      "each held-out basket with at least three products, one product is hidden at random and the remaining "
      "products form the cart. A method scores a hit when the hidden product is among its top-K. Ties are counted "
      "against the method. Metrics: HitRate@K (equal to Recall@K when one item is hidden), Precision@K, NDCG@K and "
      "catalogue coverage. Confidence intervals come from a 1,000-sample bootstrap, and the hybrid is compared "
      "with the popularity baseline using an exact McNemar test on paired hits.")

    # ---- 5 EDA
    H("5. Exploratory and Statistical Analysis")
    summ = pd.DataFrame([
        ["Baskets (invoices)", f"{S['invoices']:,}"], ["Customers", f"{S['customers']:,}"],
        ["Products", f"{S['products']:,}"], ["Countries", f"{S['countries']}"],
        ["Period", f"{S['date_min']} to {S['date_max']}"],
        ["Total revenue", f"{S['total_revenue']:,.0f}"],
        ["Mean / median invoice value", f"{S['avg_invoice_value']:,.0f} / {S['median_invoice_value']:,.0f}"],
        ["Basket size: mean / median / SD", f"{S['basket_size_mean']:.1f} / {S['basket_size_median']:.0f} / {S['basket_size_std']:.1f}"],
        ["Basket size skewness", f"{S['basket_size_skew']:.2f}"],
        ["Single-product baskets", f"{S['single_item_basket_share']:.1%}"],
        ["Products covering 80% of basket appearances", f"{S['products_for_80pct_of_baskets']:,}"],
        ["Basket-product matrix density", f"{S['matrix_density']:.2%}"]], columns=["Statistic", "Value"])
    _table(doc, summ, [3.6, 2.9])
    _fig(doc, figs["monthly"], "Figure 1. Monthly revenue.")
    _fig(doc, figs["basket"], "Figure 2. Distribution of basket sizes.")
    P("Interpretation: the basket-product matrix is very sparse and a minority of products accounts for most "
      "purchases (a long tail), which is exactly why lift, not raw frequency, is needed to find non-obvious "
      "associations, and why popularity is a strong baseline that a recommender must beat.")
    H("5.1 Association rules", 2)
    sig = rm.get("share_significant_q05", 0)
    P(f"Mining {rm['n_baskets_mined']:,} baskets with at least two products produced "
      f"{rm['n_frequent_itemsets']:,} frequent itemsets and {rm['n_rules']:,} rules with lift of at least "
      f"{meta['params']['min_lift']}. {sig:.1%} have a Benjamini-Hochberg q-value below 0.05; this is descriptive only, because the rules were "
      f"pre-filtered on lift and confidence and the sample is large, so almost any retained rule is significant. The median "
      f"lift is {rules['lift'].median():.1f} and the median confidence is {rules['confidence'].median():.1%}.")
    _fig(doc, figs["rules"], "Figure 3. Support, confidence and lift of mined rules.")
    top = rules.head(8).copy()
    desc = products.set_index("stock_code")["description"]
    top["Antecedent"] = top["antecedents"].map(lambda a: " + ".join(desc.get(x, x).title() for x in a.split("|")))
    top["Consequent"] = top["consequent"].map(lambda c: desc.get(c, c).title())
    tt = pd.DataFrame({"Antecedent": top["Antecedent"], "Consequent": top["Consequent"],
                       "Support": top["support"].map("{:.3f}".format), "Conf.": top["confidence"].map("{:.2f}".format),
                       "Lift": top["lift"].map("{:.1f}".format), "q-value": top["q_value"].map("{:.1e}".format)})
    P("Top rules by lift-adjusted confidence:")
    _table(doc, tt, [2.2, 1.7, 0.6, 0.5, 0.5, 0.7], font=8)
    H("5.2 Customer segments", 2)
    kw = sm.get("kruskal")
    P(f"The silhouette criterion selected k = {sm['k']} segments (silhouette = {sm['silhouette']:.2f}). "
      f"The first two principal components explain {sum(sm['pca_explained']):.0%} of the variance of the "
      "standardised RFM features. " +
      (f"A Kruskal-Wallis test (H = {kw['H']:.1f}, p = {kw['p']:.2g}) is descriptive only: the clusters were formed partly on spend, so a difference is expected by construction."
       if kw else ""))
    _fig(doc, figs["k"], "Figure 4. Elbow and silhouette scores.")
    _fig(doc, figs["pca"], "Figure 5. Segments in PCA space.")
    pp = prof.copy()
    pp = pd.DataFrame({"Segment": pp["segment"], "Customers": pp["customers"].map("{:,}".format),
                       "Recency (days)": pp["avg_recency_days"].map("{:.0f}".format),
                       "Orders": pp["avg_orders"].map("{:.1f}".format),
                       "Avg revenue": pp["avg_revenue"].map("{:,.0f}".format),
                       "% revenue": (pp["revenue_share"] * 100).map("{:.1f}".format)})
    _table(doc, pp, [1.7, 0.9, 1.0, 0.8, 1.0, 0.9])

    # ---- 6 design
    H("6. Model Design and Software Implementation")
    P("The system is split into an offline pipeline and a light web application so it can be hosted on a free tier:")
    B("Pipeline (Python: pandas, scikit-learn, mlxtend, SciPy): cleaning, EDA, rule mining, CF, segmentation, "
      "time-based evaluation, refit on all data, and export of small Parquet/JSON artifacts.")
    B("Backend (FastAPI + Pydantic): a REST API under /api that loads the precomputed artifacts once at startup "
      "and scores carts in milliseconds without retraining. Endpoints: /recommend, /products, /rules, /segments, "
      "/evaluation, /impact, /eda, /meta and /health, with input validation and 422/404 errors.")
    B("Frontend (HTML, CSS and JavaScript with Plotly): a single-page application that calls the API. It needs no "
      "build step and is served by the same service, so the whole stack runs in one small container with no raw data.")
    P("Application tabs: (1) Cart recommender with method selector, segment selector, adjustable hybrid weights "
      "and a per-recommendation explanation; (2) Association explorer with filters, a support-confidence scatter "
      "and a product network; (3) Segments with PCA plot, profiles and over-bought products; (4) Model evaluation "
      "with the baseline comparison; (5) Business impact scenarios; (6) Data and EDA.")

    # ---- 7 results
    H("7. Results and Evaluation")
    rows = []
    for n, v in meth.items():
        rows.append([n, f"{v['@5']['hit_rate']:.3f}", f"{v['@10']['hit_rate']:.3f}",
                     f"{v['@10']['ci_lo']:.3f}-{v['@10']['ci_hi']:.3f}", f"{v['@10']['precision']:.3f}",
                     f"{v['@10']['ndcg']:.3f}", f"{v['coverage@10']:.2f}"])
    _table(doc, pd.DataFrame(rows, columns=["Method", "Hit@5", "Hit@10", "95% CI @10", "Prec@10", "NDCG@10", "Cov@10"]),
           [1.9, 0.6, 0.6, 1.1, 0.7, 0.7, 0.6], font=8)
    _fig(doc, figs["eval"], f"Figure 6. HitRate on {ev['n_test_cases']:,} test baskets (error bars: 95% bootstrap CI at K=10).")
    w = ev["best_weights"]
    P(f"The tuned hybrid achieved HitRate@10 = {hy['@10']['hit_rate']:.1%}, which is "
      f"{hy['@10']['hit_rate'] / max(pop_h10, 1e-9):.1f} times the popularity baseline ({pop_h10:.1%}). The best "
      f"single method was {best_single} ({bs_h10:.1%}); the hybrid "
      f"{'improves on it' if hy['@10']['hit_rate'] > bs_h10 else 'does not improve on it'} by "
      f"{abs(hy['@10']['hit_rate'] - bs_h10) * 100:.1f} percentage points. Tuned weights: rules {w['rules']:.1f}, "
      f"CF {w['cf']:.1f}, segment {w['segment']:.1f}, popularity {w['popularity']:.1f}.")
    P(f"Paired significance: the hybrid alone recovered the hidden product in {mc['hybrid_only']:,} test baskets, "
      f"the popularity baseline alone in {mc['baseline_only']:,} (exact McNemar p = {mc['p_value']:.2g}). "
      + ("The difference is statistically significant." if mc["p_value"] < 0.05 else
         "The difference is not statistically significant."))
    P(f"Rules produced at least one candidate for {ev['rule_coverage']:.1%} of test carts; the remaining carts rely "
      "on the other signals (CF in the tuned model), which is the practical benefit of a hybrid design over rules alone. "
      f"Segment popularity ({seg_h10:.1%}) is statistically indistinguishable from plain popularity ({pop_h10:.1%}) and "
      "receives zero weight when tuned: customer segments are useful for describing and targeting customers, but they do "
      "not improve basket completion in this data. About a quarter of test baskets also come from guests or customers "
      "unseen in the training window and therefore have no segment. "
      f"Many top rules link colour variants of one product family, which makes hidden-item recovery easier; on the "
      f"{ev.get('n_no_variant_cases', 0):,} test cases where no same-family variant is in the cart, the tuned hybrid's "
      f"HitRate@10 is {(hy.get('@10_no_variant') or 0):.1%}.")

    # ---- 8 recommendations
    H("8. Recommendations and Practical Implications")
    sc = bundle_scenarios(rules, products, S)
    if len(sc):
        P("Cross-sell candidates ranked by estimated monthly revenue uplift (scenario assumption: 5% of customers "
          "who buy the first product without the second accept the offer):")
        tt = pd.DataFrame({"If customer buys": sc["If customer buys"], "Recommend": sc["Recommend"],
                           "Conf.": sc["confidence"].map("{:.2f}".format), "Lift": sc["lift"].map("{:.1f}".format),
                           "Est. uplift / month": sc["uplift"].map("{:,.0f}".format)})
        _table(doc, tt, [2.2, 2.0, 0.5, 0.5, 1.0], font=8)
        P(f"Taken together the listed bundles represent about {sc['uplift'].sum():,.0f} of additional monthly "
          f"revenue under the stated assumption, roughly {sc['uplift'].sum() / (S['total_revenue'] / max(S['n_months'], 1)):.1%} "
          "of average monthly revenue. This is a scenario, not a forecast: bundles overlap and the acceptance rate "
          "must be measured.")
    P("Segment-specific actions (products each segment over-buys relative to all customers):")
    for seg, items in segment_overindex(seg_pop, customers, products).items():
        if items:
            B(f"{seg}: " + "; ".join(f"{n} ({s:.0%} of segment, {i:.1f}x)" for n, s, i in items) +
              ". Feature these in segment-targeted promotions.")
    P("Operational recommendations: place the highest-lift complementary products next to each other on product "
      "pages and checkout prompts; run an A/B test of 'frequently bought together' prompts for the top bundles; "
      "use the segment view to avoid sending bundle offers to lapsed customers who need a win-back message first; "
      "refresh the model monthly, since seasonality changes associations.")

    # ---- 9 limitations
    H("9. Limitations, Ethical Considerations and Future Work")
    if synthetic:
        B("The results in this draft come from synthetic data with planted structure and are therefore unrealistically high.")
    for t in ["Offline accuracy on historical baskets does not prove that recommendations will increase sales; only an online A/B test can.",
              "Hiding one product per basket is conservative: other plausible products count as misses.",
              "Association is not causation; a high lift does not mean one product causes the purchase of another.",
              "Data come from a single retailer, with a large wholesale component, and may not generalise.",
              "Guest checkouts are excluded from customer-level methods, and the item universe is limited to the top products.",
              "Quantities, prices, margins and stock availability are ignored in the ranking.",
              "Segment-based recommendations should not be used to treat customers unfairly; no personal attributes beyond purchase history are used."]:
        B(t)
    P("Future work: sequence-aware models for repeat purchases, price- and margin-aware ranking, "
      "seasonality-specific rules, and a live A/B test of the recommendations.")

    # ---- 10 conclusion
    H("10. Conclusion")
    P(f"BasketIQ shows how transparent statistical methods can be combined into a recommender that is explainable, "
      f"measurable and deployable. On held-out baskets the hybrid outperformed the popularity baseline "
      f"({hy['@10']['hit_rate']:.1%} vs {pop_h10:.1%} HitRate@10), and the rule, segment and business-impact views turn "
      "the statistics into concrete cross-sell actions.")

    H("References")
    for ref in [
        "Agrawal, R. & Srikant, R. (1994). Fast algorithms for mining association rules. Proc. VLDB.",
        "Han, J., Pei, J. & Yin, Y. (2000). Mining frequent patterns without candidate generation. Proc. ACM SIGMOD.",
        "Brin, S., Motwani, R. & Silverstein, C. (1997). Beyond market baskets: generalizing association rules to correlations. Proc. ACM SIGMOD.",
        "Sarwar, B., Karypis, G., Konstan, J. & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. Proc. WWW.",
        "Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate. J. Royal Statistical Society B, 57(1).",
        "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions. Psychometrika, 12.",
        "Chen, D., Sain, S. L. & Guo, K. (2012). Data mining for the online retail industry: a case study of RFM model-based customer segmentation. J. Database Marketing & Customer Strategy Management, 19(3).",
        "Chen, D. Online Retail II. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/502/online+retail+ii",
        "Raschka, S. (2018). MLxtend: providing machine learning and data science utilities. J. Open Source Software, 3(24).",
        "Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. J. Machine Learning Research, 12."]:
        doc.add_paragraph(ref, style="List Number")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "BasketIQ_Report.docx"
    doc.save(path)
    return path


if __name__ == "__main__":
    print(build_report())
