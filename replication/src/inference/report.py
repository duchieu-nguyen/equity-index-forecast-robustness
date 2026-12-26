"""Publish final result summaries and statistical figures from the CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import OUT,REPORT,ROOT


def read(name):
    return pd.read_csv(OUT/"tables"/(name+".csv"))


def write(file,text):
    (REPORT/(file+".md")).write_text(text+"\n",encoding="utf8")


def main():
    fitz=__import__("pymupdf")
    original=ROOT/"paper/rquf_manuscript/manuscript.pdf"
    current=ROOT/"paper/rquf_manuscript_v3_1/manuscript_v3_1.pdf"
    def count(file):
        with fitz.open(file) as pdf:
            main=next(x[2] for x in pdf.get_toc() if x[1]=="Supplemental data")-1
            return main,len(pdf)-main
    previous=count(original)
    new=count(current)
    agg=read("multi_seed_aggregate_metrics")
    score=agg.query("model=='TSMixer' and horizon==60").set_index("estimand").oos_r2*100
    confidence=read("mcs_results").query("kind=='TR' and block==60 and level==.95 and estimand=='mean'").sort_values("horizon")
    mcs_table="\n".join(f"| {q.horizon}D | {q.observed_leader} | {q.size} | {q.surviving.replace(';',', ')} |" for q in confidence.itertuples())
    x=read("xgboost_direct_difference_test").query("regime=='regime_20_33_67' and lag==20").iloc[0]
    boot=read("xgboost_direct_bootstrap").query("regime=='regime_20_33_67' and method=='stationary' and width==60").iloc[0]
    c=read("delta_cer_holm").query("block==60 and fee==10 and risk==5 and schedule=='staggered' and rule=='mv' and panel=='v3' and estimand=='reference'")
    v=c.query("horizon==60 and model=='TSMixer' and benchmark=='BH'").copy()
    dt=v.query("equity=='TR' and cash=='DTB3'").iloc[0]
    primary=c.query("equity=='market' and cash=='zero'")
    sanity=pd.read_csv(REPORT/"statistical_sanity_checks.csv")
    (OUT/"figures").mkdir(exist_ok=True,parents=True)
    rr=read("ranking_simultaneous_bounds").query("estimand=='mean' and block==60 and level==.95")
    fig,axes=plt.subplots(1,5,figsize=(12,4.7),sharey=True)
    for ax,(h,z) in zip(axes,rr.groupby("horizon")):
        z=z.sort_values("model")
        ax.hlines(z.model,z.lower,z.upper,color="#577b95",lw=2)
        ax.scatter(z.observed_rank,z.model,c="#953923",s=18,zorder=3)
        ax.set_title(f"{h}D")
        ax.set_xticks([1,3,5,7,9])
        ax.grid(axis="x",alpha=.23)
    fig.supxlabel("Rank (lower loss ranks first)")
    fig.tight_layout()
    fig.savefig(OUT/"figures"/"simultaneous_rank_sets.pdf",bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.5))
    captions=[f"{'Price' if r.equity=='market' else 'Total return'} / {r.cash}" for r in v.itertuples()]
    ax.hlines(captions,v.lower_pp,v.upper_pp,color="#577b95",lw=2)
    ax.scatter(v.delta_pp,captions,c="#953923",s=24,zorder=3)
    ax.axvline(0,color="#aaaaaa",ls="--",lw=1)
    ax.set_xlabel("Annual CER gap vs buy-and-hold (percentage points)")
    fig.tight_layout()
    fig.savefig(OUT/"figures"/"tsmixer_cer_sensitivity.pdf",bbox_inches="tight")
    plt.close(fig)
    seed=f"""# Multi-seed inference

TSMixer 60D OOS R² is {score['reference']:.2f}% at seed 42, {score['mean']:.2f}% for mean individual-seed loss, {score['excluding42']:.2f}% after excluding seed 42, and {score['ensemble']:.2f}% for the distinct ensemble. The observed leader then changes from TSMixer (reference) to SVR (mean) and to TCN (ensemble). No portfolio should be inferred from mean individual-seed loss. No squared-loss improvement survives joint Holm for any of the four estimands.

At the primary H1 MBB, only SVR rejects after adjustment for the mean estimand (Holm 0.0072). TSMixer's mean-loss H1 Wald test rejects at L=20, but its primary studentised block test does not (Holm 0.2429)."""
    mcs=f"""# MCS and rank uncertainty

Mean individual loss, 95% T_R, b=60. HM remains in all five sets.

| Horizon | Observed leader | Size | Retained |
|---|---|---:|---|
{mcs_table}

Survival is not a declaration of equality. Ranks use simultaneous pairwise bands; bootstrap top-one frequencies are descriptive. At 60D the mean-loss leader SVR has a wide rank set. The rank-uncertainty figure and CSVs show each candidate explicitly."""
    tests="""# H2 and H3 robustness

For the mean-loss estimand and primary state definition, HAC and the stationary score bootstrap reject H2 parity for six and five model–horizon pairs, respectively. Both reject the TSMixer H2 interaction after within-family correction (stationary Holm 0.0208). H3 calendar equality rejects four pairs under L=20 HAC and none under the primary stationary bootstrap. The primary refit-reference calendar comparison drops from seven to one. Rolling parity is a separate test and yields two mean-loss rejections at b=60. Gaussian matched-kernel multiplier p-values closely track the analytical Wald law by construction."""
    economic=f"""# CER inference

The price-only, zero-cash primary family contains {len(primary)} comparisons. It has {int(((primary.delta_pp>0)&(primary.holm_p<=.05)).sum())} adjusted gains. The one adjusted difference is a loss for 1D Transformer versus buy-and-hold (CER gap −9.62 pp, Holm 0.024). With total returns and DTB3 the fixed 60D TSMixer gap is {dt.delta_pp:.4f} pp, 95% basic interval [{dt.lower_pp:.2f}, {dt.upper_pp:.2f}], raw p={dt.p:.4f} and Holm p={dt.holm_p:.3f}. The net returns reproduce existing CER to floating-point accuracy, and resampling keeps realised trades inside each dated observation."""
    xgb=f"""# Paired XGBoost comparison

With the manuscript RV20 states and L=20, the direct eight-restriction Wald statistic is {x.stat:.3f} (raw p={x.p:.4f}, Holm p={x.holm_p:.4f}). With expected stationary block length 60, raw p={boot.p:.4f}, Holm p={boot.holm_p:.4f}. Under the RV60 state definition, primary HAC rejects after Holm (0.0176) while stationary bootstrap is just above 5% (0.0525). Separate p-values do not substitute for the paired change test. The alternative jointly changes target scale and model selection."""
    for name,txt in [("multi_seed_inference_summary",seed),("mcs_summary",mcs),
                     ("ranking_summary",mcs),("h2_h3_appendix_summary",tests),
                     ("delta_cer_summary",economic),("xgboost_specification_summary",xgb)]:
        write(name,txt)
    write("validation_report",f"""# Validation

Seven deterministic tests cover the seed loss decomposition, paired block statistics, rank ties, MCS nesting, multiplier covariance, the direct XGBoost contrast, CER and Holm. The fast H1 Bartlett computation was checked against the original vectorised V3 estimator. The 40 OOS R² scores reproduce to 8.9e-16. Reference H2 parity, interaction and both calendar tests reproduce the published L=20 Wald statistics. The archived CERs reproduce within 1e-10 in decimal annual units. Every full bootstrap uses 9999 planned draws. Invalid rank or variance tests have missing probabilities and retain family slots.

The separate AR(1) diagnostic uses {int(sanity.simulations.iloc[0])} series per scenario with 499 draws. Under its null, MCS rejects 7% of the time, simultaneous rank coverage is 93%, and the mean test rejects 8% (Monte Carlo SEs around 2 points). With an inferior series, the MCS rejects 95.5%. This is a limited finite-sample diagnostic and shows some null overrejection. See statistical_sanity_checks.csv.
""")
    write("FINAL_REPORT",f"""# V3.1 statistical evaluation

The full-run tasks executed on the saved prediction matrices with 9999 draws. There were zero forecasting models trained, zero refitted and zero new predictions generated by a model. The versioned paper has {new[0]} article pages and {new[1]} supplemental pages, versus {previous[0]} and {previous[1]} before the update.

See repository_audit.md, baseline_reproduction.md and prediction_integrity.csv for input validation. Literature verification and source URLs are in references/v3_1/verification/literature_verification.csv. Six new citations cover MCS, rank bands, dependent multipliers, the stationary bootstrap, smooth-moment portfolio inference and direct testing of coefficient changes. Three requested papers remained at metadata or excerpt verification and did not provide new citations. The ex-post plan and multiple_testing.md document design choices and planned families.

{seed}

{mcs}

{tests}

{economic}

{xgb}

The main text adds one table, expands methodology, clarifies the narrow CER result, and updates the abstract, discussion and conclusion. Appendix F contains the condensed statistical detail, with all model-level results in outputs/v3_1/tables. The original Table 10, three research questions, and H1–H3 remain. The versioned bibliography retains the original citation keys.

See validation_report.md, REVIEWER_ASSESSMENT.md and REMAINING_LIMITATIONS.md for checks and open issues. REPRODUCIBILITY.md gives the commands for audit, smoke and full runs, per-task reruns, tests, and manuscript compilation.""")
    print(previous,new)


if __name__=="__main__":
    main()

