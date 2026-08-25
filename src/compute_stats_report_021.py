#!/usr/bin/env python3
import json
from pathlib import Path
import argparse
from stats_utils import mean, ci95, ttest_paired, cohen_d

def summarize(rows):
    def group(items):
        coverage=[item["coverage"] for item in items]
        worst=[item["worst_risk_bin_coverage"] for item in items]
        set_size=[item["mean_set_size"] for item in items]
        return {
            "count":len(items),
            "coverage_mean":mean(coverage),"coverage_ci":list(ci95(coverage)),
            "worst_bin_mean":mean(worst),"worst_bin_ci":list(ci95(worst)),
            "mean_set_size":mean(set_size),
            "conditions_below_0_90":sum(1 for v in worst if v<0.90),
        }
    methods={m:group([r for r in rows if r["method"]==m]) for m in sorted({r["method"] for r in rows})}
    delta={
      "worst_bin_delta":methods["safety"]["worst_bin_mean"]-methods["mondrian"]["worst_bin_mean"],
      "coverage_delta":methods["safety"]["coverage_mean"]-methods["mondrian"]["coverage_mean"],
      "set_size_delta":methods["safety"]["mean_set_size"]-methods["mondrian"]["mean_set_size"],
    }
    return {"methods":methods,"delta":delta}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--canonical",required=True); p.add_argument("--output",required=True)
    args=p.parse_args()
    canonical=json.loads(Path(args.canonical).read_text(encoding="utf-8"))
    rows=canonical["per_condition_rows"]
    by={}
    for r in rows:
        by.setdefault((r["corruption"],r["severity"],r["seed"]),{})[r["method"]]=r
    s_w=[by[k]["safety"]["worst_risk_bin_coverage"] for k in by]
    m_w=[by[k]["mondrian"]["worst_risk_bin_coverage"] for k in by]
    s_s=[by[k]["safety"]["mean_set_size"] for k in by]
    m_s=[by[k]["mondrian"]["mean_set_size"] for k in by]
    tw,tp=ttest_paired(s_w,m_w); sw,sp=ttest_paired(s_s,m_s)
    report={"status":"stats_report","project":"021","paired_tests":{
      "worst_bin_safety_vs_mondrian":{"delta_mean":mean([s-m for s,m in zip(s_w,m_w)]),"t_stat":tw,"p_value":tp,"cohen_d":cohen_d(s_w,m_w),"ci95_delta":list(ci95([s-m for s,m in zip(s_w,m_w)]))},
      "set_size_safety_vs_mondrian":{"delta_mean":mean([s-m for s,m in zip(s_s,m_s)]),"t_stat":sw,"p_value":sp,"cohen_d":cohen_d(s_s,m_s),"ci95_delta":list(ci95([s-m for s,m in zip(s_s,m_s)]))},
    },"summary":summarize(rows)}
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out)},ensure_ascii=False))
if __name__=="__main__": main()
