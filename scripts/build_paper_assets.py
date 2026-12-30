#!/usr/bin/env python3
"""只读已完成结果，生成 论文表格、矢量图及输入哈希。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from build_remaining_results import curve_from_events

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper"
FIG, TAB = OUT/"figures", OUT/"tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
SOURCES = {}
METHODS = ("mse","huber","mean_ce","c51")
NAMES = {"mse":"MSE","huber":"Huber","cat_huber":"Cat-Huber","cat_brier":"Brier",
         "mean_ce":"MeanCE","c51":"C51","hl_gauss":"HL-Gauss",
         "p1_ce_aux":"Huber+CE","p1_huber_aux":"Huber+Huber","p2_split":"Shared-Huber",
         "split_brier_head_ce_trunk":"Shared-CE","split_ce_head_brier_trunk":"Output-CE"}
# 统一配色：MeanCE（核心探针）与 C51 用最醒目的红/蓝，标量基线用灰/橙。
COLORS = {"mse":"#8C8C8C","huber":"#E69F00","cat_huber":"#7B2D8E","cat_brier":"#9B9C2D",
          "mean_ce":"#C73E1D","c51":"#3182BD","hl_gauss":"#2DB757",
          "p1_ce_aux":"#17A2B8","p1_huber_aux":"#A0522D","p2_split":"#D46AA8",
          "split_brier_head_ce_trunk":"#D9822B","split_ce_head_brier_trunk":"#5B8C5A"}
MARKERS = {"mse":"s","huber":"D","cat_huber":"v","cat_brier":"^","mean_ce":"o","c51":"o",
           "hl_gauss":"D","p1_ce_aux":"o","p1_huber_aux":"s","p2_split":"D",
           "split_brier_head_ce_trunk":"P","split_ce_head_brier_trunk":"X"}
TEXTWIDTH = 372.0/72.27   # sn-jnl \textwidth，图按 1:1 尺寸绘制
plt.rcParams.update({
    "text.usetex":True, "font.family":"serif", "font.serif":["Computer Modern Roman"],
    "text.latex.preamble":r"\usepackage{amsmath}",
    "font.size":8, "axes.titlesize":8.5, "axes.labelsize":8, "xtick.labelsize":7.5,
    "ytick.labelsize":7.5, "legend.fontsize":7.5, "axes.linewidth":.6,
    "xtick.direction":"in", "ytick.direction":"in", "xtick.top":True, "ytick.right":True,
    "xtick.major.width":.6, "ytick.major.width":.6, "xtick.major.size":2.8, "ytick.major.size":2.8,
    "xtick.minor.visible":False, "ytick.minor.visible":False,
    "axes.grid":True, "grid.color":"#d9d9d9", "grid.linewidth":.45, "grid.linestyle":"-",
    "axes.axisbelow":True, "axes.titlepad":4, "legend.frameon":True, "legend.framealpha":.9,
    "legend.edgecolor":"#444444", "legend.fancybox":False, "patch.linewidth":.5,
    "lines.linewidth":1.3, "savefig.dpi":300, "pdf.fonttype":42, "ps.fonttype":42})

def record(p):
    SOURCES[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    p=ROOT/p; record(p)
    return json.loads(p.read_text())

def rows(p):
    p=ROOT/p; record(p)
    with p.open() as f: return list(csv.DictReader(f))

def task(t):
    if t.startswith("dm_control/"):
        return "DMC "+t.split("/")[1].removesuffix("-v0").title()
    return "H1 "+t.removeprefix("h1hand-").removesuffix("-v0").replace("_","-").title()

def short(t): return task(t).split(" ",1)[1]

def curve_title(t): return short(t) if t.startswith("dm_control/") else "H1-"+short(t)

def math(s): return "$"+s+"$"

def ci(lo,hi,n): return r"\,{\scriptsize$[%.*f,%.*f]$}"%(n,lo,n,hi)

def interval(r,n=3,signed=False,bold=False):
    est=format(r["estimate"],("+" if signed else "")+f".{n}f")
    lo,hi=r["ci95"]
    return math(r"\mathbf{"+est+"}" if bold else est)+ci(lo,hi,n)

def pmcell(m,sd,n=1,bold=False):
    v=f"{m:.{n}f}"
    return math(r"\mathbf{"+v+"}" if bold else v)+r"\,{\scriptsize$\pm"+f"{sd:.{n}f}"+"$}"

def table(name,headers,data,groups=None):
    """groups: [(row_index, label)] 在该行前插入分组标题。"""
    cols=len(headers)
    lines=[r"\begin{tabular}{@{}l"+"r"*(cols-1)+r"@{}}",r"\toprule",
           " & ".join(headers)+r" \\",r"\midrule"]
    g=dict(groups or [])
    for i,r in enumerate(data):
        if i in g:
            if i: lines.append(r"\addlinespace[2pt]")
            lines.append(r"\multicolumn{%d}{@{}l}{\textit{%s}} \\"%(cols,g[i]))
        lines.append(" & ".join(map(str,r))+r" \\")
    (TAB/(name+".tex")).write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}"])+"\n")

# 正文数据图统一坐标框高度：按 \linewidth 排版后，主坐标框高度 = FRAME_RATIO × 版心宽
FRAME_RATIO = .32
FRAME_FIGS = {"reader_examples", "e0_iqm_poi", "gradient_paths",
              "probe_summary", "online_tests", "action_ranking"}

def fit_frame(fig, ratio=FRAME_RATIO):
    """迭代调整图高，使最高的坐标框高度 / 裁剪后图宽 = ratio（不含上下文字）。"""
    for _ in range(10):
        fig.canvas.draw(); r = fig.canvas.get_renderer()
        w = fig.get_tightbbox(r).width
        h = max(a.get_window_extent(r).height for a in fig.axes if a.axison) / fig.dpi
        err = ratio * w - h
        if abs(err) < .003: break
        fig.set_figheight(fig.get_figheight() + err)

def save(fig,name):
    if name in FRAME_FIGS: fit_frame(fig)
    fig.savefig(FIG/(name+".pdf"),bbox_inches="tight",pad_inches=.02); plt.close(fig)

def curve_grid(panels, methods, name, xlabel, ylabel=r"Return / 1000", ncol=4, ph=.9, gap=.4):
    """学习曲线网格：每行四个任务，统一线宽、色带、刻度和顶部图例。
    panels: [(title, {method: (x, mean, lo, hi)})]"""
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter
    nrow = (len(panels) + ncol - 1) // ncol
    top, bot = .38, .36                  # 每行坐标框高度、顶部图例、底部 x 标签（英寸）
    H = top + nrow * ph + (nrow - 1) * gap + bot
    fig, axes = plt.subplots(nrow, ncol, figsize=(TEXTWIDTH, H), squeeze=False,
                             gridspec_kw=dict(left=.085, right=.99, top=1 - top / H, bottom=bot / H,
                                              wspace=.3, hspace=gap / ph))
    for ax, (title, data) in zip(axes.flat, panels):
        for m in methods:
            x, mu, lo, hi = data[m]
            ax.fill_between(x, lo, hi, color=COLORS[m], alpha=.14, lw=0, zorder=2)
            ax.plot(x, mu, color=COLORS[m], lw=1.1, label=NAMES[m], zorder=3)
        ax.set_title(title, fontsize=7.8, pad=3)
        ax.set_xlim(0, max(x))
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2.5, 5, 10])); ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}")); ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.tick_params(labelsize=6.4, pad=2)
    for ax in axes.flat[len(panels):]: ax.set_visible(False)
    for ax in axes[-1, :]: ax.set_xlabel(xlabel, fontsize=7, labelpad=1.5)
    for ax in axes[:, 0]: ax.set_ylabel(ylabel, fontsize=7, labelpad=2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(methods), frameon=False, fontsize=7.3,
               bbox_to_anchor=(.53, 1.0), handlelength=2.2, columnspacing=1.8)
    save(fig, name)

def errorbar(ax,x,r,color,horizontal=False,marker="o",size=4.2):
    v=r["estimate"]; lo,hi=r["ci95"]; err=[[v-lo],[hi-v]]
    kw=dict(fmt=marker,color=color,markersize=size,capsize=2.2,elinewidth=1.3,capthick=1.1,
            markeredgecolor="white",markeredgewidth=.5,zorder=3)
    if horizontal: ax.errorbar(v,x,xerr=err,**kw)
    else: ax.errorbar(x,v,yerr=err,**kw)

def strip(ax,i,vals,color,width=.16):
    vals=np.asarray(vals,float)
    off=np.linspace(-width,width,len(vals)) if len(vals)>1 else np.zeros(1)
    ax.scatter(i+off+.22,vals,s=9,color=color,alpha=.55,linewidths=0,zorder=2)

def style_cat(ax,labels,rot=0):
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels,rotation=rot,ha="right" if rot else "center")
    ax.set_xlim(-.5,len(labels)-.35); ax.grid(axis="x",visible=False)
    ax.tick_params(axis="x",top=False,length=0,pad=3)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--curves",action="store_true",help="从事件日志重建学习曲线缓存；否则读取 learning_curve_data.json")
    args=parser.parse_args()
    FIG.mkdir(parents=True,exist_ok=True); TAB.mkdir(exist_ok=True)
    e0=load("outputs/robust_final_eval/summary.json")
    norm=load("outputs/robust_final_eval/normalization_sensitivity.json")
    e1=load("outputs/factorial_e1_brier/takeoff_summary.json")
    paths=load("outputs/gradient_paths/takeoff_summary.json")
    reps=[load(f"outputs/cross_task_replication/{p}/summary.json") for p in ("rep_dmc5","rep_h15")]
    e2=load("outputs/robust_final_eval/e2_comparison.json")
    probes=[load("outputs/fixed_data_probe/"+f) for f in ("hwalk_seed5.json","hwalk_seed5_meance_init.json")]
    e1runs=rows("outputs/factorial_e1_brier/takeoff_runs.csv")
    pruns=rows("outputs/gradient_paths/takeoff_runs.csv")
    repruns=[rows(f"outputs/cross_task_replication/{p}/runs.csv") for p in ("rep_dmc5","rep_h15")]

    # ---------------- 表格 ----------------
    data=[]
    for t in e0["tasks"]:
        means=[e0['per_task'][t][m]['mean'] for m in METHODS]; best=int(np.argmax(means))
        data.append([short(t)]+[pmcell(e0['per_task'][t][m]['mean'],e0['per_task'][t][m]['sd_across_seeds'],bold=(i==best))
                                 for i,m in enumerate(METHODS)])
    table("main_returns",["Task"]+[NAMES[m] for m in METHODS],data,
          groups=[(0,"DeepMind Control Suite"),(6,"HumanoidBench H1")])
    groups=("all12","dmc6","h1_6"); labels=("All 12","DMC 6","H1 6")
    comps=("huber_over_mse","mean_ce_over_huber","c51_over_mean_ce")
    diffs=("huber_minus_mse","mean_ce_minus_huber","c51_minus_mean_ce")
    table("group_poi",["Tasks","Huber $>$ MSE","MeanCE $>$ Huber","C51 $>$ MeanCE"],
          [[lab]+[interval(e0["aggregate"][g]["probability_of_improvement"][c]) for c in comps]
           for g,lab in zip(groups,labels)])
    table("group_gaps",["Tasks","Huber $-$ MSE","MeanCE $-$ Huber","C51 $-$ MeanCE"],
          [[lab]+[interval(norm["scales"]["divide_1000"][g]["iqm_differences"][c],signed=True) for c in diffs]
           for g,lab in zip(groups,labels)])
    ns=[]
    for scale,lab in (("divide_1000","/1000"),("h1_success_bar","H1 success scale")):
        for g in ("all12","h1_6"):
            d=norm["scales"][scale][g]
            ns.append([lab+", "+("all" if g=="all12" else "H1")]+
                      [math(f"{d['iqm'][m]['estimate']:.3f}") for m in METHODS]+
                      [interval(d["iqm_differences"][c],signed=True) for c in diffs[1:]])
    table("normalization",["Scale / tasks"]+[NAMES[m] for m in METHODS]+["MeanCE $-$ Huber","C51 $-$ MeanCE"],ns)
    loss=("huber","cat_huber","cat_brier","mean_ce")
    best=[max(loss,key=lambda m:d['methods'][m]['auc_mean']) for d in (e1,*reps)]
    table("loss_decomposition",["Method","H.-Walk AUC","H.-Run AUC","H1-Slide AUC"],
          [[NAMES[m]]+[pmcell(d['methods'][m]['auc_mean'],d['methods'][m]['auc_sd_across_seeds'],2,bold=(m==b))
                      for d,b in zip((e1,*reps),best)] for m in loss])
    table("takeoff_sensitivity",["Method","$>100$","$>200$","$>300$","AUC [95\\% CI]"],
          [[NAMES[m]]+[str(e1["methods"][m]["success_counts"][str(t)])+"/10" for t in (100,200,300)]+
           [interval({"estimate":e1["methods"][m]["auc_mean"],
                      "ci95":e1["methods"][m]["auc_mean_ci95_seed_bootstrap"]},2)] for m in ("mse",*loss)])
    table("cross_task_differences",["Task","MeanCE $-$ Cat-Huber","MeanCE $-$ Brier","Huber+CE $-$ Huber"],
          [[task(d["env_id"])]+[interval(d["auc_differences"][c],2,True)
            for c in ("mean_ce_minus_cat_huber","mean_ce_minus_cat_brier","p1_ce_aux_minus_huber")] for d in reps])
    pm=("huber","p1_huber_aux","p1_ce_aux","p2_split","mean_ce")
    table("gradient_paths",["Method","Takeoff","AUC mean $\\pm$ SD","AUC 95\\% CI"],
          [[NAMES[m],str(paths["methods"][m]["success_counts"]["200"])+"/10",
            pmcell(paths['methods'][m]['auc_mean'],paths['methods'][m]['auc_sd_across_seeds'],2),
            math(f"[{paths['methods'][m]['auc_mean_ci95_seed_bootstrap'][0]:.2f},{paths['methods'][m]['auc_mean_ci95_seed_bootstrap'][1]:.2f}]")]
           for m in pm])
    pdiff=[]
    for key,r in paths["auc_differences"].items():
        a,b=key.split("_minus_")
        pdiff.append([NAMES[a]+" $-$ "+NAMES[b],interval({"estimate":r["estimate"],"ci95":r["ci95_independent_seed_bootstrap"]},2,True)])
    table("path_differences",["Contrast","AUC difference [95\\% CI]"],pdiff)
    e2m=("mean_ce","hl_gauss","c51")
    table("e2",["Task","MeanCE","HL-Gauss","C51"],
          [[task(t)]+[pmcell(d['methods'][m]['mean'],d['methods'][m]['sd'],
                             bold=(m==max(e2m,key=lambda k:d['methods'][k]['mean']))) for m in e2m]
           for t,d in e2.items()])
    fr=[]
    for probe,label in zip(probes,("Cat-Huber","MeanCE")):
        for m in ("cat_huber","cat_brier","mean_ce"):
            bp={q["update"]:q for q in probe["results"]["shifted"][m]}
            fr.append([label+" / "+NAMES[m]]+[math(f"{bp[k]['q_mae_all']:.2f}") for k in (0,100,400)]+
                      [math(f"{bp[100]['target_support_mass_all']:.3f}")])
    table("fixed_data",["Initialization / loss","Q error 0","Q error 100","Q error 400",r"$p^\top m$ at 100"],fr)

    # ---------------- 图 1：方法阶梯 ----------------
    fig,ax=plt.subplots(figsize=(TEXTWIDTH,1.2))
    ax.set(xlim=(-.36,3.36),ylim=(-.8,.8)); ax.axis("off")
    bw,bh=.56,.6
    for i,m in enumerate(METHODS):
        v=e0["aggregate"]["all12"]["iqm"][m]
        ax.add_patch(FancyBboxPatch((i-bw/2,.12),bw,bh,boxstyle="round,pad=0,rounding_size=.06",
                                    fc=COLORS[m],ec="none",alpha=.13,mutation_aspect=2.2))
        ax.add_patch(FancyBboxPatch((i-bw/2,.12),bw,bh,boxstyle="round,pad=0,rounding_size=.06",
                                    fc="none",ec=COLORS[m],lw=1.1,mutation_aspect=2.2))
        ax.text(i,.55,r"\textbf{%s}"%NAMES[m],ha="center",va="center",color=COLORS[m],fontsize=9.5)
        ax.text(i,.29,r"IQM $%.3f$"%v["estimate"],ha="center",va="center",fontsize=7.5,color="#222222")
    labs=["robust scalar\\\\regression","categorical\\\\encoding + CE","distributional\\\\Bellman backup"]
    for i,c in enumerate(diffs):
        r=norm["scales"]["divide_1000"]["all12"]["iqm_differences"][c]; lo,hi=r["ci95"]
        ax.annotate("",xy=(i+1-bw/2-.02,.42),xytext=(i+bw/2+.02,.42),
                    arrowprops=dict(arrowstyle="-|>",color="#444444",lw=.9,mutation_scale=8))
        sig=lo>0 or hi<0
        est=r"$%+.3f$"%r["estimate"]
        ax.text(i+.5,-.12,r"\begin{tabular}{c}%s\end{tabular}"%labs[i],ha="center",va="center",fontsize=7,color="#444444",linespacing=1)
        ax.text(i+.5,-.47,(r"\textbf{%s}"%est if sig else est),ha="center",va="center",fontsize=8.5,
                color=COLORS[METHODS[i+1]] if sig else "#555555")
        ax.text(i+.5,-.68,r"$[%+.3f,\,%+.3f]$"%(lo,hi),ha="center",va="center",fontsize=6.8,color="#555555")
    save(fig,"method_ladder")

    # ---------------- 图 2：IQM 与 PoI ----------------
    fig,axes=plt.subplots(2,3,figsize=(TEXTWIDTH,3.05),sharex="row",constrained_layout=True)
    fig.get_layout_engine().set(w_pad=.02,h_pad=.03,wspace=.04,hspace=.06)
    ylabs=[NAMES[m] for m in METHODS]
    plabs=["Huber $>$ MSE","MeanCE $>$ Huber","C51 $>$ MeanCE"]
    for j,(g,lab) in enumerate(zip(groups,labels)):
        a=axes[0,j]
        for i,m in enumerate(METHODS): errorbar(a,len(METHODS)-1-i,e0["aggregate"][g]["iqm"][m],COLORS[m],True,MARKERS[m])
        a.set_yticks(range(4)); a.set_yticklabels(ylabs[::-1] if j==0 else []); a.set_ylim(-.6,3.6)
        a.set_title(lab); a.grid(axis="y",visible=False); a.set_xlim(.5,1.0)
        b=axes[1,j]
        for i,c in enumerate(comps):
            errorbar(b,2-i,e0["aggregate"][g]["probability_of_improvement"][c],COLORS[METHODS[i+1]],True)
        b.axvline(.5,color="#555555",lw=.7,ls=(0,(3,2)),zorder=1)
        b.axvspan(0,.5,color="#f2f2f2",zorder=0,lw=0)
        b.set_yticks(range(3)); b.set_yticklabels(plabs[::-1] if j==0 else []); b.set_ylim(-.6,2.6)
        b.set_xlim(0,1.04); b.set_xticks([0,.5,1]); b.set_xticklabels(["0","0.5","1"]); b.grid(visible=False)
        for x in (a,b): x.tick_params(axis="y",right=False,length=0)
    axes[0,1].set_xlabel("IQM of return / 1000"); axes[1,1].set_xlabel("Probability of improvement")
    save(fig,"e0_iqm_poi")

    # ---------------- 图：损失分解 AUC ----------------
    fig,axes=plt.subplots(1,3,figsize=(TEXTWIDTH,2.15),constrained_layout=True)
    fig.get_layout_engine().set(wspace=.03,w_pad=.02)
    for ax,d,rs,title,key in zip(axes,(e1,*reps),(e1runs,*repruns),
            (r"Humanoid-Walk"+"\n"+r"{\footnotesize 10 seeds, 50k--500k}",r"Humanoid-Run"+"\n"+r"{\footnotesize 5 seeds, 100k--500k}",
             r"H1-Slide"+"\n"+r"{\footnotesize 5 seeds, 100k--500k}"),("auc_50k_500k","auc","auc")):
        for i,m in enumerate(loss):
            vals=[float(r[key]) for r in rs if r["method"]==m]
            r=d["methods"][m]; c=r.get("auc_mean_ci95",r.get("auc_mean_ci95_seed_bootstrap"))
            strip(ax,i,vals,COLORS[m]); errorbar(ax,i,{"estimate":r["auc_mean"],"ci95":c},COLORS[m],marker=MARKERS[m])
        ax.set_title(title); style_cat(ax,[NAMES[m] for m in loss],rot=30); ax.set_ylim(bottom=min(0,ax.get_ylim()[0]))
    axes[0].set_ylabel("Early AUC (episode return)")
    save(fig,"loss_decomposition_auc")

    # ---------------- 图：梯度路径 ----------------
    fig,axes=plt.subplots(1,2,figsize=(TEXTWIDTH,2.0),gridspec_kw={"width_ratios":[1.5,1]},constrained_layout=True)
    for i,m in enumerate(pm):
        vals=[float(r["auc_50k_500k"]) for r in pruns if r["method"]==m]
        r=paths["methods"][m]; strip(axes[0],i,vals,COLORS[m])
        errorbar(axes[0],i,{"estimate":r["auc_mean"],"ci95":r["auc_mean_ci95_seed_bootstrap"]},COLORS[m],marker=MARKERS[m])
    style_cat(axes[0],[NAMES[m] for m in pm],rot=25)
    axes[0].set(title="Humanoid-Walk: direct gradient routes",ylabel="AUC, 50k--500k"); axes[0].set_ylim(bottom=-8)
    r=paths["auc_differences"]["p1_ce_aux_minus_huber"]
    cs=[{"estimate":r["estimate"],"ci95":r["ci95_independent_seed_bootstrap"]}]+[d["auc_differences"]["p1_ce_aux_minus_huber"] for d in reps]
    for i,r in enumerate(cs): errorbar(axes[1],i,r,COLORS["p1_ce_aux"],size=4.8)
    axes[1].axhline(0,lw=.7,color="#555555",ls=(0,(3,2)),zorder=1)
    style_cat(axes[1],["H.-Walk","H.-Run","H1-Slide"])
    axes[1].set(title="Huber+CE $-$ Huber",ylabel="AUC difference"); axes[1].set_xlim(-.5,2.5)
    save(fig,"gradient_paths")

    # ---------------- 图：HL-Gauss ----------------
    fig,axes=plt.subplots(1,2,figsize=(.92*TEXTWIDTH,1.75),constrained_layout=True)
    for ax,(t,d) in zip(axes,e2.items()):
        for i,m in enumerate(e2m):
            vals=d["methods"][m]["seed_means"]
            ax.scatter(i+np.linspace(-.09,.09,len(vals)),vals,color=COLORS[m],s=16,zorder=3,
                       marker=MARKERS[m],edgecolors="white",linewidths=.4)
            ax.plot([i-.24,i+.24],[np.mean(vals)]*2,c=COLORS[m],lw=1.8,zorder=2,solid_capstyle="butt")
        ax.set_title(task(t)); style_cat(ax,[NAMES[m] for m in e2m]); ax.set_xlim(-.5,2.5)
    axes[0].set_ylabel("30-reset final return")
    save(fig,"hl_gauss_e2")

    # ---------------- 图：固定数据探针 ----------------
    # 更新步采样点为 0,5,10,25,50,100,200,400：用 log(1+u/5) 横轴让采样点均匀展开，
    # Q 误差跨一个多数量级，用对数纵轴。
    fwd=lambda u: np.log1p(np.maximum(u,0)/5); inv=lambda z: 5*np.expm1(z)
    fig,axes=plt.subplots(2,2,figsize=(TEXTWIDTH,2.45),sharex=True,constrained_layout=True)
    fig.get_layout_engine().set(h_pad=.02,w_pad=.03,hspace=.03,wspace=.05)
    for j,(probe,label) in enumerate(zip(probes,("Cat-Huber initialization","MeanCE initialization"))):
        for i in range(2):
            ax=axes[i,j]; ax.set_xscale("function",functions=(fwd,inv))
            ax.axvline(100,color="#9a9a9a",lw=.6,ls=(0,(3,2)),zorder=1)
        for m in ("cat_huber","cat_brier","mean_ce"):
            pts=probe["results"]["shifted"][m]; u=[q["update"] for q in pts]
            for i,key in enumerate(("q_mae_all","target_support_mass_all")):
                axes[i,j].plot(u,[q[key] for q in pts],label=NAMES[m],color=COLORS[m],lw=1.3,
                               marker=MARKERS[m],markersize=3.8,markeredgecolor="white",markeredgewidth=.5,
                               solid_joinstyle="round",zorder=3)
        axes[0,j].set_title(label); axes[1,j].set_xlabel("Critic updates on fixed data")
        axes[0,j].set_yscale("log"); axes[0,j].set_ylim(.12,10)
        axes[0,j].set_yticks([.2,.5,1,2,5]); axes[0,j].set_yticklabels(["0.2","0.5","1","2","5"])
        axes[0,j].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        axes[1,j].set_ylim(-.03,.65); axes[1,j].set_xlim(0,520)
        axes[1,j].set_xticks([0,5,25,100,400]); axes[1,j].set_xticklabels(["0","5","25","100","400"])
        axes[1,j].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0,0].set_ylabel(r"$|\widehat Q-y|$"); axes[1,0].set_ylabel(r"$p^\top m$")
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside upper center",ncol=3,frameon=False,handlelength=2.4,columnspacing=2)
    save(fig,"fixed_data_correction")

    # ---------------- 图：规则化固定数据探针汇总 ----------------
    # 规则见 docs/PROBE_RULE_BASED_2026-11-13.md；排除初始误差 <0.5 bin 的平凡实例。
    # (a) 各损失在各自最优学习率下的 Q 误差比（对手/CE，400 步）；(b) Adam 下 CE−Brier 重叠差距：全参数 vs 只训 trunk。
    RB=ROOT/"outputs/fixed_data_probe/rule_based"
    SGD_GRID=(0.01,0.03,0.1,0.3,1.0,3.0,10.0,30.0); ADAM_GRID=(1e-4,3e-4,1e-3,3e-3,1e-2)
    def rq(runs,opt,lr,m,u,key="q_mae",subset="all"):
        x=[row["all"][key] for r in runs if r["optimizer"]==opt and abs(r["lr"]-lr)<1e-12 and r["subset"]==subset
           and r["method"]==m for row in r["rows"] if row["update"]==u]
        x=[v for v in x if v is not None and np.isfinite(v)]
        return float(np.mean(x)) if len(x)==2 else np.inf
    inst=[]
    for f in sorted((RB/"ablation").glob("*.json")):
        record(f); d=json.loads(f.read_text()); ext=RB/"lr_extension"/f.name
        if ext.exists(): record(ext)
        runs=d["runs"]+(json.loads(ext.read_text())["runs"] if ext.exists() else [])
        if rq(runs,"adam",3e-4,"mean_ce",0)<.5: continue
        best=lambda opt,grid,m: min(rq(runs,opt,lr,m,400) for lr in grid)
        rec={"task":d["env"].split("/")[-1].replace("-v0","")}
        for opt,grid in (("sgd",SGD_GRID),("adam",ADAM_GRID)):
            ce=best(opt,grid,"mean_ce")
            for m in ("cat_huber","cat_brier"): rec[(opt,m)]=best(opt,grid,m)/ce
        gap=lambda sub: rq(runs,"adam",3e-4,"mean_ce",100,"overlap",sub)-rq(runs,"adam",3e-4,"cat_brier",100,"overlap",sub)
        rec["gap_all"],rec["gap_trunk"]=gap("all"),gap("trunk")
        inst.append(rec)
    TASK_MARK={"humanoid-walk":("o","Humanoid-Walk"),"humanoid-run":("s","Humanoid-Run"),"h1hand-slide":("^","H1-Slide")}
    OPT_COL={"sgd":"#1b7f79","adam":"#b0b0b0"}
    fig,axes=plt.subplots(1,2,figsize=(TEXTWIDTH,2.2),gridspec_kw={"width_ratios":[1.25,1]},constrained_layout=True)
    fig.get_layout_engine().set(wspace=.06,w_pad=.03)
    ax=axes[0]; rng=np.random.default_rng(0)
    for i,m in enumerate(("cat_huber","cat_brier")):
        for k,opt in enumerate(("sgd","adam")):
            x0=i+(k-.5)*.38; vals=[]
            for rec in inst:
                mk=TASK_MARK[rec["task"]][0]; v=rec[(opt,m)]; vals.append(v)
                ax.scatter(x0+rng.uniform(-.09,.09),v,s=12,marker=mk,facecolors=OPT_COL[opt] if opt=="sgd" else "white",
                           edgecolors=OPT_COL[opt] if opt=="sgd" else "#7a7a7a",linewidths=.6,zorder=3)
            ax.plot([x0-.14,x0+.14],[np.exp(np.mean(np.log(vals)))]*2,color="#222222",lw=1.4,zorder=4)
    ax.axhline(1,color="#555555",lw=.7,ls=(0,(3,2)),zorder=1)
    ax.set_yscale("log"); ax.set_ylim(.4,12); ax.set_yticks([.5,1,2,5,10]); ax.set_yticklabels(["0.5","1","2","5","10"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    style_cat(ax,["Cat-Huber\n/ MeanCE","Brier\n/ MeanCE"]); ax.set_xlim(-.6,1.6)
    ax.set_ylabel("Q-error ratio (tuned learning rates)"); ax.set_title(r"(a) Value correction ($>1$: CE better)")
    from matplotlib.lines import Line2D
    h=[Line2D([],[],ls="",marker="o",mfc=OPT_COL["sgd"],mec=OPT_COL["sgd"],ms=4),
       Line2D([],[],ls="",marker="o",mfc="white",mec="#7a7a7a",ms=4)]
    ax.legend(h,["SGD","Adam"],loc="upper right",fontsize=6.5,handletextpad=.2,borderpad=.3)
    ax=axes[1]
    for rec in inst:
        mk=TASK_MARK[rec["task"]][0]
        ax.scatter(rec["gap_all"],rec["gap_trunk"],s=13,marker=mk,facecolors="white",edgecolors=COLORS["mean_ce"],
                   linewidths=.7,zorder=3)
    ax.plot([-.25,.75],[-.25,.75],color="#999999",lw=.6,ls=(0,(3,2)),zorder=1)
    ax.axvline(.1,color="#cccccc",lw=.6,zorder=0); ax.axhline(.1,color="#cccccc",lw=.6,zorder=0)
    ax.set(xlim=(-.25,.75),ylim=(-.25,.75),xlabel="all parameters",ylabel="trunk only")
    ax.set_title(r"(b) CE$-$Brier overlap gap, Adam")
    ax.legend([Line2D([],[],ls="",marker=TASK_MARK[t][0],mfc="white",mec="#555555",ms=4) for t in TASK_MARK],
              [TASK_MARK[t][1] for t in TASK_MARK],loc="upper left",fontsize=6.3,handletextpad=.2,borderpad=.3)
    save(fig,"probe_summary")

    # ---------------- 图：附录 G 在线检验（服务器结果 + 本地 E1 参照，seeds 0–4） ----------------
    APPG=ROOT/"outputs/online_tests/results/curves.json"
    record(APPG); appg=json.loads(APPG.read_text())
    def appg_auc(stage,variant):
        return [r["auc_50k_500k"] for r in appg.values() if r["job"]["stage"]==stage and r["job"]["variant"]==variant]
    refs={}
    for f in ("outputs/factorial_e1_brier/takeoff_runs.csv","outputs/gradient_paths/takeoff_runs.csv"):
        for r in rows(f):  # 两个文件都含 MeanCE/Huber 的同一批 run，按 (方法, seed) 去重
            if int(r["seed"])<5: refs.setdefault(r["method"],{})[int(r["seed"])]=float(r["auc_50k_500k"])
    refs={m:[v[k] for k in sorted(v)] for m,v in refs.items()}
    fig,axes=plt.subplots(1,2,figsize=(TEXTWIDTH,2.3),gridspec_kw={"width_ratios":[1.55,1]},constrained_layout=True)
    fig.get_layout_engine().set(wspace=.05,w_pad=.03)
    ax=axes[0]
    split_groups=[("mean_ce",refs["mean_ce"],"Both-CE (MeanCE)"),("cat_brier",refs["cat_brier"],"Both-Brier (Brier)"),
                  ("split_brier_head_ce_trunk",appg_auc("appg-g1b-split","split_brier_head_ce_trunk"),"Shared-CE"),
                  ("split_ce_head_brier_trunk",appg_auc("appg-g1b-split","split_ce_head_brier_trunk"),"Output-CE"),
                  ("p2_split",refs["p2_split"],"Shared-Huber")]
    for i,(m,vals,_) in enumerate(split_groups):
        strip(ax,i,vals,COLORS[m])
        lo,hi=np.percentile(np.random.default_rng(0).choice(vals,(10000,len(vals))).mean(1),[2.5,97.5])
        errorbar(ax,i,{"estimate":float(np.mean(vals)),"ci95":[lo,hi]},COLORS[m],marker=MARKERS[m])
    style_cat(ax,[g[2] for g in split_groups],rot=20); ax.tick_params(axis="x",labelsize=7); ax.set_xlabel("head loss / trunk loss",labelpad=1)
    ax.set_ylabel("Early AUC, 50k--500k"); ax.set_title("(a) Head / trunk loss (Adam)"); ax.set_ylim(bottom=-10)
    ax=axes[1]
    for i,m in enumerate(("mean_ce","huber","cat_brier")):
        for k,(tag,lab) in enumerate((("c0p1","0.1"),("c10","10"))):
            vals=appg_auc(f"appg-g2-scale-{tag}",m); x0=i+(k-.5)*.36
            ax.scatter(x0+np.linspace(-.07,.07,len(vals)),vals,s=11,marker=MARKERS[m],
                       facecolors=COLORS[m] if k else "white",edgecolors=COLORS[m],linewidths=.7,zorder=3)
            ax.plot([x0-.12,x0+.12],[np.mean(vals)]*2,color=COLORS[m],lw=1.5,zorder=2)
    style_cat(ax,[NAMES[m] for m in ("mean_ce","huber","cat_brier")]); ax.set_xlim(-.6,2.6); ax.set_ylim(bottom=-10)
    ax.set_title(r"(b) Reward and support $\times c$ (Adam)")
    from matplotlib.lines import Line2D
    ax.legend([Line2D([],[],ls="",marker="o",mfc="white",mec="#555555",ms=4),Line2D([],[],ls="",marker="o",mfc="#555555",mec="#555555",ms=4)],
              ["$c=0.1$","$c=10$"],loc="upper right",fontsize=6.5,handletextpad=.2,borderpad=.3)
    save(fig,"online_tests")

    # ---------------- 图：动作排序（docs/ACTION_RANKING_2026-11-15.md） ----------------
    AR=ROOT/"outputs/action_ranking"
    def ar_load(sub):
        out={}
        for f in sorted((AR/sub).glob("*.json")):
            record(f); d=json.loads(f.read_text()); out[(d["env"],d["method"],d["seed"],d["step"])]=d
        return out
    own, shared, b500=ar_load("pilot"), ar_load("shared"), ar_load("brier_500k")
    H1T=(("h1hand-walk-v0","H1-Walk"),("h1hand-run-v0","H1-Run"),("h1hand-slide-v0","H1-Slide"))
    fig,axes=plt.subplots(1,3,figsize=(TEXTWIDTH,2.25),gridspec_kw={"width_ratios":[1.35,1,1.05]},constrained_layout=True)
    fig.get_layout_engine().set(wspace=.05,w_pad=.03)
    ax=axes[0]; ms=("huber","cat_huber","mean_ce","c51"); w=.19
    for i,(env,lab) in enumerate(H1T):
        for k,m in enumerate(ms):
            v=[own[(env,m,s,1_000_000)]["summary"]["tau"] for s in range(3) if (env,m,s,1_000_000) in own]
            if not v: continue
            x=i+(k-1.5)*w
            ax.bar(x,np.mean(v),width=w*.9,color=COLORS[m],alpha=.85,lw=0,zorder=2)
            ax.scatter([x]*len(v),v,s=6,color="#333333",zorder=3,linewidths=0)
    ax.axhline(0,color="#555555",lw=.6); ax.set_xticks(range(3)); ax.set_xticklabels([l for _,l in H1T])
    ax.grid(axis="x",visible=False); ax.tick_params(axis="x",length=0,top=False)
    ax.set_ylabel(r"Kendall $\tau$ between $Q$ and return"); ax.set_title("(a) Own policy, 1M")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=COLORS[m]) for m in ms],[NAMES[m] for m in ms],fontsize=6.2,ncol=2,loc="upper right",
              handlelength=1,columnspacing=.8,borderpad=.3)
    ax=axes[1]; M=np.full((4,4),np.nan)
    for i,m in enumerate(ms):
        for j,src in enumerate(ms):
            v=[x["tau"] for (e,mm,sd,st),d in shared.items() if mm==m for x in d["states"] if x["source"]==src and x["tau"]==x["tau"]]
            if v: M[i,j]=np.mean(v)
    im=ax.imshow(M,cmap="RdBu_r",vmin=-.16,vmax=.16)
    for i in range(4):
        for j in range(4):
            if np.isfinite(M[i,j]):
                ax.text(j,i,f"{M[i,j]:+.2f}",ha="center",va="center",fontsize=6.3,color="white" if abs(M[i,j])>.09 else "#222222")
    abbr={"huber":"Huber","cat_huber":"C-Hub","mean_ce":"MCE","c51":"C51"}
    ax.set_xticks(range(4)); ax.set_xticklabels([abbr[m] for m in ms],fontsize=6.2,rotation=35,ha="right")
    ax.set_yticks(range(4)); ax.set_yticklabels([abbr[m] for m in ms],fontsize=6.5)
    ax.set_xlabel("state source",labelpad=1); ax.set_ylabel("critic",labelpad=1); ax.grid(False)
    ax.tick_params(top=False,right=False,length=0); ax.set_title("(b) Shared states, 1M")
    ax=axes[2]; ms5=("huber","cat_huber","cat_brier","mean_ce","p1_ce_aux")
    for i,m in enumerate(ms5):
        v=[b500[("h1hand-slide-v0",m,s,500_000)]["summary"]["tau"] for s in range(5) if ("h1hand-slide-v0",m,s,500_000) in b500]
        strip(ax,i,v,COLORS[m])
        lo,hi=np.percentile(np.random.default_rng(0).choice(v,(10000,len(v))).mean(1),[2.5,97.5])
        errorbar(ax,i,{"estimate":float(np.mean(v)),"ci95":[lo,hi]},COLORS[m],marker=MARKERS[m])
    ax.axhline(0,color="#555555",lw=.6,ls=(0,(3,2)))
    style_cat(ax,[NAMES[m] for m in ms5],rot=30); ax.tick_params(axis="x",labelsize=6.6)
    ax.set_title("(c) H1-Slide, 500k")
    save(fig,"action_ranking")

    # ---------------- 学习曲线 ----------------
    cache_path=OUT/"learning_curve_data.json"
    if args.curves:
        cache={}
        for t in e0["tasks"]:
            stage=("confirmatory-core3" if t in ("dm_control/dog-run-v0","h1hand-pole-v0") else
                   "confirmatory-dmc3" if t.startswith("dm_control/") else "confirmatory-h1-3")
            cache[t]={}
            for m in METHODS+("cat_huber",):
                cache[t][m]=[]
                run_stage=(("factorial-e1-dmc-cat-huber-2m" if t.startswith("dm_control/") else "factorial-e1-h1-cat-huber-2m")
                           if m=="cat_huber" else stage)
                for seed in range(3):
                    dirs=[r for r in (ROOT/"outputs/runs").glob(f"{run_stage}__{t.replace('/','_')}__{m}__seed{seed}__*")
                          if (ROOT/"outputs/checkpoints"/r.name/"step_002000001.pt").is_file()]
                    if len(dirs)!=1: raise ValueError((t,m,seed,dirs))
                    run=dirs[0]; record(run/"config.json"); curve=curve_from_events(run)
                    assert 2_000_001 in curve
                    cache[t][m].append({"seed":seed,"run":str(run.relative_to(ROOT)),"curve":curve})
            print("curves",t,flush=True)
        cache_path.write_text(json.dumps(cache,indent=2))
    record(cache_path)
    cache=json.loads(cache_path.read_text())
    grid=list(range(100_000,2_000_001,100_000)); x=np.array(grid)/1e6
    panels=[]
    for t in e0["tasks"]:
        d={}
        for m in ("mse","huber","cat_huber","mean_ce","c51"):
            ys=np.array([[r["curve"][str(k)] for k in grid] for r in cache[t][m]])/1000
            mu,sd=ys.mean(0),ys.std(0,ddof=1); d[m]=(x,mu,mu-sd,mu+sd)
        panels.append((curve_title(t),d))
    curve_grid(panels,("mse","huber","cat_huber","mean_ce","c51"),"learning_curves","Steps (M)",ph=.66,gap=.34)
    (OUT/"assets_manifest.json").write_text(json.dumps({
        "generator":"scripts/build_paper_assets.py","sources_sha256":SOURCES,
        "figures":sorted(p.name for p in FIG.glob("*.pdf")),
        "tables":sorted(p.name for p in TAB.glob("*.tex")),
        "probe_overlap":"target_support_mass_all is dot(p, target), not mass on target support",
        "uncertainty":"training seeds; fixed selected tasks"},indent=2)+"\n")
    import build_paper_figures  # 正文结果图的统一版本，覆盖上面的旧版同名图
    build_paper_figures.main()
    print("Paper assets generated",flush=True)

if __name__=="__main__": main()
