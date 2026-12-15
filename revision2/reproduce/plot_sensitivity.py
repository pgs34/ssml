"""Reproduce the final sensitivity PNG from the audited two-seed summaries."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / "revision2"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
OUTPUT = parser.parse_args().output_dir.resolve()
OUTPUT.mkdir(parents=True, exist_ok=True)
data=json.loads((REV/"final_results/sensitivity/verified_data.json").read_text())
summary={(r["dataset"],r["tau"],r["warmup"],r["branch"]):r for r in data["summary"]}
TABLE_BRANCHES=("PatchTST","TSMixer","Avg")
TAUS=(0.,.0025,.005,.01,.02)
WARMUPS=(0,2,5,10,20)
# Native plotting, with the layout and numeric x-axis of submitted R1 Figure 5.
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "axes.titlesize":12,"axes.labelsize":12,"xtick.labelsize":11,"ytick.labelsize":11})
width,height=1324,786
fig=plt.figure(figsize=(width/200,height/200))
styles={"PatchTST":dict(color="#1f77b4",marker="o",linestyle="-"),
        "TSMixer":dict(color="#ff7f0e",marker="s",linestyle="-")}
boxes=[(167,62,655,218),(815,62,1304,218),(167,407,655,563),(815,407,1304,563)]
figure_points=[]
for index,box in enumerate(boxes):
    row,col=divmod(index,2)
    dataset=("ETTh1","Weather")[row]
    sweep=("tau","warmup")[col]
    values=TAUS if sweep=="tau" else WARMUPS
    left,top,right,bottom=box
    ax=fig.add_axes([left/width,1-bottom/height,(right-left)/width,(bottom-top)/height])
    limits,ticks=((.432,.530),[.450,.475,.500,.525]) if row==0 else ((.165,.198),[.170,.180,.190])
    for branch in TABLE_BRANCHES[:2]:
        selected=[summary[dataset,v,5,branch] if sweep=="tau" else summary[dataset,.005,v,branch] for v in values]
        y=np.array([r["last10_mse_mean"] for r in selected])
        sd=np.array([r["last10_mse_sample_sd"] for r in selected])
        assert (y-sd).min()>=limits[0] and (y+sd).max()<=limits[1]
        ax.fill_between(values,y-sd,y+sd,color=styles[branch]["color"],alpha=.16,linewidth=0)
        ax.plot(values,y,**styles[branch],linewidth=1.8,markersize=4)
        figure_points.extend(dict(dataset=dataset,sweep=sweep,setting=v,branch=branch,mean=float(m),sample_sd=float(s)) for v,m,s in zip(values,y,sd))
    ax.axvline(.005 if col==0 else 5,color="#777777",linestyle=":",linewidth=1)
    ax.set_title(dataset)
    ax.set_ylim(limits)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    if col==0:
        ax.set_xlim(-.001,.021)
        ax.set_xticks([0,.005,.010,.015,.020])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_xlabel(r"margin $\tau$")
        ax.set_ylabel("Last-10-epoch MSE",fontsize=9)
    else:
        ax.set_xlim(-1,21)
        ax.set_xticks([0,5,10,15,20])
        ax.set_xlabel(r"warmup length $T_{\mathrm{warmup}}$")
    ax.grid(True,alpha=.25,linewidth=.7)
    ax.set_axisbelow(True)
fig.legend(handles=[Line2D([0],[0],**styles[b],linewidth=1.8,markersize=4,label=b) for b in TABLE_BRANCHES[:2]],
           loc="lower center",bbox_to_anchor=(.5,.0),ncol=2,frameon=False,fontsize=11)
png=OUTPUT/"sensitivity_forecasting.png"
assert not png.exists()
fig.savefig(png,dpi=400,facecolor="white")
plt.close(fig)
