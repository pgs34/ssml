"""Reproduce the final classification PNG without editing manuscript text."""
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
METHODS=("solo","dml","td","switokd","smkd_p","ssml")
DATASETS=("cifar10","cifar100")
MODELS=("CNN","MLP")
STYLE={
    "solo":dict(color="#555555",linestyle="-",linewidth=1.8),
    "dml":dict(color="#DD8452",linestyle=":",linewidth=2.),
    "td":dict(color="#8172B3",linestyle="-.",linewidth=1.8),
    "switokd":dict(color="#1baf7a",linestyle=(0,(4,1,1,1)),linewidth=1.8),
    "smkd_p":dict(color="#e34948",linestyle=(0,(2,1)),linewidth=1.8),
    "ssml":dict(color="#4C72B0",linestyle="--",linewidth=1.8),
}
LABEL=dict(solo="Solo",dml="DML",td="TD-KD",switokd="SwitOKD",smkd_p="SMKD-P",ssml="SSML (Ours)")
curves=pd.read_csv(REV/"final_results/figures/classification_curves.csv")
# Same native panel geometry/type scale as R1 PDF page 18 (1322 x 786 pixels).
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":12,
    "axes.labelsize":12,"xtick.labelsize":11,"ytick.labelsize":11})
width,height=1322,786
fig=plt.figure(figsize=(width/200,height/200))
boxes=[(148,62,650,246),(787,62,1289,246),(148,376,650,560),(787,376,1289,560)]
panel_checks=[]
for index,box in enumerate(boxes):
    row,col=divmod(index,2)
    dataset,model=DATASETS[row],MODELS[col]
    left,top,right,bottom=box
    ax=fig.add_axes([left/width,1-bottom/height,(right-left)/width,(bottom-top)/height])
    subset=curves[(curves.dataset==dataset)&(curves.architecture==model)]
    low=float((subset["mean"]-subset.sample_sd).min())
    high=float((subset["mean"]+subset.sample_sd).max())
    padding=.04*(high-low)
    limits=(low-padding,high+padding)
    for method in METHODS:
        group=subset[subset.method==method].sort_values("epoch")
        x,y,sd=group.epoch.to_numpy(),group["mean"].to_numpy(),group.sample_sd.to_numpy()
        ax.fill_between(x,y-sd,y+sd,color=STYLE[method]["color"],alpha=.12,linewidth=0,zorder=1)
        ax.plot(x,y,**STYLE[method],zorder=2)
    ax.set(title=f"{'CIFAR-10' if row==0 else 'CIFAR-100'} · {model}",
           xlim=(-100,2100),ylim=limits,xticks=[0,500,1000,1500,2000])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    if col==0:
        ax.set_ylabel("Top-1 Accuracy",fontsize=11)
    if row==1:
        ax.set_xlabel("Epoch")
    ax.grid(True,alpha=.25,linewidth=.7)
    ax.set_axisbelow(True)
    panel_checks.append(dict(dataset=dataset,architecture=model,displayed_y_limits=list(limits),
                             all_means_and_sample_sd_bands_inside_view=True))
fig.legend(handles=[Line2D([0],[0],**STYLE[m],label=LABEL[m]) for m in METHODS],
    loc="lower center",bbox_to_anchor=(.5,0),ncol=3,frameon=False,fontsize=11,
    handlelength=2,columnspacing=1.3)
png=OUTPUT/"curves_image.png"
assert not png.exists()
fig.savefig(png,dpi=400,facecolor="white")
plt.close(fig)
