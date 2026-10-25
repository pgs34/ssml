"""Reproduce the final operator and forecasting PNGs from frozen curve data."""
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
METHODS = ("solo", "dml", "td", "switokd", "ssml")
STYLE = {
    "solo": dict(color="#555555", linestyle="-", linewidth=1.8),
    "dml": dict(color="#DD8452", linestyle=":", linewidth=2.0),
    "td": dict(color="#8172B3", linestyle="-.", linewidth=1.8),
    "switokd": dict(color="#1baf7a", linestyle=(0, (4, 1, 1, 1)), linewidth=1.8),
    "ssml": dict(color="#4C72B0", linestyle="--", linewidth=1.8),
}
LABEL = dict(solo="Solo", dml="DML", td="TD-KD", switokd="SwitOKD", ssml="SSML (Ours)")
CONFIG = {
    "operator": dict(
        source=REV / "final_results/figures/operator_curves.csv",
        # Pixel-space spine boxes measured from the actual supplied PNG.
        boxes=[(148,63,650,245),(787,63,1289,245),(148,377,650,559),(787,377,1289,559)],
        datasets=("burgers", "darcy"), titles=("Burgers 1D", "Darcy 2D"), models=("FNO", "DeepONet"),
        epoch_range=(200,1000), xticks=[200,400,600,800,1000], xlim=(160,1040), ylabel="Relative L2 Error",
        views={
            ("burgers","FNO"): ((.00,.225),[.05,.10,.15,.20],"%.2f"),
            ("burgers","DeepONet"): ((.10,.36),[.12,.18,.24,.30,.36],"%.2f"),
            ("darcy","FNO"): ((.08,.22),[.09,.12,.15,.18,.21],"%.2f"),
            ("darcy","DeepONet"): ((.17,.55),[.20,.30,.40,.50],"%.2f"),
        }),
    "timeseries": dict(
        source=REV / "final_results/figures/timeseries_curves.csv",
        boxes=[(167,62,655,246),(805,62,1293,246),(167,376,655,560),(805,376,1293,560)],
        datasets=("ETTh1", "Weather"), titles=("ETTh1", "Weather"), models=("PatchTST", "TSMixer"),
        epoch_range=(1,100), xticks=[0,25,50,75,100], xlim=(-4,104), ylabel="Test MSE",
        views={
            ("ETTh1","PatchTST"): ((.425,.570),[.44,.48,.52,.56],"%.3f"),
            ("ETTh1","TSMixer"): ((.465,.620),[.48,.52,.56,.60],"%.3f"),
            ("Weather","PatchTST"): ((.150,.192),[.15,.16,.17,.18,.19],"%.2f"),
            ("Weather","TSMixer"): ((.158,.188),[.160,.168,.176,.184],"%.3f"),
        }),
}
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
    "axes.titlesize":12, "axes.labelsize":12, "xtick.labelsize":11,
    "ytick.labelsize":11, "axes.linewidth":.8})
reports = []
for kind, cfg in CONFIG.items():
    width, height = {'operator': (1322, 785), 'timeseries': (1323, 786)}[kind]
    data = pd.read_csv(cfg["source"])
    data = data[data.method.isin(METHODS) & data.epoch.between(*cfg["epoch_range"])].copy()
    assert data.n.eq(5).all()
    fig = plt.figure(figsize=(width/200, height/200))
    offscale = []
    for index, box in enumerate(cfg["boxes"]):
        row, col = divmod(index,2)
        dataset, model = cfg["datasets"][row], cfg["models"][col]
        left, top, right, bottom = box
        ax = fig.add_axes([left/width, 1-bottom/height, (right-left)/width, (bottom-top)/height])
        limits, ticks, fmt = cfg["views"][dataset,model]
        warmup = {}
        for method in METHODS:
            group = data[(data.dataset==dataset)&(data.architecture==model)&(data.method==method)].sort_values("epoch")
            assert group.epoch.tolist()==list(range(cfg["epoch_range"][0],cfg["epoch_range"][1]+1))
            x,y,sd=group.epoch.to_numpy(),group["mean"].to_numpy(),group.sample_sd.to_numpy()
            ax.fill_between(x,y-sd,y+sd,color=STYLE[method]["color"],alpha=.12,linewidth=0,zorder=1)
            ax.plot(x,y,**STYLE[method],zorder=2)
            high=group[group["mean"]>limits[1]]
            assert not (group["mean"]<limits[0]).any()
            if not high.empty:
                assert kind=="operator"
                ax.scatter(high.epoch,[limits[1]]*len(high),marker="^",s=15,
                           color=STYLE[method]["color"],zorder=5,clip_on=False)
                offscale.append(dict(dataset=dataset,model=model,method=method,
                    epochs=high.epoch.tolist(),mean_max=float(high["mean"].max())))
            if kind=="timeseries":
                assert (y-sd).min()>=limits[0] and (y+sd).max()<=limits[1]
                warmup[method]=np.column_stack([y[:5],sd[:5]])
        if kind=="timeseries":
            for method in ("dml","td","switokd"):
                assert np.array_equal(warmup[method],warmup["ssml"])
            ax.axvline(5.5,color="#999999",linestyle="-.",linewidth=1,alpha=.8,zorder=0)
        ax.set(title=f"{cfg['titles'][row]} · {model}",xlim=cfg["xlim"],ylim=limits,
               xticks=cfg["xticks"],yticks=ticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        if col==0:
            ax.set_ylabel(cfg["ylabel"],fontsize=11 if kind=="operator" else 12)
        if row==1:
            ax.set_xlabel("Epoch")
        ax.grid(True,alpha=.25,linewidth=.7)
        ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([0],[0],**STYLE[m],label=LABEL[m]) for m in METHODS],
               loc="lower center",bbox_to_anchor=(.50,.0),ncol=3,frameon=False,
               handlelength=2.0,columnspacing=1.3,fontsize=11)
    target=OUTPUT / f"curves_{kind}.png"
    assert not target.exists()
    fig.savefig(target,dpi=400,facecolor="white")
    plt.close(fig)
    assert Image.open(target).size==(width*2,height*2)
