"""Generate the comparison plot from CSV/JSON, using fixed model names."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = Path("results/ssl")
rows = list(csv.DictReader((path/"metrics.csv").open()))
base, fused = [json.loads((path/f"{k}.json").read_text())["results"] for k in ["ckks","fused"]]
navy, teal, orange, ink, grey = "#345477", "#047a70", "#b45227", "#112c40", "#506577"
plt.rcParams.update({"font.size":10, "text.color":ink, "xtick.color":grey, "ytick.color":ink,
                     "axes.labelcolor":grey, "font.family":"DejaVu Sans"})
fig, axes = plt.subplots(1,2,figsize=(12.2,4.85))
fig.subplots_adjust(left=.148,right=.965,bottom=.22,top=.71,wspace=.88)
fig.text(.028,.91,"Locating partially spoofed speech on CPU",weight="bold",size=18)
fig.text(.028,.848,"20 ms decisions   /   Frozen wav2vec 2.0 and train-only projection   /   Sampled PartialSpoof v1.2",color=grey,size=10.8)
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e3e9ed",lw=.8)
    ax.set_ylim(5.6,-.6)

def plot(ax, names, values, colors, labels, title, limit):
    ax.set_title(title,loc="left",size=11.7,weight="bold",pad=12,color=ink)
    ax.barh(range(len(names)),values,color=colors,height=.56)
    ax.set_yticks(range(len(names)),names)
    ax.set_xlim(0,limit)
    for i, (v, label) in enumerate(zip(values,labels)):
        ax.text(v+.025*limit,i,label,va="center",ha="left",color=colors[i],weight="bold",size=9.5)

vals = [100*np.mean([float(r["eer"]) for r in rows if r["model"]==key])
        for key in ["p2","tuned2","box31","linear","quadratic","relu_ctx"]]
plot(axes[0], ["Fitted degree 2","Fine-tuned","31-frame mean","Linear context","Quadratic context","ReLU + context"],
     vals, [navy]*4+[teal,orange], [f"{v:.2f}" for v in vals], "Frame EER (%)   ↓",31)
keys = [(base,"independent"),(base,"shared"),(base,"packed12"),(base,"complex"),(fused,"shared"),(fused,"complex")]
vals = [d[k]["server_ms"]["median"] for d,k in keys]
plot(axes[1], ["Independent","Reuse","Reuse + SIMD","Complex head","Fused frame + reuse","Both stages fused"],
     vals,[navy]*4+["#53818b",teal],[f"{v:.1f}" for v in vals],"CKKS server time (ms / block)   ↓",210)
fig.text(.028,.088,"2,048 eval utterances, mean of 3 seeds. ReLU is a plaintext reference.",size=9.4,color=grey)
fig.text(.028,.043,"Timings use the same quadratic model. Median of 45 runs per schedule on Apple M4, excluding client and network time.",size=9.4,color=grey)
fig.savefig("results/comparison.png",dpi=165)
