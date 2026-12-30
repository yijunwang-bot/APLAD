"""Plot exported six-arm NAVSIM metrics with the same validation protocol."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser()
    p.add_argument("csv",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with a.csv.open(newline="") as f:
        rows=list(csv.DictReader(f))
    arms=["P","F","F_box01","R","D","M"]
    names=["Planning on new data","Full supervision","Full + box weight 0.1",
           "Planning + random task","Planning + detection","Planning + BEV semantics"]
    colors=["#252525","#c43c39","#9472b5","#dc8100","#2675b9","#00866c"]
    metrics=[("ade","Planning ADE (m) - lower is better"),("fde","Planning FDE (m) - lower is better"),
             ("miou","Static foreground mIoU (%) - higher is better"),("recall","Vehicle recall (%) - higher is better")]
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axs=plt.subplots(2,2,figsize=(12.5,8.2),layout="constrained")
    for ax,(key,title) in zip(axs.flat,metrics):
        for i,(arm,name,c) in enumerate(zip(arms,names,colors)):
            r=sorted([x for x in rows if x["arm"]==arm],key=lambda x:int(x["round"]))
            x=[int(t["round"]) for t in r]
            y=[float(t[key])*(100 if key in ("miou","recall") else 1) for t in r]
            ax.plot(x,y,color=c,label=name,lw=1.9,ls="--" if i<3 else "-",marker="o",ms=3)
        ax.set(title=title,xlabel="Cumulative update round",xticks=[1,5,10,15,17],xlim=(.7,17.3))
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("TransFuser | Partial labels across 17 cumulative updates",fontsize=17)
    handles,labels=axs.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.035),ncol=3,frameon=False)
    fig.get_layout_engine().set(rect=(0,.14,1,.81))
    fig.text(.5,.012,"Fixed independent validation: 9,303 windows | Seed 42 | All groups retain 20k fully-labelled initial samples",ha="center",fontsize=9,color="#555")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out.with_suffix(".png"),dpi=180)
    fig.savefig(a.out.with_suffix(".svg"))
    print(a.out)


if __name__=="__main__":
    main()
