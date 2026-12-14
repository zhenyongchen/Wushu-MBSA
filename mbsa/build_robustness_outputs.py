"""Table 4 and Figure 7 from completed common-corruption predictions."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from mbsa.build_initial_tables import export
from mbsa.build_verified_figures import save


def main():
    source=pd.read_csv("mbsa/results/robustness/condition_metrics.csv")
    assert set(source.model)=={"concatenation","kinect","qualisys"}
    assert source.condition.nunique()==10 and len(source)==30
    export(source.sort_values(["model","condition"]),"table4_raw_motion_robustness")
    families=[("Coordinate noise (mm)","coordinate_noise_",[0,10,25,50],"mm"),
              ("Missing joints (%)","missing_joints_",[0,10,20,30],"pct"),
              ("Missing frames (%)","missing_frames_",[0,10,20],"pct")]
    names={"concatenation":"Wushu-MBSA","kinect":"Kinect only","qualisys":"Qualisys only"}
    colors={"concatenation":"#267b78","kinect":"#7d8e9b","qualisys":"#a46c79"}
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.3),layout="constrained")
    for ax,(title,prefix,levels,suffix) in zip(axes,families):
        for model in names:
            values=[]
            for level in levels:
                condition="clean" if level==0 else f"{prefix}{level}{suffix}"
                row=source[(source.model==model)&(source.condition==condition)]
                assert len(row)==1,condition
                values.append(float(row.MAE.iloc[0]))
            ax.plot(levels,values,marker="o",label=names[model],color=colors[model])
        ax.set(xlabel=title,ylabel="Practitioner MAE (rating points)")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Raw-motion degradation with clean-trained predictors; same corruption IDs")
    save(fig,"figure7_raw_motion_robustness")
    print("Table 4 and Figure 7 generated")


if __name__=="__main__":
    main()
