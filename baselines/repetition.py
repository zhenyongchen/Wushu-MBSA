"""Separate within-recording statistics from across-repetition consistency."""
import warnings
import numpy as np


def aggregate(frame,ids,columns,mode,gestures=range(1,14)):
    output=[];coverage=[]
    for subject in ids:
        blocks=[];present=[]
        for gesture in gestures:
            rows=frame.loc[(frame.participant_id==subject)&(frame.gesture_id==gesture)]
            values=rows[columns].to_numpy(float)
            present.append(len(values)>0)
            if len(values):
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',message='All-NaN slice encountered')
                    median=np.nanmedian(values,axis=0)
                    mad=1.4826*np.nanmedian(abs(values-median),axis=0)
                    iqr=np.nanquantile(values,.75,axis=0)-np.nanquantile(values,.25,axis=0)
            else:
                median=mad=iqr=np.full(len(columns),np.nan)
            if mode=='median':block=median
            elif mode=='median_mad':block=np.r_[median,mad]
            elif mode=='median_iqr':block=np.r_[median,iqr]
            elif mode=='temporal_stats':block=median
            elif mode=='temporal_stats_consistency':block=np.r_[median,mad,iqr]
            else:raise ValueError(mode)
            blocks.append(block)
        output.append(np.concatenate(blocks));coverage.append(present)
    return np.asarray(output,float),np.asarray(coverage,bool)
