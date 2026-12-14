"""Deterministic raw-motion corruptions for the 1,376 Bafa recording IDs."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.c3d import read_c3d_zip_member
from src.data.umons import parse_kinect
from src.features.biomechanics import extract_pose_features


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"mbsa/results/robustness"
CONDITIONS={
    "coordinate_noise_10mm":(.010,0,0),
    "coordinate_noise_25mm":(.025,0,0),
    "coordinate_noise_50mm":(.050,0,0),
    "missing_joints_10pct":(0,.10,0),
    "missing_joints_20pct":(0,.20,0),
    "missing_joints_30pct":(0,.30,0),
    "missing_frames_10pct":(0,0,.10),
    "missing_frames_20pct":(0,0,.20),
    "combined_moderate":(.025,.20,.10),
}


def rng_for(sample, sensor, condition):
    digest=hashlib.sha256(f"MBSA-20261129|{sample}|{sensor}|{condition}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8],"little"))


def corrupt(pose, sample, condition):
    noise,missing_joint,missing_frame=CONDITIONS[condition]
    rng=rng_for(sample,pose["sensor_id"],condition)
    result=dict(pose)
    coords=np.asarray(pose["coords"]).copy()
    valid=np.asarray(pose["joint_valid"]).copy()
    t=np.asarray(pose["frame_timestamps"]).copy()
    if noise:
        coords += rng.normal(0,noise,coords.shape).astype(coords.dtype)*valid[...,None]
    if missing_joint:
        count=max(1,round(missing_joint*coords.shape[1]))
        deleted=rng.choice(coords.shape[1],count,replace=False)
        valid[:,deleted]=False
        coords[:,deleted]=0
    if missing_frame:
        keep=rng.random(len(t))>=missing_frame
        keep[0]=keep[-1]=True
        assert keep.sum()>=3
        coords=coords[keep];valid=valid[keep];t=t[keep]
    result.update(coords=coords,joint_valid=valid,frame_timestamps=t)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cohort=pd.read_parquet(ROOT/"data_manifests/umons_pang2025_cohort.parquet")
    assert len(cohort)==1376
    rows=[];manifest=[]
    with zipfile.ZipFile(ROOT/"data_raw/UMONS-TAICHI/Segmented_Kinect.zip") as kz, zipfile.ZipFile(ROOT/"data_raw/UMONS-TAICHI/Segmented_C3D.zip") as qz:
        for index,row in enumerate(cohort.itertuples(index=False),1):
            sample=row.sample_id
            k=parse_kinect(kz.read(f"Segmented_Kinect/{sample}.txt"))
            q=read_c3d_zip_member(qz,f"Segmented_C3D/{sample}.c3d")
            for condition,(noise,joint,frame) in CONDITIONS.items():
                kc=corrupt(k,sample,condition)
                qc=corrupt(q,sample,condition)
                kf=extract_pose_features(kc)
                qf=extract_pose_features(qc)
                record={"sample_id":sample,"participant_id":row.participant_id,
                        "gesture_id":row.gesture_id,"condition":condition}
                record.update({"k__"+key:value for key,value in kf.items()})
                record.update({"q__"+key:value for key,value in qf.items()})
                rows.append(record)
                manifest.append({"sample_id":sample,"condition":condition,
                                 "coordinate_noise_sd_m":noise,"missing_joint_fraction":joint,
                                 "missing_frame_fraction":frame,
                                 "kinect_seed":int.from_bytes(hashlib.sha256(f"MBSA-20261129|{sample}|kinect|{condition}".encode()).digest()[:8],"little"),
                                 "qualisys_seed":int.from_bytes(hashlib.sha256(f"MBSA-20261129|{sample}|qualisys|{condition}".encode()).digest()[:8],"little")})
            if index%100==0:
                print(index,"/ 1376",flush=True)
    frame=pd.DataFrame(rows)
    assert len(frame)==1376*len(CONDITIONS)
    frame.to_parquet(OUT/"corrupted_feature_bank.parquet",index=False)
    pd.DataFrame(manifest).to_csv(OUT/"corruption_manifest.csv",index=False)
    (OUT/"corruption_protocol.json").write_text(json.dumps({"seed_rule":"SHA256(MBSA-20261129|sample|sensor|condition), first 64 bits little-endian",
       "coordinate_noise":"independent isotropic Gaussian SD in meters, applied to valid coordinates",
       "missing_joints":"fixed random joints/markers missing for whole recording",
       "missing_frames":"independent random frame deletion with endpoints retained; timestamps retained",
       "combined":"25 mm noise + 20% joints + 10% frames; same condition for both sensors",
       "input_file":"original downloaded Kinect and C3D ZIP archives", "conditions":CONDITIONS},indent=2)+"\n")
    print("saved",len(frame),"corrupted feature rows",flush=True)


if __name__=="__main__":
    main()
