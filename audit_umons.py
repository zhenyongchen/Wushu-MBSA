import argparse
from src.data.manifest import build_manifest

parser = argparse.ArgumentParser()
parser.add_argument("--dataset-dir", default="data_raw/UMONS-TAICHI")
parser.add_argument("--output", default="data_manifests/umons_sequences.parquet")
args = parser.parse_args()
print(build_manifest(args.dataset_dir, args.output))
