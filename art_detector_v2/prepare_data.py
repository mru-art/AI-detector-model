"""Check and prepare dataset/ without training:   python prepare_data.py"""
import argparse

from data_pipeline import settings as S
from data_pipeline.local import prepare, summary

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--dataset", default=None, help="default: art_detector_v2/dataset")
ap.add_argument("--max_per_class", type=int, default=6000)

if __name__ == "__main__":
    a = ap.parse_args()
    S.configure(dataset_dir=a.dataset, max_per_class=a.max_per_class)
    prepare()
    summary()
