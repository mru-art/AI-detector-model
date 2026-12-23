"""Teach the saved model one new folder, without reading the old datasets.

    1. put the images in  dataset/ai/<generator>/
    2. python add_generator.py <generator>"""
import argparse

from scram_cl import CLConfig, ContinualLearner, add_generator
from data_pipeline import settings as S

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("folder", help="folder name under dataset/ai, dataset/mixed or dataset/real")
ap.add_argument("--dataset", default=None)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--num_workers", type=int, default=2)
ap.add_argument("--memory", type=int, default=600)
ap.add_argument("--replay_per_epoch", type=int, default=0)
ap.add_argument("--kd_lambda", type=float, default=0.0)


def main():
    a = ap.parse_args()
    S.configure(dataset_dir=a.dataset)
    if not (S.OUT / "cl" / "state.json").exists():
        raise SystemExit("No trained model yet. Run  python run_cl.py  first.")
    cfg = CLConfig(epochs_per_experience=a.epochs, batch_size=a.batch_size, num_workers=a.num_workers,
                   memory_per_experience=a.memory, replay_per_epoch=a.replay_per_epoch, kd_lambda=a.kd_lambda)
    learner = ContinualLearner(S.OUT / "cl", cfg)
    add_generator(learner, a.folder)
    learner.report()


if __name__ == "__main__":
    main()
