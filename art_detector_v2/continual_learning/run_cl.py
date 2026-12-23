"""CONTINUAL training: one experience per AI label, with a replay buffer that grows with every label.

    python run_cl.py                      learn every label in dataset/ that isn't learned yet
    python run_cl.py --order flux,sora    learn these first
Run it again after an interruption or after adding folders; learned labels are skipped."""
import argparse

from scram_cl import CLConfig, ContinualLearner
from data_pipeline import settings as S
from data_pipeline.local import ai_label, prepare, summary

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dataset", default=None)
ap.add_argument("--task", choices=["binary", "multiclass"], default="binary")
ap.add_argument("--order", default="")
ap.add_argument("--epochs", type=int, default=2, help="epochs per experience")
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--num_workers", type=int, default=2)
ap.add_argument("--memory", type=int, default=600, help="images each experience adds to the replay buffer")
ap.add_argument("--replay_per_epoch", type=int, default=0, help="0 = the whole buffer")
ap.add_argument("--kd_lambda", type=float, default=0.0, help="add distillation (0 = plain replay)")
ap.add_argument("--max_per_class", type=int, default=6000)
ap.add_argument("--no-pretrained", action="store_true", help="only for testing the code")


def main():
    a = ap.parse_args()
    S.configure(dataset_dir=a.dataset, max_per_class=a.max_per_class)
    cfg = CLConfig(task=a.task, epochs_per_experience=a.epochs, batch_size=a.batch_size, num_workers=a.num_workers,
                   memory_per_experience=a.memory, replay_per_epoch=a.replay_per_epoch, kd_lambda=a.kd_lambda,
                   pretrained=not a.no_pretrained)
    learner = ContinualLearner(S.OUT / "cl", cfg)
    prepare()
    summary()
    learner.learn(order=[ai_label(x) for x in a.order.split(",") if x.strip()])
    learner.report()


if __name__ == "__main__":
    main()
