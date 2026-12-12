# Count unstable ReLUs per layer for one trained model.
#
# For every ReLU, the bounds [l, u] on its input over the eps ball put it in one of three states:
#   active   (l >= 0): always on
#   inactive (u <= 0): always off
#   unstable (l < 0 < u): could be either, so a verifier has to relax it (CROWN) or split it (BaB)
#
# Two kinds of bounds are reported:
#   IBP   - what the IBP term of the training loss sees. Computed for all --end_idx images.
#   CROWN - the intermediate bounds CROWN builds for itself, as in verify.py. Slower, one image at a
#           time, so it is only done for the first CROWN_N images (environment variable, default 0).
#
# Run from the repo folder, e.g.
# CROWN_N=200 python reproduction/unstable_relus.py --config=config/cifar_2_255.json --model=cnn \
#     --load model_cifar_ccibp/cnn_fast_1790529581_ckpt_last --end_idx 1000

import copy
import os
import sys
import torch

sys.path.insert(0, os.getcwd())

from argparser import parse_args
from certified import get_C
from config import load_config
from datasets import load_data
from utils import compute_perturbation, prepare_model, set_seed
from auto_LiRPA import BoundedModule
from auto_LiRPA.bound_ops import BoundRelu
from auto_LiRPA.utils import logger

CROWN_N = int(os.environ.get("CROWN_N", "0"))


class LayerStats:
    """Running sums for one ReLU layer, added up over images."""

    def __init__(self):
        self.neurons = 0        # ReLUs seen in total (images x layer size)
        self.layer_size = 0     # ReLUs in this layer for one image
        self.unstable = 0
        self.active = 0
        self.inactive = 0
        self.width_sum = 0.0    # sum of (u - l) over unstable ReLUs
        self.neg_lu_sum = 0.0   # sum of (-l * u) over unstable ReLUs: twice the area of CROWN's triangle

    def update(self, lower, upper):
        lower, upper = lower.double(), upper.double()
        unstable = (lower < 0) & (upper > 0)
        active = lower >= 0
        inactive = (upper <= 0) & (lower < 0)
        self.neurons += lower.numel()
        self.layer_size = lower[0].numel()
        self.unstable += int(unstable.sum())
        self.active += int(active.sum())
        self.inactive += int(inactive.sum())
        self.width_sum += float(((upper - lower) * unstable).sum())
        self.neg_lu_sum += float(((-lower * upper) * unstable).sum())
        # unstable ReLUs per image in this layer, to build a per-image total
        return unstable.flatten(1).sum(dim=1).cpu()


def collect(relu_nodes, stats, n_keep):
    """Read the bounds auto_LiRPA left on each ReLU's input node. Returns unstable count per image."""
    per_image = 0
    for node, st in zip(relu_nodes, stats):
        lower, upper = node.inputs[0].lower[:n_keep], node.inputs[0].upper[:n_keep]
        per_image = per_image + st.update(lower, upper)
    return per_image


def report(title, stats, per_image, n_images):
    print()
    print(f"{title}: {n_images} images")
    header = (f"{'layer':>7} {'size':>7} | {'unstable %':>10} {'active %':>9} {'inactive %':>10} | "
              f"{'unstable/img':>12} {'mean width':>10} {'mean -l*u':>10}")
    print(header)
    print("-" * len(header))

    def row(name, size, neurons, unstable, active, inactive, width_sum, neg_lu_sum):
        u = max(unstable, 1)
        print(f"{name:>7} {size:7d} | {100 * unstable / neurons:10.3f} {100 * active / neurons:9.3f} "
              f"{100 * inactive / neurons:10.3f} | {unstable / n_images:12.1f} {width_sum / u:10.4f} "
              f"{neg_lu_sum / u:10.5f}")

    for i, st in enumerate(stats):
        assert st.unstable + st.active + st.inactive == st.neurons, "the three states must cover every ReLU"
        row(f"relu{i + 1}", st.layer_size, st.neurons, st.unstable, st.active, st.inactive,
            st.width_sum, st.neg_lu_sum)
    print("-" * len(header))
    row("all", sum(s.layer_size for s in stats), sum(s.neurons for s in stats),
        sum(s.unstable for s in stats), sum(s.active for s in stats), sum(s.inactive for s in stats),
        sum(s.width_sum for s in stats), sum(s.neg_lu_sum for s in stats))
    per_image = per_image.double()
    print(f"unstable ReLUs per image: mean {per_image.mean():.1f}, median {per_image.median():.1f}, "
          f"min {per_image.min():.0f}, max {per_image.max():.0f}")
    print(f"sum of -l*u per image (total relaxation looseness): "
          f"{sum(s.neg_lu_sum for s in stats) / n_images:.3f}")


def main(args):
    config = load_config(args.config)
    set_seed(args.seed or config["seed"])

    model_ori, _, _, _ = prepare_model(args, logger, config)
    model_ori.eval()
    model_ori.to(args.device)
    batch_size = args.batch_size or config["batch_size"]
    dummy_input, _, test_data = load_data(args, config["data"], batch_size, batch_size, aug=False)
    model_lirpa = BoundedModule(
        copy.deepcopy(model_ori), dummy_input, bound_opts=config["bound_params"]["bound_opts"],
        custom_ops={}, device=args.device)
    model_lirpa.eval()
    relu_nodes = [m for m in model_lirpa._modules.values() if isinstance(m, BoundRelu)]

    eps = args.eps or config["bound_params"]["eps"]
    data_max, data_min, std = test_data.data_max, test_data.data_min, test_data.std
    dev = args.device
    n_total = args.end_idx if args.end_idx != -1 else float("inf")

    ibp_stats = [LayerStats() for _ in relu_nodes]
    crown_stats = [LayerStats() for _ in relu_nodes]
    ibp_per_image, crown_per_image = [], []
    crown_looser = 0   # ReLUs where CROWN's bound is looser than IBP's
    n_seen, n_crown, n_correct = 0, 0, 0

    for inputs, targets in test_data:
        if n_seen >= n_total:
            break
        keep = int(min(inputs.size(0), n_total - n_seen))
        inputs, targets = inputs[:keep].to(dev), targets[:keep].to(dev)

        with torch.no_grad():
            n_correct += int((model_ori(inputs).argmax(dim=1) == targets).sum())

            # --- IBP bounds, whole batch at once ---
            x, _, _ = compute_perturbation(
                args, eps, inputs, data_min.to(dev), data_max.to(dev), std.to(dev), True, False)
            model_lirpa(x=(x,), method_opt="compute_bounds", IBP=True, C=get_C(args, inputs, targets),
                        method=None, no_replicas=True)
            ibp_per_image.append(collect(relu_nodes, ibp_stats, keep))

            # --- CROWN intermediate bounds, one image at a time, same call as verify.py ---
            for j in range(keep):
                if n_crown >= CROWN_N:
                    break
                xj, _, _ = compute_perturbation(
                    args, eps, inputs[j:j + 1], data_min.to(dev), data_max.to(dev), std.to(dev), True, False)
                cj = get_C(args, inputs[j:j + 1], targets[j:j + 1])
                # IBP on this image first, to compare the two sets of bounds
                model_lirpa(x=(xj,), method_opt="compute_bounds", IBP=True, C=cj, method=None, no_replicas=True)
                ibp_l = [m.inputs[0].lower.clone() for m in relu_nodes]
                ibp_u = [m.inputs[0].upper.clone() for m in relu_nodes]
                model_lirpa.compute_bounds(
                    x=(xj,), IBP=False, C=cj, method="CROWN", bound_lower=True, bound_upper=False)
                for m, l0, u0 in zip(relu_nodes, ibp_l, ibp_u):
                    l1, u1 = m.inputs[0].lower, m.inputs[0].upper
                    crown_looser += int(((l1 < l0 - 1e-4) | (u1 > u0 + 1e-4)).sum())
                crown_per_image.append(collect(relu_nodes, crown_stats, 1))
                n_crown += 1
        n_seen += keep

    print(f"checkpoint: {args.load}")
    print(f"eps: {eps}    standard accuracy on these images: {100 * n_correct / n_seen:.2f}%")
    report("IBP bounds", ibp_stats, torch.cat(ibp_per_image), n_seen)
    if n_crown:
        report("CROWN intermediate bounds", crown_stats, torch.cat(crown_per_image), n_crown)
        # CROWN is usually tighter than IBP but is not guaranteed to be for every single ReLU
        print(f"share of ReLU bounds where CROWN was looser than IBP by more than 1e-4: "
              f"{100 * crown_looser / sum(s.neurons for s in crown_stats):.2f}%")
        first = torch.cat(ibp_per_image)[:n_crown].double()
        print(f"for comparison, IBP unstable per image on the same {n_crown} images: mean {first.mean():.1f}")


if __name__ == "__main__":
    main(parse_args())
