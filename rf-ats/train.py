# train.py
import os
import yaml
import argparse
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from PIL import Image
from tqdm import tqdm
from backpack import backpack, extend
from backpack.extensions import BatchGrad

# Model import - replace with your model path if needed
from dit import DiT_Llama

from rf import PolicyNet, RFWrapper, stack_per_sample_grads, ensure_dirs, save_np, FeatureQueue
from rf.policy import beta_sample_from_ab

# -------------------
# Helpers
# -------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

def build_model(cfg, device):
    channels = 3 if cfg["dataset"] == "cifar" else cfg["channels"]
    model = DiT_Llama(channels, cfg["image_size"], dim=cfg["model_dim"],
                      n_layers=cfg["model_layers"], n_heads=cfg["model_heads"],
                      num_classes=10).to(device)
    return model

def compute_bin_stats(G_np, losses_np, t_vals, num_bins=10):
    """
    G_np: gradient matrix (B,P)
    losses_np: (B,)
    t_vals: (B,)
    """
    B, P = G_np.shape
    t_bins = np.clip((t_vals * num_bins).astype(int), 0, num_bins - 1)

    grad_mean = np.zeros((num_bins, P), dtype=np.float32)
    grad_var  = np.zeros((num_bins, P), dtype=np.float32)
    loss_mean = np.zeros(num_bins, dtype=np.float32)
    loss_var  = np.zeros(num_bins, dtype=np.float32)

    grad_mean_L1 = np.zeros(num_bins, dtype=np.float32)
    grad_mean_L2 = np.zeros(num_bins, dtype=np.float32)
    grad_var_L1  = np.zeros(num_bins, dtype=np.float32)
    grad_var_L2  = np.zeros(num_bins, dtype=np.float32)

    for b in range(num_bins):
        idx = np.where(t_bins == b)[0]
        if len(idx) == 0:
            continue

        # losses
        loss_mean[b] = losses_np[idx].mean()
        loss_var[b] = losses_np[idx].var()

        # grad stats
        g = G_np[idx]                            # shape (n, P)
        gm = g.mean(axis=0)                      # (P,)
        gv = g.var(axis=0)

        grad_mean[b] = gm
        grad_var[b] = gv

        grad_mean_L1[b] = np.abs(gm).sum()
        grad_mean_L2[b] = np.sqrt((gm**2).sum())

        grad_var_L1[b] = np.abs(gv).sum()
        grad_var_L2[b] = np.sqrt((gv**2).sum())

    return {
        "grad_mean": grad_mean,
        "grad_var": grad_var,
        "loss_mean": loss_mean,
        "loss_var": loss_var,
        "grad_mean_L1": grad_mean_L1,
        "grad_mean_L2": grad_mean_L2,
        "grad_var_L1": grad_var_L1,
        "grad_var_L2": grad_var_L2,
    }

# Utility to compute true delta (kept as before but careful not to step actual optimizer)
def compute_true_delta(rf_wrapper, x_batch, cond_batch, model, model_optimizer, device, cfg):
    """
    This function simulates one model update on a copy of the model parameters,
    to compute Delta_t^k. It clones parameters to avoid modifying the real model.
    """
    # Evaluate pre-update over grid
    T_eval = cfg.get("eval_T", 100)
    t_grid = np.linspace(0.0, 1.0, T_eval, endpoint=False)
    model.eval()
    with torch.no_grad():
        L_before = []
        for tt in t_grid:
            t_tensor = torch.tensor([tt] * x_batch.size(0), device=device)
            texp = t_tensor.view(x_batch.size(0), *([1] * (len(x_batch.shape) - 1)))
            z1 = torch.randn_like(x_batch).to(device)
            zt = (1 - texp) * x_batch + texp * z1
            v = model(zt, t_tensor, cond_batch)
            reduce_dims = list(range(1, len(x_batch.shape)))
            per_sample_mse = ((z1 - x_batch - v) ** 2).mean(dim=reduce_dims)
            L_before.append(per_sample_mse.mean().item())
    L_before = np.array(L_before)

    # Create a clone of model parameters, compute gradient on clone and apply update on clone
    # We'll use state_dict copy and load back after
    import copy
    model_clone = copy.deepcopy(model).to(device)
    model_clone.train()
    optimizer_clone = optim.SGD(model_clone.parameters(), lr=cfg.get("lr_model", 1e-3))
    # compute sampled t (we rely on rf_wrapper.last_t being set)
    if rf_wrapper.last_t is None:
        # fallback: sample a new t
        t_sampled = rf_wrapper.t_sampling_method(x_batch.size(0), device, x_batch if rf_wrapper.t_sampling=="adaptive" else None)
    else:
        t_sampled = rf_wrapper.last_t.to(device)
        if t_sampled.dim() == 0:
            t_sampled = t_sampled.repeat(x_batch.size(0))
    texp = t_sampled.view(x_batch.size(0), *([1] * (len(x_batch.shape) - 1)))
    z1 = torch.randn_like(x_batch).to(device)
    zt = (1 - texp) * x_batch + texp * z1
    v = model_clone(zt, t_sampled, cond_batch)
    reduce_dims = list(range(1, len(x_batch.shape)))
    per_sample_mse = ((z1 - x_batch - v) ** 2).mean(dim=reduce_dims)
    loss_sampled = per_sample_mse.mean()
    optimizer_clone.zero_grad()
    loss_sampled.backward()
    optimizer_clone.step()

    # evaluate after on clone
    model_clone.eval()
    with torch.no_grad():
        L_after = []
        for tt in t_grid:
            t_tensor = torch.tensor([tt] * x_batch.size(0), device=device)
            texp = t_tensor.view(x_batch.size(0), *([1] * (len(x_batch.shape) - 1)))
            z1 = torch.randn_like(x_batch).to(device)
            zt = (1 - texp) * x_batch + texp * z1
            v = model_clone(zt, t_tensor, cond_batch)
            per_sample_mse = ((z1 - x_batch - v) ** 2).mean(dim=reduce_dims)
            L_after.append(per_sample_mse.mean().item())
    L_after = np.array(L_after)
    Delta_vec = L_before - L_after
    Delta_tk = float(Delta_vec.mean())
    return Delta_tk, Delta_vec, t_grid

# -------------------
# Main train
# -------------------
def main(config_path):
    cfg = load_config(config_path)
    # device
    if cfg["device"] == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = cfg["device"]

    set_seed(cfg["seed"])
    ensure_dirs(cfg)

    # data
    if cfg["dataset"] == "cifar":
        fdatasets = datasets.CIFAR10
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomCrop(cfg["image_size"]),
            transforms.RandomHorizontalFlip(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        channels = 3
    else:
        fdatasets = datasets.MNIST
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Pad(2),
            transforms.Normalize((0.5,), (0.5,))
        ])
        channels = cfg["channels"]

    trainset = fdatasets(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(trainset, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)

    # model
    model = build_model(cfg, device)
    # policy
    policy_nn = None
    if cfg["t_sampling"] == "adaptive" and cfg["policy_mode"] in ("nn", "both"):
        policy_nn = PolicyNet(in_channels=channels, hidden=cfg["policy_hidden"]).to(device)

    rf = RFWrapper(model, policy_nn=policy_nn, t_sampling=cfg["t_sampling"],
                   timesteps=cfg["timesteps"], policy_mode=cfg["policy_mode"],
                   device=device, queue_size=cfg["queue_size_Q"])

    optimizer = optim.Adam(model.parameters(), lr=cfg["lr_model"])
    policy_optimizer = optim.Adam(policy_nn.parameters(), lr=cfg["lr_policy"]) if policy_nn is not None else None

    # extend model for BackPACK
    model = extend(model)

    # CSV header
    csv_path = cfg["log_csv"]
    header = ["epoch", "batch", "t_bin", "loss_mean", "loss_var",
              "grad_mean_L1", "grad_mean_L2", "grad_var_L1", "grad_var_L2"]
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            import csv as _csv
            writer = _csv.writer(f)
            writer.writerow(header)

    # training loop
    for epoch in range(cfg["epochs"]):
        for batch_idx, (x, c) in tqdm(enumerate(dataloader), total=len(dataloader)):
            x, c = x.to(device), c.to(device)
            optimizer.zero_grad()

            # forward
            batch_loss, blsct, per_sample_mse = rf.forward(x, c)

            # BackPACK per-sample gradients: use BatchGrad
            with backpack(BatchGrad()):
                batch_loss.backward()  # this populates param.grad_batch

            # collect per-sample gradients into matrix G (B, P)
            G_np, param_shapes = stack_per_sample_grads(model)
            per_sample_mse_np = per_sample_mse.detach().cpu().numpy()

            if G_np is None:
                # fallback: compute param.grad and repeat
                P = sum(p.numel() for p in model.parameters())
                G_np = np.zeros((x.size(0), P), dtype=np.float32)

            # -------------------------------
            # Compute aggregated bin statistics
            # -------------------------------
            t_vals = np.array([float(blsct[i][0]) for i in range(x.size(0))], dtype=np.float32)

            stats = compute_bin_stats(
                G_np=G_np,
                losses_np=per_sample_mse_np,
                t_vals=t_vals,
                num_bins=10
            )

            # -------------------------------
            # Save large gradient stats NPY
            # -------------------------------
            # save_path = os.path.join(cfg["contents_dir"], f"grads_epoch{epoch}_batch{batch_idx}.npy")
            # np.save(save_path, {
            #     "grad_mean": stats["grad_mean"],  # (10,P)
            #     "grad_var": stats["grad_var"],    # (10,P)
            # })

            # -------------------------------
            # Append small CSV row for each t-bin
            # -------------------------------
            csv_path = cfg["log_csv"]
            import csv
            with open(csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                for b in range(10):
                    writer.writerow([
                        int(epoch),
                        int(batch_idx),
                        int(b),
                        float(stats["loss_mean"][b]),
                        float(stats["loss_var"][b]),
                        float(stats["grad_mean_L1"][b]),
                        float(stats["grad_mean_L2"][b]),
                        float(stats["grad_var_L1"][b]),
                        float(stats["grad_var_L2"][b]),
                    ])

            # Now apply actual model optimizer step (use standard backward gradient, sum of sample grads)
            # But we already used BatchGrad backward, param.grad holds the mean gradient (BackPACK sets param.grad accordingly)
            optimizer.step()

            # Policy update (REINFORCE)
            do_policy_update = (cfg["t_sampling"] == "adaptive")
            if do_policy_update:
                # compute reward
                if cfg["use_true_delta"]:
                    # use small subset to compute Delta exactly (expensive)
                    x0 = x[: min(8, x.size(0))]
                    c0 = c[: min(8, c.size(0))]
                    Delta_tk, delta_vec, t_grid = compute_true_delta(rf, x0, c0, model, optimizer, device, cfg)
                    reward_batch = torch.full((x.size(0),), Delta_tk, device=device)
                elif cfg["use_approx_delta"]:
                    # instant negative loss per sample
                    reward_batch = (-per_sample_mse).detach()
                else:
                    reward_batch = torch.full((x.size(0),), -batch_loss.detach().item(), device=device)

                baseline = rf.baseline_update(reward_batch, momentum=cfg.get("ema_baseline_momentum", 0.95))
                advantage = reward_batch - baseline

                # recompute log_probs/entropy if needed (rf should have last_logprob set)
                log_probs = rf.last_logprob
                entropy = rf.last_entropy

                # If policy mode is 'paper', use queue-based feature selection to compute Delta approx:
                if cfg["policy_mode"] in ("paper", "both"):
                    # push observed delta_vec into queue if we computed true delta
                    if cfg["use_true_delta"]:
                        rf.push_queue(delta_vec, Delta_tk)
                    # optionally compute S and pick timesteps; but the paper uses this for approximating delta only
                    # We do not feed queue into policy_nn, since paper didn't.

                if (log_probs is None) or (entropy is None):
                    # If log_probs missing (e.g., policy_mode == 'paper' provided scalar t), compute it now:
                    if cfg["policy_mode"] == "paper":
                        # sample t from paper policy and compute logprob (a,b scalar previously stored)
                        # rf.last_a, rf.last_b may be single-valued; convert to tensors matching batch
                        a = rf.last_a
                        b = rf.last_b
                        if a is None or b is None:
                            # fallback uniform
                            log_probs = None
                        else:
                            from torch.distributions import Beta
                            dist = Beta(a, b)
                            # we want per-sample logprob matching sampled t per sample
                            tvals = rf.last_t
                            if tvals is None:
                                tvals = dist.sample()
                            log_probs = dist.log_prob(tvals.repeat(x.size(0)))
                            entropy = dist.entropy()
                    else:
                        # can't update
                        log_probs = None
                    
        
                if log_probs is not None:
                    # advantage normalization optional (stabilizes training)
                    adv = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
                    policy_loss = -(log_probs * adv).mean() - cfg["policy_entropy_coef"] * entropy.mean()

                    # recompute for current batch (safe)
                    if policy_optimizer is not None:
                        a_curr, b_curr = rf.policy_nn(x)   # forward through policy to compute a,b (this creates graph)
                        t_curr, log_probs_curr, entropy_curr = beta_sample_from_ab(a_curr, b_curr)
                        # use log_probs_curr (requires_grad True) and entropy_curr
                        # advantage should be detached (no grad)
                        adv = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
                        policy_loss = -(log_probs_curr * adv).mean() - cfg['policy_entropy_coef'] * entropy_curr.mean()
                        policy_optimizer.zero_grad()
                        policy_loss.backward()
                        policy_optimizer.step()


            # (end of batch loop)
        # (end of epoch loop)
    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args.config)
