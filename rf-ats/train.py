"""
Main training script demonstrating:
 - Mode 1: non-adaptive sampling
 - Mode 3: ATS (Algorithm 1 + 2) with PolicyNet and FeatureQueueFast

Config in config.yaml
"""
import os
import random
import argparse
import yaml
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from rf import RFWrapper, PolicyNet
from backpack import extend, backpack
from backpack.extensions import BatchGrad

# -------------------------
# Helpers
# -------------------------
def load_config(path):
    print(f"Loading config from: {path}")  # Debugging
    with open(path, "r") as f:
        return yaml.safe_load(f)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_model(cfg, device):
    # Replace with your DiT_Llama import or any model compatible with RF model.forward signature
    from dit import DiT_Llama
    channels = 3 if cfg["dataset"] == "cifar" else cfg["channels"]
    model = DiT_Llama(channels, cfg["image_size"], dim=cfg["model_dim"],
                      n_layers=cfg["model_layers"], n_heads=cfg["model_heads"],
                      num_classes=10).to(device)
    return model

def stack_per_sample_grads(model):
    """
    Convert param.grad_batch into a (B,P) numpy array.
    BackPACK must have been used to populate .grad_batch.
    """
    grads = []
    for p in model.parameters():
        if hasattr(p, "grad_batch") and p.grad_batch is not None:
            gb = p.grad_batch.detach().cpu().numpy()  # shape (B, *param.shape)
            grads.append(gb.reshape(gb.shape[0], -1))
    if len(grads) == 0:
        return None, None
    G = np.concatenate(grads, axis=1)  # (B, P)
    return G, None

# -------------------------
# Main
# -------------------------
def main(config_path):
    cfg = load_config(config_path)
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device)  # Ensure device is a torch.device object
    set_seed(cfg["seed"])

    # Data
    if cfg["dataset"] == "cifar":
        ds = datasets.CIFAR10
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomCrop(cfg["image_size"]),
            transforms.RandomHorizontalFlip(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    else:
        ds = datasets.MNIST
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Pad(2),
            transforms.Normalize((0.5,), (0.5,))
        ])
    trainset = ds(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(trainset, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)

    # model & policy (policy only used in ATS mode)
    model = build_model(cfg, device)

    # extend model for BackPACK
    model = extend(model)

    policy = None
    if cfg["mode"] == "ats":
        policy = PolicyNet(in_channels=cfg["channels"], hidden=cfg["policy_hidden"]).to(device)

    rf = RFWrapper(model, policy_nn=policy, t_sampling=cfg["t_sampling"],
                   timesteps=cfg["timesteps"], policy_mode=("ats" if cfg["mode"] == "ats" else "nonadaptive"),
                   device=device, queue_size=cfg["queue_size_Q"], top_M=cfg["top_M"])

    # optimizers
    opt_model = optim.Adam(model.parameters(), lr=cfg["lr_model"])
    opt_policy = optim.Adam(policy.parameters(), lr=cfg["lr_policy"]) if policy is not None else None

    # CSV logging header
    csv_log = cfg["log_csv"]
    os.makedirs(os.path.dirname(csv_log), exist_ok=True)
    if not os.path.exists(csv_log):
        with open(csv_log, "w") as f:
            f.write("epoch,batch,t_bin,loss_mean,loss_var,grad_mean_L1,grad_mean_L2,grad_var_L1,grad_var_L2,beta_a_mean,beta_b_mean\n")

    # training
    step_counter = 0  # Counter to track gradient steps
    for epoch in range(cfg["epochs"]):
        for batch_idx, (x, c) in tqdm(enumerate(dataloader), total=len(dataloader)):
            step_counter += 1  # Increment step counter
            x = x.to(device)  # Ensure input is on the correct device
            c = c.to(device)  # Ensure labels are on the correct device
            opt_model.zero_grad()

            # ---------- Mode selection ----------
            if cfg["mode"] == "nonadaptive":
                # Sample t per sample from chosen nonadaptive mode
                t_batch = rf.sample_t_nonadaptive(bsize=x.size(0))
                batch_loss, blsct, per_sample_mse = rf.forward(x, c, t=t_batch)
                # Policy not updated in nonadaptive mode
                hat_Delta = None
                used_t_for_queue = None

            elif cfg["mode"] == "ats":
                # Sample t for the entire batch using the policy
                t_batch = rf.sample_t_policy(x)
                batch_loss, blsct, per_sample_mse = rf.forward(x, c, t=t_batch)

                # Select a new x0 for the policy update step
                idx0 = np.random.randint(0, x.size(0))
                x0 = x[idx0].detach().to(device)  # Ensure x0 is on the correct device
                c0 = c[idx0].detach().to(device)  # Ensure c0 is on the correct device

                # Compute delta_row for x0 using the t_batch from the forward step
                delta_row = rf.compute_delta_row(x0, c0, t_batch, use_same_noise=True)

                # Optionally compute true Delta (very expensive) if configured
                Delta_true = np.nan
                if cfg.get("use_true_delta", False):
                    # compute_true_delta can be expensive: here we compute approximate by cloning model
                    Delta_true, _, _ = compute_true_delta(rf, x0.unsqueeze(0).to(device), c0.unsqueeze(0).to(device),
                                                          model, opt_model, device, cfg)

                # Push to queue
                rf.push_queue(delta_row, Delta_true)

                # Select top-M and compute hat_Delta for current delta_row
                hat_Delta, S = rf.select_top_M_and_compute_hat_delta(delta_row)
                # hat_Delta is a float scalar
            else:
                raise ValueError("Unknown mode")

            # ---------- Backprop on model ----------
            with backpack(BatchGrad()):
                batch_loss.backward()

            # Collect per-sample grads
            G_np, _ = stack_per_sample_grads(model)
            per_sample_mse_np = per_sample_mse.detach().cpu().numpy()

            if G_np is None:
                P = sum(p.numel() for p in model.parameters())
                G_np = np.zeros((x.size(0), P), dtype=np.float32)

            # Compute bin stats (simple)
            num_bins = 10
            t_vals = np.array([float(blsct[i][0]) for i in range(x.size(0))], dtype=np.float32)
            # Compute aggregates
            t_bins = np.clip((t_vals * num_bins - 1e-6).astype(int), 0, num_bins - 1)  # Fixed calculation
            loss_mean = np.zeros(num_bins, dtype=np.float32)
            loss_var = np.zeros(num_bins, dtype=np.float32)
            grad_mean_L1 = np.zeros(num_bins, dtype=np.float32)
            grad_mean_L2 = np.zeros(num_bins, dtype=np.float32)
            grad_var_L1 = np.zeros(num_bins, dtype=np.float32)
            grad_var_L2 = np.zeros(num_bins, dtype=np.float32)
            for bidx in range(num_bins):
                idxs = np.where(t_bins == bidx)[0]
                # print(f"Bin {bidx}: {len(idxs)} samples")  # Debugging
                if idxs.size == 0:
                    # print("Warning: No samples in bin", bidx)
                    continue
                loss_mean[bidx] = per_sample_mse_np[idxs].mean()
                loss_var[bidx] = per_sample_mse_np[idxs].var()
                g = G_np[idxs]
                gm = g.mean(axis=0)
                gv = g.var(axis=0)
                grad_mean_L1[bidx] = np.abs(gm).sum()
                grad_mean_L2[bidx] = np.sqrt((gm**2).sum())
                grad_var_L1[bidx] = np.abs(gv).sum()
                grad_var_L2[bidx] = np.sqrt((gv**2).sum())

            # Append CSV
            with open(csv_log, "a") as f:
                for bidx in range(num_bins):
                    f.write(",".join(map(str, [
                        epoch, batch_idx, bidx,
                        float(loss_mean[bidx]), float(loss_var[bidx]),
                        float(grad_mean_L1[bidx]), float(grad_mean_L2[bidx]),
                        float(grad_var_L1[bidx]), float(grad_var_L2[bidx]),       
                        float(rf.last_a.mean().detach().cpu().item() if rf.last_a is not None else np.nan),  # Log mean of a
                        float(rf.last_b.mean().detach().cpu().item() if rf.last_b is not None else np.nan)   # Log mean of b
                    ])) + "\n")

            # Apply actual model step
            opt_model.step()

            # ---------- Policy update (REINFORCE) in ATS mode ----------
            if cfg["mode"] == "ats" and step_counter % cfg.get("frequency_steps", 1) == 0:
                # Use hat_Delta as reward (float)
                reward = torch.tensor([hat_Delta], device=device, dtype=torch.float32)
                # Baseline EMA
                baseline = rf.baseline_update(reward, momentum=cfg.get("ema_baseline_momentum", 0.95))
                advantage = float(hat_Delta - baseline)

                # Compute policy loss: -adv * log_prob(a,b) for the x0 used earlier
                # last_logprob stored in rf when sampling
                if rf.last_logprob is None:
                    # Fallback: recompute logprob by forwarding policy on x0
                    a_curr, b_curr = policy(x0.unsqueeze(0).to(device))
                    t_curr, logp_curr, ent_curr = beta_sample_from_ab(a_curr.squeeze(0), b_curr.squeeze(0), device=device)
                    logprob = logp_curr
                    entropy = ent_curr
                else:
                    logprob = rf.last_logprob
                    entropy = rf.last_entropy

                # Policy loss (advantage is detached)
                adv = advantage
                policy_loss = -(adv * logprob).mean() - cfg.get("policy_entropy_coef", 0.0) * entropy.mean()

                # Update policy
                opt_policy.zero_grad()
                policy_loss.backward()
                opt_policy.step()

            # End batch
        # End epoch
        print(f"Epoch {epoch} finished")
    print("Training finished.")


# -----------------------
# small helper: compute_true_delta (kept simple and expensive)
# -----------------------
def compute_true_delta(rf_wrapper, x_batch, cond_batch, model, model_optimizer, device, cfg):
    """
    Simulate one model update on a copy to compute true Delta for given x_batch.
    Returns Delta_tk (float), Delta_vec (numpy), t_grid (numpy)
    """
    T_eval = cfg.get("eval_T", 50)
    t_grid = np.linspace(0.0, 1.0, T_eval, endpoint=False)
    model.eval()
    device = torch.device(device)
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

    # clone model and step once
    import copy
    model_clone = copy.deepcopy(model).to(device)
    optimizer_clone = torch.optim.SGD(model_clone.parameters(), lr=cfg.get("lr_model", 1e-3))
    # sample t from wrapper last_t or fallback uniform
    if rf_wrapper.last_t is None:
        t_sampled = rf_wrapper.sample_t_nonadaptive(x_batch.size(0))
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

    # evaluate after
    model_clone.eval()
    with torch.no_grad():
        L_after = []
        for tt in t_grid:
            t_tensor = torch.tensor([tt] * x_batch.size(0), device=device)
            texp = t_tensor.view(x_batch.size(0), *([1] * (len(x_batch.shape) - 1)))
            z1 = torch.randn_like(x_batch).to(device)
            zt = (1 - texp) * x_batch + texp * z1
            v = model_clone(zt, t_tensor, cond_batch)
            reduce_dims = list(range(1, len(x_batch.shape)))
            per_sample_mse = ((z1 - x_batch - v) ** 2).mean(dim=reduce_dims)
            L_after.append(per_sample_mse.mean().item())
    L_after = np.array(L_after)

    Delta_vec = L_before - L_after
    Delta_tk = float(Delta_vec.mean())
    return Delta_tk, Delta_vec, t_grid

# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args.config)
