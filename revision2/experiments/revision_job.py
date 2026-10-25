"""One fully recorded, resumable R2 experiment. Invoked by the campaign queue."""

import argparse
import copy
import hashlib
import json
import itertools
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from src.datasets.revision import loaders
from src.paths import WORKSPACE_ROOT
from src.trainers.revision import RoutingStats, routed_losses, supervised, imitation
from src.trainers.timedistill import timedistill_output_loss, classification_logit_kd_loss
from src.utils import set_seed, unpack_batch
from src.trainers.switokd import switokd_image, switokd_regression
from src.trainers.smkd import smkd_image


class LimitedLoader:
    def __init__(self, loader, limit):
        self.loader, self.limit = loader, limit

    def __iter__(self):
        return itertools.islice(self.loader, self.limit)

    def __len__(self):
        return min(len(self.loader), self.limit)


def method_protocol(config, task):
    if config["method"] == "switokd":
        if config.get("switokd_alpha") != .5 or config.get("switokd_beta") != .5:
            raise ValueError("This revision version explicitly requires SwitOKD alpha=beta=0.5")
        if config.get("teacher_index") != 1:
            raise ValueError("Preserve R1 named-first-branch teacher: FNO/CNN/PatchTST")
        if config.get("switokd_temperature") != 1.:
            raise ValueError("Preserve SwitOKD classification temperature=1")
        return dict(family="model_level_switching", alpha=.5, beta=.5, temperature=1., teacher_index=1,
                    reduction="full-batch supervised and imitation; teacher gradient omitted in expert mode",
                    source_commit="5374701ce3147fcb767c9eff746c2a005b17b05f")
    if config["method"] == "smkd_p":
        if task != "classification":
            raise ValueError("SMKD-P is classification-only")
        expected = {"smkd_eta": 2., "smkd_b2": -8., "smkd_label_eps": .1}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError("Preserve R1 SMKD-P eta=2, b2=-8, label_eps=0.1")
        return dict(family="confidence_gated_refined_label", eta=2., b2=-8., label_eps=.1,
                    epoch_convention="zero-based threshold epoch = training epoch - 1",
                    reduction="self refined-label CE batch mean plus admitted-peer refined-label CE subset mean",
                    source_commit="5374701ce3147fcb767c9eff746c2a005b17b05f")
    return dict(family="parent_R2", reduction="sum of separate imitation and supervised subset means")


def baseline_epoch(models, optimizers, train, task, config, epoch, device):
    protocol = method_protocol(config, task)
    limited = LimitedLoader(train, config["max_batches"]) if config.get("max_batches") is not None else train
    if config["method"] == "switokd":
        # Canonical result order stays teacher, student, exactly as the R1 table.
        if task == "classification":
            result = switokd_image(models[1], models[0], optimizers[1], optimizers[0], limited, device,
                                   temperature=protocol["temperature"], alpha=protocol["alpha"], beta=protocol["beta"])
        else:
            result = switokd_regression(models[1], models[0], optimizers[1], optimizers[0], nn.MSELoss(),
                                        limited, device, alpha=protocol["alpha"], beta=protocol["beta"])
        losses, gate = [result[5], result[4]], result[6]
    else:
        result = smkd_image(models[0], models[1], optimizers[0], optimizers[1], limited, device,
                            epoch=epoch-1, total_epochs=config["epochs"],
                            num_classes=100 if config["dataset"] == "cifar100" else 10,
                            eta=protocol["eta"], b2=protocol["b2"], label_eps=protocol["label_eps"])
        losses, gate = [result[4], result[5]], result[6]
    if not all(math.isfinite(value) for value in losses):
        raise FloatingPointError(f"Non-finite baseline epoch loss at epoch {epoch}")
    return losses, dict(units=0, batches=len(limited), baseline_method=config["method"], **gate)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def save_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def state_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


class OfficialPatchTST(nn.Module):
    def __init__(self, n_vars, dataset):
        super().__init__()
        vendor = WORKSPACE_ROOT / "vendor/PatchTST/PatchTST_supervised"
        sys.path.insert(1, str(vendor))
        from models.PatchTST import Model
        cfg = SimpleNamespace(enc_in=n_vars, seq_len=336, pred_len=96, e_layers=3,
                              n_heads=4 if dataset == "ETTh1" else 16,
                              d_model=16 if dataset == "ETTh1" else 128,
                              d_ff=128 if dataset == "ETTh1" else 256,
                              dropout=.3 if dataset == "ETTh1" else .2,
                              fc_dropout=.3 if dataset == "ETTh1" else .2, head_dropout=0.,
                              individual=False, patch_len=16, stride=8, padding_patch="end",
                              revin=True, affine=False, subtract_last=False, decomposition=False, kernel_size=25)
        self.model = Model(cfg)

    def forward(self, inputs):
        return self.model(inputs.transpose(1, 2)).transpose(1, 2)


def build(name, dataset, metadata):
    if name == "OfficialPatchTST":
        return OfficialPatchTST(metadata["n_vars"], dataset)
    if dataset in ("burgers", "darcy"):
        from src.models.factory import build_model
        return build_model(name, problem=dataset, resolution=metadata["resolution"])
    if dataset.startswith("cifar"):
        from src.models.image_factory import build_image_model
        return build_image_model(dataset, name)
    from src.models.time_series import build_ts_model
    return build_ts_model(name, metadata["n_vars"], 336, 96)


def initialize(config, metadata, device):
    models, records, seen = [], [], {}
    for position, name in enumerate(config["models"]):
        replica = config.get("replicas", [])[position] if config.get("replicas") else seen.get(name, 0)
        seen[name] = replica + 1
        architecture_seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little") % 100000
        init_seed = config["seed"] * 1000003 + architecture_seed + replica * 100003
        set_seed(init_seed)
        model = build(name, config["dataset"], metadata)
        records.append({"architecture": name, "replica": replica, "initialization_seed": init_seed,
                        "initial_state_sha256": state_hash(cpu_state(model))})
        models.append(model.to(device))
    set_seed(config["seed"])
    return models, records


def task_for(dataset):
    return "operator" if dataset in ("burgers", "darcy") else "classification" if dataset.startswith("cifar") else "forecast"


@torch.no_grad()
def evaluate(models, loader, task, device, max_batches=None):
    for model in models:
        model.eval()
    sums, count = [0.] * len(models), 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        inputs, target = unpack_batch(batch, device)
        count += target.shape[0]
        for index, model in enumerate(models):
            out = model(inputs)
            if task == "classification":
                sums[index] += (out.argmax(1) == target).sum().item()
            elif task == "operator":
                error = (out - target).flatten(1).norm(dim=1) / (target.flatten(1).norm(dim=1) + 1e-12)
                sums[index] += error.sum().item()
            else:
                sums[index] += (out - target).square().flatten(1).mean(1).sum().item()
    return [value / count for value in sums]


def training_epoch(models, optimizers, teachers, train, task, config, epoch, device):
    for model in models:
        model.train()
    method = config["method"]
    warmup = task == "forecast" and epoch <= config.get("warmup", 5)
    if method in ("switokd", "smkd_p") and not warmup:
        return baseline_epoch(models, optimizers, train, task, config, epoch, device)
    stats = RoutingStats(device)
    total_losses, batches = [0.] * len(models), 0
    for batch_index, batch in enumerate(train):
        if config.get("max_batches") is not None and batch_index >= config["max_batches"]:
            break
        inputs, target = unpack_batch(batch, device)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        outputs = [model(inputs) for model in models]
        if method == "solo" or warmup:
            losses = [supervised(out, target, task) for out in outputs]
            if len(outputs) == 2:
                shape = target.shape if task == "operator" else (target.shape[0],) if task == "classification" else (target.shape[0], target.shape[-1])
                mask = torch.zeros(shape, dtype=torch.bool, device=device)
                stats.update((mask, mask, ~mask, {}), outputs, target, task)
        elif method in ("ssml", "masked-supervised"):
            losses, masks = routed_losses(task, method, outputs, target, config.get("tau", .005))
            stats.update(masks, outputs, target, task)
        elif method == "dml":
            losses = [supervised(out, target, task) + .5 * imitation(out, outputs[1-index], task)
                      for index, out in enumerate(outputs)]
        elif method == "td":
            with torch.no_grad():
                peer_targets = [teacher(inputs) for teacher in teachers]
            losses = []
            for index, out in enumerate(outputs):
                peer = peer_targets[1-index]
                extra = timedistill_output_loss(out, peer)
                if task == "classification":
                    extra = extra + .5 * classification_logit_kd_loss(out, peer)
                losses.append(supervised(out, target, task) + .5 * extra)
        else:
            raise ValueError(method)
        for index, loss in enumerate(losses):
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {batch_index}, branch {index}")
            loss.backward()
            total_losses[index] += loss.item()
        for optimizer in optimizers:
            optimizer.step()
        batches += 1
    return [value / batches for value in total_losses], stats.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stop-after-epoch", type=int, help="Infrastructure test: checkpoint and return before the full budget")
    args = parser.parse_args()
    wrapper = json.loads(args.config.read_text())
    config = wrapper.get("experiment", wrapper)
    if config["method"] != "solo" and len(config["models"]) != 2:
        raise ValueError("Pair methods require two models")
    torch.set_num_threads(config.get("threads", 4))
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    set_seed(config["seed"])
    train, val, test, metadata = loaders(config)
    task = task_for(config["dataset"])
    baseline_protocol = method_protocol(config, task)
    models, init_records = initialize(config, metadata, device)
    official = config.get("recipe") == "official_reference"
    lr = 1e-4 if official else 1e-3
    decay = 0 if task == "classification" or official else 1e-4
    optimizers = [torch.optim.Adam(model.parameters(), lr=lr, weight_decay=decay) for model in models]
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
                  for optimizer in optimizers] if task == "forecast" and not official else []
    teachers = []
    if config["method"] == "td":
        for index, path in enumerate(config["teachers"]):
            saved = torch.load(WORKSPACE_ROOT / path, map_location="cpu", weights_only=False)
            teacher = build(config["models"][index], config["dataset"], metadata).to(device)
            teacher.load_state_dict(saved["models"][0])
            teacher.eval()
            teacher.requires_grad_(False)
            teachers.append(teacher)
    atomic_json("protocol.json", {"config": config, "config_sha256": fingerprint, "data": metadata,
                                  "initialization": init_records, "routing_tolerance": 0.,
                                  "method_protocol": baseline_protocol,
                                  "SSML_routing_applied": config["method"] in ("ssml", "masked-supervised"),
                                  "operator_zero_rule": "torch.sign inequality; exact teacher zero may be imitated",
                                  "operator_equal_rule": "opposite equal magnitudes: neither imitation, neither supervised",
                                  "reduction": baseline_protocol["reduction"],
                                  "selection": "common post-warmup validation MSE" if val is not None else "final epoch"})
    history, start_epoch, best_score, best_epoch, stale = [], 1, float("inf"), None, 0
    last = Path("checkpoints/last.pt")
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["config_sha256"] != fingerprint:
            raise RuntimeError("Checkpoint config mismatch")
        for model, state in zip(models, saved["models"]):
            model.load_state_dict(state)
        for optimizer, state in zip(optimizers, saved["optimizers"]):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(schedulers, saved["schedulers"]):
            scheduler.load_state_dict(state)
        history, best_score, best_epoch = saved["history"], saved["best_score"], saved["best_epoch"]
        stale = saved.get("stale", 0)
        random.setstate(saved["rng_python"])
        np.random.set_state(saved["rng_numpy"])
        torch.set_rng_state(saved["rng_torch"])
        torch.cuda.set_rng_state_all(saved["rng_cuda"])
        for loader, state in zip((train, val, test), saved["loader_rng"]):
            if loader is not None and loader.generator is not None and state is not None:
                loader.generator.set_state(state)
        start_epoch = saved["epoch"] + 1
        Path("history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
        print(f"Resuming epoch {start_epoch}", flush=True)
    for epoch in range(start_epoch, config["epochs"] + 1):
        start = time.perf_counter()
        train_losses, routing = training_epoch(models, optimizers, teachers, train, task, config, epoch, device)
        validation = evaluate(models, val, task, device, config.get("max_batches")) if val is not None else None
        test_values = evaluate(models, test, task, device, config.get("max_batches"))
        if validation is not None and epoch > config.get("warmup", 5):
            score = sum(validation) / len(validation)
            if score < best_score:
                best_score, best_epoch, stale = score, epoch, 0
                save_checkpoint("checkpoints/selected.pt", {"models": [cpu_state(model) for model in models],
                                                            "epoch": epoch, "validation": validation,
                                                            "test": test_values, "config_sha256": fingerprint})
            else:
                stale += 1
        if official:
            for optimizer in optimizers:
                optimizer.param_groups[0]["lr"] = lr * .9 ** max(0, epoch - 3)
        for scheduler in schedulers:
            scheduler.step()
        torch.cuda.synchronize()
        row = {"epoch": epoch, "seed": config["seed"], "train_loss": train_losses, "validation": validation,
               "test": test_values, "routing": routing, "seconds": time.perf_counter() - start,
               "learning_rates_next_epoch": [optimizer.param_groups[0]["lr"] for optimizer in optimizers]}
        if config["method"] in ("switokd", "smkd_p"):
            row["baseline_gate"] = dict(routing, distillation_active=not(task == "forecast" and epoch <= config.get("warmup", 5)))
        history.append(row)
        with Path("history.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
        atomic_json("progress.json", {"epoch": epoch, "epochs": config["epochs"], "seed": config["seed"],
                                      "seconds_per_epoch": float(np.median([item["seconds"] for item in history[-10:]])),
                                      "updated_unix": time.time(), "checkpoint_epoch": epoch if epoch % 10 == 0 else None})
        early_stop = official and stale >= (20 if config["dataset"] == "Weather" else 100)
        if epoch % (5 if task == "forecast" else 10) == 0 or epoch == config["epochs"] or early_stop or epoch == args.stop_after_epoch:
            save_checkpoint(last, {"epoch": epoch, "config_sha256": fingerprint,
                                   "models": [cpu_state(model) for model in models],
                                   "optimizers": [optimizer.state_dict() for optimizer in optimizers],
                                   "schedulers": [scheduler.state_dict() for scheduler in schedulers],
                                   "history": history, "best_score": best_score, "best_epoch": best_epoch, "stale": stale,
                                   "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                                   "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
                                   "loader_rng": [loader.generator.get_state() if loader is not None and loader.generator is not None else None
                                                  for loader in (train, val, test)]})
        if epoch == 1 or epoch % (5 if task == "forecast" else 50) == 0:
            print(json.dumps({"epoch": epoch, "epochs": config["epochs"], "test": test_values,
                              "validation": validation, "seconds": row["seconds"]}), flush=True)
        if early_stop:
            break
        if epoch == args.stop_after_epoch and epoch < config["epochs"]:
            print(f"Stopped after epoch {epoch} for resume verification; no final result written", flush=True)
            return
    if not history:
        raise RuntimeError("No epochs completed")
    if val is None:
        selected_epoch = history[-1]["epoch"]
        selected_test = history[-1]["test"]
        save_checkpoint("checkpoints/selected.pt", {"models": [cpu_state(model) for model in models],
                                                    "epoch": selected_epoch, "test": selected_test,
                                                    "config_sha256": fingerprint})
    else:
        if best_epoch is None:
            raise RuntimeError("No post-warmup validation checkpoint available")
        saved = torch.load("checkpoints/selected.pt", map_location="cpu", weights_only=False)
        selected_epoch, selected_test = saved["epoch"], saved["test"]
    result = {"job_id": config["job_id"], "dataset": config["dataset"], "method": config["method"],
              "models": config["models"], "seed": config["seed"], "epochs_completed": history[-1]["epoch"],
              "data_protocol": config.get("data_protocol", "task_default"), "recipe": config.get("recipe", "controlled"),
              "selection": "post_warmup_common_validation" if val is not None else "final_epoch",
              "selected_epoch": selected_epoch, "selected_test": selected_test,
              "pair_mean_metric": sum(selected_test) / len(selected_test), "final_test": history[-1]["test"],
              "last10_test_mean": np.mean([item["test"] for item in history[-10:]], axis=0).tolist(),
              "initialization": init_records, "config_sha256": fingerprint,
              "method_protocol": baseline_protocol,
              "total_epoch_seconds": sum(item["seconds"] for item in history),
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
    atomic_json("result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
