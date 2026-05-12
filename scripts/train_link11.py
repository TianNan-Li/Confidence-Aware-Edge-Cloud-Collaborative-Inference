#!/usr/bin/env python3
import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = EXPERIMENT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from readdata_link11 import Link11Dataset  # noqa: E402


class NormalizedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, eps=1e-8):
        self.dataset = dataset
        self.eps = eps
        self.num_classes = getattr(dataset, "num_classes", None)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        power = torch.mean(torch.abs(x) ** 2)
        x = x / torch.sqrt(power + self.eps)
        return x, y


def parse_optional_int(value):
    return None if value == "None" else int(value)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_link11_model(model_name, num_classes):
    if model_name == "complex_resnet50_link11":
        from model.complex_resnet50_link11 import ComplexResNet50Link11

        return ComplexResNet50Link11(num_classes=num_classes)
    if model_name == "real_resnet20_link11":
        from model.real_resnet20_link11 import ResNet20Real

        return ResNet20Real(num_classes=num_classes)
    raise ValueError(f"Unsupported Link11 model: {model_name}")


def load_state_dict(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def maybe_limit_dataset(dataset, limit, seed):
    if not limit or limit >= len(dataset):
        return dataset
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(dataset), size=limit, replace=False)
    return Subset(dataset, indices.tolist())


def maybe_normalize(dataset, enabled):
    return NormalizedDataset(dataset) if enabled else dataset


def make_loaders(args):
    snr_min = parse_optional_int(args.link11_snr_min)
    snr_max = parse_optional_int(args.link11_snr_max)
    snr_range = None if snr_min is None or snr_max is None else (snr_min, snr_max)

    dataset_kwargs = {
        "snr_range": snr_range,
        "seed": args.seed,
        "add_noise": args.add_noise,
        "noise_type": args.noise_type,
        "noise_snr_db": args.noise_snr_db,
        "noise_factor": args.noise_factor,
    }

    train_set = Link11Dataset(args.data_path, split="train", **dataset_kwargs)
    val_set = Link11Dataset(args.data_path, split="val", **dataset_kwargs)
    test_set = Link11Dataset(args.data_path, split="test", **dataset_kwargs)

    train_set = maybe_normalize(train_set, args.normalize_iq)
    val_set = maybe_normalize(val_set, args.normalize_iq)
    test_set = maybe_normalize(test_set, args.normalize_iq)

    train_set = maybe_limit_dataset(train_set, args.limit_train_samples, args.seed)
    val_set = maybe_limit_dataset(val_set, args.limit_val_samples, args.seed + 1)
    test_set = maybe_limit_dataset(test_set, args.limit_test_samples, args.seed + 2)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": args.device.startswith("cuda"),
    }
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def make_optimizer(model, args, lr):
    if args.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    return torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )


def train_supervised_epoch(model, loader, optimizer, device, grad_clip, desc):
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc=desc, leave=False)
    for inputs, targets in pbar:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = targets.numel()
        loss_sum += loss.item() * batch_size
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total += batch_size
        pbar.set_postfix(loss=f"{loss_sum / max(total, 1):.4f}", acc=f"{100 * correct / max(total, 1):.2f}%")
    return loss_sum / max(total, 1), 100 * correct / max(total, 1)


def train_kd_epoch(student, teacher, loader, optimizer, device, args, desc):
    student.train()
    teacher.eval()
    loss_sum = 0.0
    ce_sum = 0.0
    kd_sum = 0.0
    correct = 0
    total = 0
    temperature = args.kd_temperature
    alpha = args.kd_alpha
    pbar = tqdm(loader, desc=desc, leave=False)
    for inputs, targets in pbar:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        student_logits = student(inputs)
        with torch.no_grad():
            teacher_logits = teacher(inputs)

        ce_loss = F.cross_entropy(student_logits, targets)
        kd_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.softmax(teacher_logits / temperature, dim=1),
            reduction="batchmean",
        ) * (temperature**2)
        loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
        loss.backward()
        if args.grad_clip > 0:
            nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
        optimizer.step()

        batch_size = targets.numel()
        loss_sum += loss.item() * batch_size
        ce_sum += ce_loss.item() * batch_size
        kd_sum += kd_loss.item() * batch_size
        correct += int((student_logits.argmax(dim=1) == targets).sum().item())
        total += batch_size
        pbar.set_postfix(loss=f"{loss_sum / max(total, 1):.4f}", acc=f"{100 * correct / max(total, 1):.2f}%")
    return {
        "loss": loss_sum / max(total, 1),
        "ce_loss": ce_sum / max(total, 1),
        "kd_loss": kd_sum / max(total, 1),
        "acc": 100 * correct / max(total, 1),
    }


@torch.no_grad()
def evaluate(model, loader, device, desc):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    preds = []
    labels = []
    for inputs, targets in tqdm(loader, desc=desc, leave=False):
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = F.cross_entropy(logits, targets)
        pred = logits.argmax(dim=1)

        batch_size = targets.numel()
        loss_sum += loss.item() * batch_size
        correct += int((pred == targets).sum().item())
        total += batch_size
        preds.extend(pred.cpu().numpy().tolist())
        labels.extend(targets.cpu().numpy().tolist())
    f1 = macro_f1_score(labels, preds)
    return {
        "loss": loss_sum / max(total, 1),
        "acc": 100 * correct / max(total, 1),
        "f1": float(f1),
        "samples": total,
    }


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def macro_f1_score(labels, preds):
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    if labels.size == 0:
        return 0.0

    classes = np.union1d(labels, preds)
    scores = []
    for cls in classes:
        tp = np.sum((preds == cls) & (labels == cls))
        fp = np.sum((preds == cls) & (labels != cls))
        fn = np.sum((preds != cls) & (labels == cls))
        denom = (2 * tp) + fp + fn
        scores.append(0.0 if denom == 0 else (2 * tp) / denom)
    return float(np.mean(scores)) if scores else 0.0


def train_teacher(args, loaders, device, save_dir):
    train_loader, val_loader, test_loader = loaders
    model = create_link11_model(args.teacher_model, args.num_classes).to(device)
    param_count = count_parameters(model)
    print(f"Teacher model: {args.teacher_model}, params={param_count:,}")
    if args.teacher_init:
        model.load_state_dict(load_state_dict(args.teacher_init, device), strict=False)

    optimizer = make_optimizer(model, args, args.teacher_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.teacher_epochs, 1))
    best_state = None
    best_val_acc = -1.0
    no_improve = 0
    history = []
    start = time.time()

    for epoch in range(args.teacher_epochs):
        train_loss, train_acc = train_supervised_epoch(
            model, train_loader, optimizer, device, args.grad_clip, f"Teacher epoch {epoch + 1}/{args.teacher_epochs}"
        )
        val_metrics = evaluate(model, val_loader, device, "Teacher valid")
        test_metrics = evaluate(model, test_loader, device, "Teacher test")
        scheduler.step()

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val": val_metrics,
            "test": test_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Teacher epoch {epoch + 1}/{args.teacher_epochs}: "
            f"train_acc={train_acc:.2f}%, val_acc={val_metrics['acc']:.2f}%, "
            f"test_acc={test_metrics['acc']:.2f}%"
        )

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            no_improve = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": best_state,
                    "epoch": epoch + 1,
                    "best_val_acc": best_val_acc,
                    "test_acc": test_metrics["acc"],
                    "test_f1": test_metrics["f1"],
                    "config": vars(args),
                    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                },
                save_dir / "pretrained_server_model.pth",
            )
        else:
            no_improve += 1

        if args.teacher_patience > 0 and no_improve >= args.teacher_patience:
            print(f"Teacher early stopping at epoch {epoch + 1}; best_val_acc={best_val_acc:.2f}%")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_test = evaluate(model, test_loader, device, "Teacher final test")
    summary = {
        "best_val_acc": best_val_acc,
        "final_test": final_test,
        "history": history,
        "time_sec": time.time() - start,
        "model_name": args.teacher_model,
        "param_count": param_count,
        "model_path": str(save_dir / "pretrained_server_model.pth"),
    }
    save_json(save_dir / "teacher_summary.json", summary)
    return model, summary


def train_student(args, teacher, loaders, device, save_dir):
    train_loader, val_loader, test_loader = loaders
    student = create_link11_model(args.student_model, args.num_classes).to(device)
    param_count = count_parameters(student)
    print(f"Student model: {args.student_model}, params={param_count:,}")
    if args.student_init:
        student.load_state_dict(load_state_dict(args.student_init, device), strict=False)

    optimizer = make_optimizer(student, args, args.student_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.student_epochs, 1))
    best_state = None
    best_val_acc = -1.0
    no_improve = 0
    history = []
    start = time.time()

    for epoch in range(args.student_epochs):
        train_metrics = train_kd_epoch(
            student, teacher, train_loader, optimizer, device, args, f"Student KD epoch {epoch + 1}/{args.student_epochs}"
        )
        val_metrics = evaluate(student, val_loader, device, "Student valid")
        test_metrics = evaluate(student, test_loader, device, "Student test")
        scheduler.step()

        row = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Student epoch {epoch + 1}/{args.student_epochs}: "
            f"train_acc={train_metrics['acc']:.2f}%, val_acc={val_metrics['acc']:.2f}%, "
            f"test_acc={test_metrics['acc']:.2f}%"
        )

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            no_improve = 0
            best_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
            torch.save(
                {
                    "client_id": 1,
                    "model_state_dict": best_state,
                    "kd_method": "KD",
                    "kd_temperature": args.kd_temperature,
                    "kd_alpha": args.kd_alpha,
                    "server_model_architecture": args.teacher_model,
                    "teacher_model_architecture": args.teacher_model,
                    "client_model_architecture": args.student_model,
                    "epoch": epoch + 1,
                    "best_val_acc": best_val_acc,
                    "test_acc": test_metrics["acc"],
                    "test_f1": test_metrics["f1"],
                    "config": vars(args),
                    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                },
                save_dir / "kd_trained_models" / "client_001_kd_model.pth",
            )
        else:
            no_improve += 1

        if args.student_patience > 0 and no_improve >= args.student_patience:
            print(f"Student early stopping at epoch {epoch + 1}; best_val_acc={best_val_acc:.2f}%")
            break

    if best_state is not None:
        student.load_state_dict(best_state)
    final_test = evaluate(student, test_loader, device, "Student final test")
    summary = {
        "best_val_acc": best_val_acc,
        "final_test": final_test,
        "history": history,
        "time_sec": time.time() - start,
        "model_name": args.student_model,
        "param_count": param_count,
        "model_path": str(save_dir / "kd_trained_models" / "client_001_kd_model.pth"),
    }
    save_json(save_dir / "student_summary.json", summary)
    return student, summary


def build_parser():
    parser = argparse.ArgumentParser(description="Train Link11 teacher and KD student models.")
    parser.add_argument("--data_path", default="data/link11/link11_route_two_receivers_data.pkl")
    parser.add_argument("--save_dir", default="")
    parser.add_argument("--num_classes", type=int, default=7)
    parser.add_argument("--link11_snr_min", default="None")
    parser.add_argument("--link11_snr_max", default="None")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher_model", default="complex_resnet50_link11", choices=["complex_resnet50_link11"])
    parser.add_argument("--student_model", default="real_resnet20_link11", choices=["real_resnet20_link11"])
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--teacher_lr", type=float, default=5e-4)
    parser.add_argument("--student_lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--teacher_epochs", type=int, default=20)
    parser.add_argument("--student_epochs", type=int, default=10)
    parser.add_argument("--kd_temperature", type=float, default=4.0)
    parser.add_argument("--kd_alpha", type=float, default=0.7)
    parser.add_argument("--normalize_iq", action="store_true")
    parser.add_argument("--add_noise", action="store_true")
    parser.add_argument("--noise_type", choices=["awgn", "factor"], default="awgn")
    parser.add_argument("--noise_snr_db", type=float, default=15.0)
    parser.add_argument("--noise_factor", type=float, default=0.1)
    parser.add_argument("--teacher_patience", type=int, default=0)
    parser.add_argument("--student_patience", type=int, default=0)
    parser.add_argument("--teacher_init", default="")
    parser.add_argument("--student_init", default="")
    parser.add_argument("--skip_teacher", action="store_true")
    parser.add_argument("--skip_student", action="store_true")
    parser.add_argument("--limit_train_samples", type=int, default=0)
    parser.add_argument("--limit_val_samples", type=int, default=0)
    parser.add_argument("--limit_test_samples", type=int, default=0)
    return parser


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = Path(args.save_dir) if args.save_dir else EXPERIMENT_ROOT / "outputs" / f"link11_training_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "kd_trained_models").mkdir(parents=True, exist_ok=True)
    save_json(save_dir / "config.json", vars(args))

    print(f"save_dir={save_dir}")
    print(f"device={device}")
    loaders = make_loaders(args)

    teacher = None
    teacher_summary = None
    if args.skip_teacher:
        if not args.teacher_init:
            raise SystemExit("--skip_teacher requires --teacher_init")
        teacher = create_link11_model(args.teacher_model, args.num_classes).to(device)
        teacher.load_state_dict(load_state_dict(args.teacher_init, device), strict=False)
        teacher.eval()
        teacher_summary = {"loaded_from": args.teacher_init}
    else:
        teacher, teacher_summary = train_teacher(args, loaders, device, save_dir)

    student_summary = None
    if not args.skip_student:
        _, student_summary = train_student(args, teacher, loaders, device, save_dir)

    run_summary = {
        "save_dir": str(save_dir),
        "teacher": teacher_summary,
        "student": student_summary,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_json(save_dir / "run_summary.json", run_summary)
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

