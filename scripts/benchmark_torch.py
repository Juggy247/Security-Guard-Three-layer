"""The torch part of a benchmark run, and the command line that starts one run.

TorchBackend has the seven methods that scripts.benchmark_run.run_one calls. Everything that decides what is
trained, selected and kept lives in the tested files (benchmark_train, benchmark_run); this file only does the
tensor work, so it is checked by a --smoke run rather than by unit tests (see the commit message)."""
import argparse
import math
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scripts.benchmark_metrics import predict, rates
from scripts.benchmark_run import SETTINGS, run_one
from scripts.benchmark_runs import Run
from scripts.benchmark_train import batch_indices, best_epoch, decay_groups, lr_factor, should_stop


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TorchBackend:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(self, name, seed):
        """The seed is set before the model is built, so that the new classification head starts the same way
        for the same seed. fp32 is enforced with .float() whatever dtype the checkpoint was stored in."""
        set_seed(seed)
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=2, id2label={0: "benign", 1: "attack"}, label2id={"benign": 0, "attack": 1})
        return model.float().to(self.device), tokenizer

    def count_tokens(self, tokenizer):
        return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])

    def window(self, tokenizer, max_length):
        return max_length - tokenizer.num_special_tokens_to_add(pair=False)

    def _encode(self, tokenizer, texts, settings):
        batch = tokenizer(list(texts), truncation=True, max_length=settings["max_length"], padding=True,
                          return_tensors="pt")
        return {k: v.to(self.device) for k, v in batch.items()}

    def predict(self, model, tokenizer, texts, settings):
        """The attack probability (softmax of class 1) of each text, in order."""
        model.eval()
        size, out = settings["batch_size"], []
        with torch.no_grad():
            for i in range(0, len(texts), size):
                logits = model(**self._encode(tokenizer, texts[i:i + size], settings)).logits
                out.extend(torch.softmax(logits.float(), dim=-1)[:, 1].tolist())
        return out

    def train(self, model, tokenizer, train_rows, selection_rows, lr, seed, settings):
        """AdamW with weight decay on matrices only, linear warmup and decay, gradient clipping, early stopping on
        the validation F1 at 0.5 of the selection rows. The weights of the best epoch are put back at the end."""
        decay, no_decay = decay_groups(model.named_parameters())
        optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": settings["weight_decay"]},
                                       {"params": no_decay, "weight_decay": 0.0}], lr=lr)
        steps = settings["max_epochs"] * math.ceil(len(train_rows) / settings["batch_size"])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, steps, settings["warmup_ratio"]))
        selection_texts = [r["prompt"] for r in selection_rows]
        selection_labels = [r["label"] for r in selection_rows]
        f1s, best_state = [], None
        for epoch in range(1, settings["max_epochs"] + 1):
            model.train()
            for batch in batch_indices(len(train_rows), settings["batch_size"], seed, epoch):
                inputs = self._encode(tokenizer, [train_rows[i]["prompt"] for i in batch], settings)
                labels = torch.tensor([train_rows[i]["label"] for i in batch], device=self.device)
                loss = F.cross_entropy(model(**inputs).logits.float(), labels)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
                optimizer.step()
                scheduler.step()
            probs = self.predict(model, tokenizer, selection_texts, settings)
            f1s.append(rates(selection_labels, predict(probs, settings["selection_threshold"]))["f1"])
            if f1s[-1] is not None and best_epoch(f1s) == epoch:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if should_stop(f1s, settings["patience"]):
                break
        best = best_epoch(f1s)
        model.load_state_dict(best_state)
        return {"best_epoch": best, "f1_by_epoch": f1s, "epochs_run": len(f1s)}

    def save(self, model, tokenizer, folder):
        model.save_pretrained(folder)
        tokenizer.save_pretrained(folder)

    def gpu_name(self):
        return torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu"


def code_commit():
    """The commit the code is at, with '-dirty' when a tracked file has changes, so a result says what ran."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                           check=True).stdout.strip()
    return head + ("-dirty" if dirty else "")


def main():
    p = argparse.ArgumentParser(description="Run one benchmark run (model, learning rate, seed).")
    p.add_argument("--model", required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--root", required=True, help="where runs/ and checkpoints/ are written")
    p.add_argument("--data", default="data/v2/final")
    p.add_argument("--smoke", type=int, default=0, help="N: run on a tiny subset (N pairs, N rows per label), under root/smoke")
    a = p.parse_args()
    status = run_one(Run(a.model, a.lr, a.seed), Path(a.root), Path(a.data), TorchBackend(), code_commit(),
                     settings=SETTINGS, smoke=a.smoke)
    print(status)


if __name__ == "__main__":
    main()
