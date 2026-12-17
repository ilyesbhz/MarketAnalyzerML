"""Fine-tune a French transformer (CamemBERT) for seniority; tested on the 500 held-out postings.

    python -m src.models.seniority_finetune          (needs a CUDA build of PyTorch and a GPU)

Same data as seniority_classifier: the 556 hand labels outside the test set and the rules' labels for
7,152 other postings (weak supervision). The hand labels are split 80 / 20: the 80% join the weak
labels for training (weighted 5 times), the 20% are a validation set used only to choose the best
epoch and the threshold of the hybrid (rules first, the model replaces their answer above that
probability). The 500 held-out postings of level2 are scored once at the end.

Model: almanach/camembert-base (110M parameters) with a classification head, fine-tuned end to end on
each posting's "experience sentences" (title + sentences about experience, years or a level), up to
256 tokens; AdamW, learning rate 3e-5 with linear warm-up and decay, 3 epochs, batch 16, mixed
precision, class-balanced weighted cross-entropy.

Writes data/models/seniority_finetune_metrics.json.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config
from src.evaluation.score_gold import predictions_path
from src.models.seniority_classifier import CLASSES, THRESHOLDS, diff_ci, hybrid, load, scores

MODEL = "almanach/camembert-base"
MAX_LEN, BATCH, EPOCHS, LR, HAND_WEIGHT, SEED = 256, 16, 3, 3e-5, 5.0, 0
OUT = config.MODEL_DIR / "seniority_finetune_metrics.json"


def encode(tok, texts):
    enc = tok(list(texts), truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


@torch.no_grad()
def predict_proba(model, tok, texts, device):
    model.eval()
    ids, mask = encode(tok, texts)
    out = []
    for i in range(0, len(ids), 64):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids[i:i + 64].to(device), attention_mask=mask[i:i + 64].to(device)).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.vstack(out)


def fine_tune(train, weights, validation, device, seed=SEED, log=print):
    """CamemBERT fine-tuned on train["cue"] / train["seniority"] (one weight per posting); the epoch with the
    best accuracy on validation is kept. Returns the model, its tokenizer and the history."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    y = train["seniority"].map(CLASSES.index).to_numpy()
    counts = np.bincount(y, minlength=len(CLASSES))
    class_w = torch.tensor(len(y) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float, device=device)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(CLASSES)).to(device)
    ids, mask = encode(tok, train["cue"])
    loader = DataLoader(TensorDataset(ids, mask, torch.tensor(y), torch.tensor(weights, dtype=torch.float)),
                        batch_size=BATCH, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w, reduction="none")

    best_acc, best_state, history = -1.0, None, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0, total = time.time(), 0.0
        for b, (bi, bm, by, bw) in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=bi.to(device), attention_mask=bm.to(device)).logits
            loss = (loss_fn(logits.float(), by.to(device)) * bw.to(device)).sum() / bw.to(device).sum()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            if b % 100 == 0:
                log(f"  epoch {epoch} batch {b}/{len(loader)} loss {total / b:.3f}")
        p_va = predict_proba(model, tok, validation["cue"], device)
        acc = accuracy_score(validation["seniority"], np.asarray(CLASSES)[p_va.argmax(axis=1)])
        history.append({"epoch": epoch, "train_loss": total / len(loader), "validation_accuracy": acc})
        log(f"epoch {epoch}: train loss {total / len(loader):.3f} | validation accuracy {acc:.3f} | "
            f"{time.time() - t0:.0f} s")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tok, history


def main():
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible to PyTorch: install a CUDA build of torch first.")
    device = torch.device("cuda")
    hand, weak, test = load()
    hand_tr, hand_va = train_test_split(hand, test_size=0.2, stratify=hand["seniority"], random_state=SEED)
    train = pd.concat([weak, hand_tr], ignore_index=True)
    weights = np.r_[np.ones(len(weak)), np.full(len(hand_tr), HAND_WEIGHT)]
    print(f"Train: {len(weak)} weak + {len(hand_tr)} hand | validation: {len(hand_va)} hand | test: {len(test)} "
          f"| GPU: {torch.cuda.get_device_name(0)}")
    model, tok, history = fine_tune(train, weights, hand_va, device)
    best_epoch = max(history, key=lambda h: h["validation_accuracy"])["epoch"]

    p_va = predict_proba(model, tok, hand_va["cue"], device)
    acc_t = {t: accuracy_score(hand_va["seniority"], hybrid(hand_va["rules"].to_numpy(), p_va, t)) for t in THRESHOLDS}
    t = max(acc_t, key=lambda k: (round(acc_t[k], 6), k))
    print(f"Best epoch {best_epoch}; hybrid threshold {t} (validation {acc_t[t]:.3f} vs rules "
          f"{accuracy_score(hand_va['seniority'], hand_va['rules']):.3f})")

    p_te = predict_proba(model, tok, test["cue"], device)
    yt, rules = test["seniority"].to_numpy(), test["rules"].to_numpy()
    llm = test[["job_id"]].merge(pd.read_csv(predictions_path("level2"), dtype=str)[["job_id", "seniority_llm"]],
                                 on="job_id", how="left")["seniority_llm"].to_numpy()
    preds = {"rules": rules, "LLM qwen3.5:4b": llm, "CamemBERT fine-tuned": np.asarray(CLASSES)[p_te.argmax(axis=1)],
             f"hybrid: rules + CamemBERT (p >= {t})": hybrid(rules, p_te, t)}
    results = {}
    print(f"\nTest: {len(test)} held-out postings")
    for name, p in preds.items():
        results[name] = scores(yt, p)
        if name != "rules":
            results[name]["accuracy_minus_rules_ci95"] = diff_ci(yt, p, rules)
        r, ci = results[name], results[name].get("accuracy_minus_rules_ci95")
        lv = " ".join(f"{l[:3]} {r['levels'][l]['recall']:.2f}/{(r['levels'][l]['precision'] or 0):.2f}"
                      for l in CLASSES[:-1])
        print(f"  {name:<40} acc {r['accuracy']:.3f} | F1 {r['macro_f1']:.3f} | {lv}"
              + (f" | vs rules [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""))
    OUT.write_text(json.dumps({"model": MODEL, "max_len": MAX_LEN, "epochs": EPOCHS, "lr": LR, "batch": BATCH,
                               "hand_weight": HAND_WEIGHT, "train_weak": len(weak), "train_hand": len(hand_tr),
                               "validation_hand": len(hand_va), "history": history, "best_epoch": best_epoch,
                               "hybrid_threshold": t, "test": results}, indent=1), encoding="utf-8")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
