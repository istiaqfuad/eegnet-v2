import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class ModelEma:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_p, p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for ema_b, b in zip(self.shadow.buffers(), model.buffers()):
            ema_b.copy_(b)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()


def mixup_data(x, y, alpha=0.3):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(x.size(0)).to(x.device)
    return lam * x + (1 - lam) * x[index], y, y[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_one_epoch(model, loader, optimizer, criterion, device, use_mixup=True, ema=None):
    model.train()
    total_loss, n_batches = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        if use_mixup and np.random.random() > 0.4:
            x_m, y_a, y_b, lam = mixup_data(x, y, alpha=0.3)
            loss = mixup_criterion(criterion, model(x_m), y_a, y_b, lam)
        else:
            loss = criterion(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if ema is not None:
            ema.update(model)
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += model(x).argmax(1).eq(y).sum().item()
            total += y.size(0)
    return correct / total


def evaluate_acc_loss(model, loader, device):
    """Return (accuracy, mean cross-entropy loss) over a loader."""
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += F.cross_entropy(logits, y, reduction='sum').item()
            correct += logits.argmax(1).eq(y).sum().item()
            total += y.size(0)
    return correct / total, loss_sum / max(total, 1)


def pretrain_model(X_pretrain, y_pretrain, model_class, device, save_path=None,
                   epochs=200, batch_size=64, lr=0.001, weight_decay=0.02,
                   n_classes=4, n_channels=22, num_workers=0):
    from dataset import BCIDataset

    print(f"    Pre-training on {len(X_pretrain)} trials")
    train_dataset = BCIDataset(X_pretrain, y_pretrain, augment=True, use_sr=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, worker_init_fn=_seed_worker,
                              persistent_workers=num_workers > 0)

    model = model_class(n_classes=n_classes, n_channels=n_channels).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss, best_state = float('inf'), None
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 50 == 0:
            print(f"      Pretrain epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}", flush=True)

    if best_state is not None and save_path:
        torch.save(best_state, save_path)
        print(f"    Saved pretrained model to {save_path}")
    return best_state


def _build_optim_sched(model, lr, weight_decay, max_lr, n_epochs, steps_per_epoch):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, epochs=max(1, n_epochs), steps_per_epoch=steps_per_epoch,
        pct_start=0.15, anneal_strategy='cos',
    )
    return optimizer, scheduler


def tent_adapt(model, loader, device, steps=1, lr=1e-3, div_weight=1.0, log_history=False):
    """Label-free source-free test-time adaptation via Information Maximization (SHOT-style).

    `steps` counts FULL PASSES over `loader`: with B batches per pass this is
    steps*B gradient updates (e.g. steps=5 over a 576-trial session at batch 64
    is ~45 updates). The CLI `--tta_steps` uses these same units.

    Adapts ONLY the BatchNorm affine params (gamma, beta) on the target subject's
    UNLABELLED trials; BN uses batch statistics. The loss is
        L = E[H(p)]  -  div_weight * H(E[p])
    i.e. minimise per-sample (conditional) entropy to sharpen predictions, while
    MAXIMISING the batch marginal entropy so the model cannot collapse all trials to
    one class (the failure mode of plain entropy-min / Tent on hard subjects).
    div_weight=0 reduces to plain Tent (entropy-only) — used for the ablation. No labels
    are used -> honest, transductive. Natural for LOSO. Returns an adapted deep copy.

    Correct TTA mode (cf. Tent, Wang et al. 2020): the network is in eval() so DROPOUT
    IS OFF and only BN layers are switched to batch statistics (track_running_stats=False
    makes BN use batch stats in eval mode). Gradients flow only to BN weight/bias.
    """
    model = copy.deepcopy(model)
    model.eval()                                   # dropout OFF during adaptation
    params = []
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.track_running_stats = False           # use batch statistics even in eval mode
            m.running_mean = None
            m.running_var = None
            if m.affine:
                m.weight.requires_grad_(True)
                m.bias.requires_grad_(True)
                params += [m.weight, m.bias]
            else:
                for p in m.parameters(recurse=False):
                    p.requires_grad_(False)
        else:
            for p in m.parameters(recurse=False):
                p.requires_grad_(False)
    if not params:
        return model
    n_adapted = sum(p.numel() for p in params)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_adapted == n_trainable, \
        f"TTA leak: {n_trainable - n_adapted} non-BN params still trainable"
    opt = torch.optim.Adam(params, lr=lr)
    history = []
    n_classes = None
    for step in range(steps):
        for x, _ in loader:                          # labels present in the loader are IGNORED
            x = x.to(device)
            p = model(x).softmax(1)
            if n_classes is None:
                n_classes = p.shape[1]
            cond_ent = -(p * p.clamp_min(1e-8).log()).sum(1).mean()   # minimise
            pbar = p.mean(0)
            div = -(pbar * pbar.clamp_min(1e-8).log()).sum()          # maximise (anti-collapse)
            loss = cond_ent - div_weight * div                        # div_weight=0 -> plain Tent
            opt.zero_grad()
            loss.backward()
            opt.step()
            if log_history:
                history.append({
                    'step': step,
                    'cond_ent': float(cond_ent.detach()),
                    'marginal_ent': float(div.detach()),
                    'loss': float(loss.detach()),
                    'pred_hist': p.argmax(1).bincount(minlength=n_classes).tolist(),
                })
    if log_history:
        model._tta_history = history   # diagnostics only (per-step entropies + class histogram)
    model.eval()
    return model


def tta_sanity_check(model_class, device, n_classes=4, n_channels=22, n_trials=32, n_time=1000):
    """Regression check for tent_adapt: exactly the BN affine parameters are trainable
    (176 for UnifiedEEGNet), dropout is inactive during adaptation, non-BN weights are
    bit-identical afterwards, and BN uses batch statistics. Raises AssertionError on any
    violation; returns the number of adapted parameters."""
    from dataset import BCIDataset
    model = model_class(n_classes=n_classes, n_channels=n_channels).to(device)
    # snapshot every parameter before adaptation
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    # dropout must exist for the check to be meaningful
    assert any(isinstance(m, nn.Dropout) for m in model.modules()), "model has no Dropout layers"
    loader = DataLoader(BCIDataset(np.random.randn(n_trials, n_channels, n_time).astype(np.float32),
                                    np.random.randint(0, n_classes, n_trials),
                                    augment=False, use_sr=False),
                         batch_size=16, shuffle=False)
    adapted = tent_adapt(model, loader, device, steps=2, log_history=True)
    # 1) all BN modules use batch statistics (running stats disabled)
    for m in adapted.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            assert m.track_running_stats is False and m.running_mean is None \
                and m.running_var is None, "BN not in batch-stats mode"
    # 2) dropout inactive
    for m in adapted.modules():
        if isinstance(m, nn.Dropout):
            assert m.training is False, "dropout still in training mode after tent_adapt"
    # 3) exactly the BN affine params changed, everything else bit-identical
    bn_affine_keys = set()
    for name, m in adapted.named_modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) and m.affine:
            bn_affine_keys.add(f'{name}.weight')
            bn_affine_keys.add(f'{name}.bias')
    n_changed = 0
    for k, v in adapted.state_dict().items():
        if not torch.equal(v.detach().cpu(), before[k].detach().cpu()):
            assert k in bn_affine_keys, f"non-BN-affine param changed during TTA: {k}"
            n_changed += 1
    assert n_changed == len(bn_affine_keys) and n_changed > 0, \
        f"expected all {len(bn_affine_keys)} BN affine tensors to change, {n_changed} did"
    n_params = sum(v.numel() for k, v in adapted.state_dict().items() if k in bn_affine_keys)
    assert hasattr(adapted, '_tta_history') and len(adapted._tta_history) > 0, "no TTA history logged"
    print(f"    [tta-sanity] OK: {n_params} BN affine params adapted "
          f"({len(bn_affine_keys)} tensors), dropout off, non-BN weights frozen")
    return n_params


def _seed_worker(worker_id):
    """Give each DataLoader worker a distinct numpy RNG stream (fork would
    otherwise duplicate the parent state and repeat augmentations)."""
    np.random.seed((torch.initial_seed() + worker_id) % 2**32)


def train_model(X_train, y_train, X_val, y_val, X_test, y_test, model_class, device,
                seed=42, epochs=500, batch_size=64,
                lr=0.001, weight_decay=0.02, max_lr=0.005,
                label_smoothing=0.1, patience=150,
                pretrained_state=None, use_ema=True, ema_decay=0.999,
                use_focal_loss=False, expand=1, refit=False, tta_steps=0, tta_lr=1e-3,
                tta_div=1.0, n_classes=4, n_channels=22, num_workers=0):
    """Leak-free training.

    Model selection and early stopping use ONLY the validation set (X_val/y_val),
    which is carved from the training data and never includes test trials. The test
    set (X_test/y_test) is evaluated exactly once, at the end.

    expand: replicate augmented training epochs (more aug variety / steps per epoch).
    refit: after picking the best epoch on val, refit a fresh model on train+val for
           that many epochs (no val peeking), then test once. Uses all session-1 data
           for the final fit while keeping epoch-count selection leak-free.
    num_workers: DataLoader workers for the AUGMENTED train loader only (val/test
           loaders stay in-process; they are small and unaugmented).
    """
    from dataset import BCIDataset

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_dataset = BCIDataset(X_train, y_train, augment=True, use_sr=True, expand=expand)
    val_dataset = BCIDataset(X_val, y_val, augment=False, use_sr=False)
    test_dataset = BCIDataset(X_test, y_test, augment=False, use_sr=False)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, worker_init_fn=_seed_worker,
                              persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = model_class(n_classes=n_classes, n_channels=n_channels).to(device)
    if pretrained_state is not None:
        # strict: a shape mismatch means the checkpoint came from a different
        # architecture/preprocessing and must fail loudly, not half-load.
        model.load_state_dict(pretrained_state, strict=True)
        print(f"      Loaded pretrained weights (seed {seed})", flush=True)

    ema = ModelEma(model, decay=ema_decay) if use_ema else None

    criterion = FocalLoss(gamma=2.0) if use_focal_loss else nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer, scheduler = _build_optim_sched(model, lr, weight_decay, max_lr, epochs, len(train_loader))

    # Selection is on the VALIDATION set only. Primary key: val acc (higher better);
    # tie-break: val loss (lower better) — the val set is small, so the loss tie-break
    # stabilises checkpoint choice.
    best_val_acc, best_val_loss, best_state, best_epoch, no_improve = -1.0, float('inf'), None, 0, 0
    for epoch in range(epochs):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device, use_mixup=True, ema=ema)
        scheduler.step()
        eval_model = ema.shadow if ema is not None else model
        val_acc, val_loss = evaluate_acc_loss(eval_model, val_loader, device)
        if (epoch + 1) % 50 == 0:
            print(f"      Epoch {epoch+1}/{epochs}, TrLoss: {loss:.4f}, "
                  f"ValAcc: {val_acc:.4f}, ValLoss: {val_loss:.4f}", flush=True)
        improved = (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss)
        if improved:
            best_val_acc, best_val_loss, best_epoch = val_acc, val_loss, epoch
            best_state = {k: v.cpu().clone() for k, v in eval_model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"      Early stop at epoch {epoch+1} (no val improve for {patience} epochs)", flush=True)
            break

    if refit:
        # Refit a fresh model on train+val for the val-selected #epochs, then test once.
        n_ep = best_epoch + 1
        Xtv = np.concatenate([X_train, X_val], axis=0)
        ytv = np.concatenate([y_train, y_val], axis=0)
        refit_ds = BCIDataset(Xtv, ytv, augment=True, use_sr=True, expand=expand)
        refit_loader = DataLoader(refit_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        torch.manual_seed(seed)
        np.random.seed(seed)
        rmodel = model_class(n_classes=n_classes, n_channels=n_channels).to(device)
        if pretrained_state is not None:
            rmodel.load_state_dict(pretrained_state, strict=True)
        rcrit = FocalLoss(gamma=2.0) if use_focal_loss else nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        ropt, rsched = _build_optim_sched(rmodel, lr, weight_decay, max_lr, n_ep, len(refit_loader))
        for _ in range(n_ep):
            train_one_epoch(rmodel, refit_loader, ropt, rcrit, device, use_mixup=True, ema=None)
            rsched.step()
        test_acc = evaluate(rmodel, test_loader, device)
        print(f"      Best ValAcc: {best_val_acc:.4f} @ep{best_epoch+1} "
              f"-> REFIT(train+val,{n_ep}ep) Test (single eval): {test_acc:.4f}", flush=True)
        return test_acc

    # Final, single evaluation on the held-out TEST set with the val-selected checkpoint.
    final_model = ema.shadow if ema is not None else model
    if best_state is not None:
        final_model.load_state_dict(best_state)
    test_acc = evaluate(final_model, test_loader, device)
    msg = f"      Best ValAcc: {best_val_acc:.4f} -> Test (single eval): {test_acc:.4f}"

    if tta_steps > 0:
        # Label-free test-time adaptation on the held-out subject (transductive).
        adapted = tent_adapt(final_model, test_loader, device, steps=tta_steps, lr=tta_lr,
                             div_weight=tta_div)
        tta_acc = evaluate(adapted, test_loader, device)
        msg += f" | +TTA({tta_steps},div{tta_div}): {tta_acc:.4f}"
        test_acc = tta_acc
    print(msg, flush=True)
    return test_acc
