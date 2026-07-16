import copy
import random

import numpy as np
import torch
import torch.nn.functional as F

from torch import nn
from torch.utils.data import DataLoader, Dataset


def compute_rotations(images, targets, total_classes):
    images_rot = torch.cat([torch.rot90(images, k, (2, 3)) for k in range(1, 4)], dim=0)
    target_rot = torch.cat([(targets + total_classes * k) for k in range(1, 4)], dim=0)
    return torch.cat((images, images_rot), dim=0), torch.cat((targets, target_rot), dim=0)


class SampledDataset(Dataset):
    def __init__(self, distributions, samples, total_classes):
        self.distributions = distributions
        self.samples = int(samples)
        self.total_classes = int(total_classes)

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        y = random.randint(0, self.total_classes - 1)
        return self.distributions[y].sample(), y


class LinearMap(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.proj = nn.Linear(feat_dim, feat_dim, bias=False)

    def forward(self, x, context=None):
        return self.proj(x)


class MLPMap(nn.Module):
    def __init__(self, feat_dim, multiplier):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, multiplier * feat_dim),
            nn.GELU(),
            nn.Linear(multiplier * feat_dim, feat_dim),
        )

    def forward(self, x, context=None):
        return self.net(x)


class CrossAttentionMap(nn.Module):
    def __init__(self, feat_dim, num_tokens=8, num_heads=2):
        super().__init__()
        if feat_dim % num_tokens != 0:
            num_tokens = 1
        self.num_tokens = num_tokens
        self.token_dim = feat_dim // num_tokens
        if self.token_dim % num_heads != 0:
            num_heads = 1
        self.in_proj = nn.Linear(feat_dim, feat_dim)
        self.norm_attn = nn.LayerNorm(self.token_dim)
        self.attn = nn.MultiheadAttention(self.token_dim, num_heads=num_heads, batch_first=True, dropout=0.0)
        self.norm_ffn = nn.LayerNorm(self.token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.token_dim, 4 * self.token_dim),
            nn.SiLU(),
            nn.Linear(4 * self.token_dim, self.token_dim),
        )
        self.out_norm = nn.LayerNorm(feat_dim)
        self.out = nn.Linear(feat_dim, feat_dim)

    def forward(self, x, context=None):
        h = self.in_proj(x).reshape(x.size(0), self.num_tokens, self.token_dim)
        h_norm = self.norm_attn(h)
        attended, _ = self.attn(h_norm, h_norm, h_norm, need_weights=False)
        h = h + attended
        h = h + self.ffn(self.norm_ffn(h))
        h = h.reshape(x.size(0), -1)
        return x + self.out(self.out_norm(h))


class SwiGLUExpert(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        hidden = 4 * feat_dim
        self.w12 = nn.Linear(feat_dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, feat_dim)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class SparseMoEMap(nn.Module):
    def __init__(self, feat_dim, num_experts=4):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.router = nn.Linear(feat_dim, num_experts)
        self.experts = nn.ModuleList([SwiGLUExpert(feat_dim) for _ in range(num_experts)])
        self.out = nn.Linear(feat_dim, feat_dim)

    def forward(self, x, context=None):
        route_input = self.norm(x)
        expert_id = torch.argmax(self.router(route_input), dim=-1)
        y = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = expert_id == i
            if mask.any():
                y[mask] = expert(x[mask])
        return x + self.out(y)


class BiCYC(nn.Module):
    """BiCYC reproduction for exemplar-free class-incremental learning."""

    def __init__(self, backbone, num_class, feat_dim=64, **kwargs):
        super().__init__()
        self.backbone = backbone
        self.num_class = int(num_class)
        self.feat_dim = int(feat_dim)
        self.device = kwargs['device']

        self.init_cls_num = int(kwargs['init_cls_num'])
        self.inc_cls_num = int(kwargs['inc_cls_num'])
        self.task_num = int(kwargs['task_num'])

        self.N = int(kwargs.get('N', 10000))
        self.S = self.feat_dim
        self.alpha = float(kwargs.get('alpha', 1.0))
        self.beta = float(kwargs.get('beta', 1.0))
        self.lamb = float(kwargs.get('lamb', 5.0))
        self.lambda_bi = float(kwargs.get('lambda_bi', self.lamb))
        self.lambda_new_old = float(kwargs.get('lambda_new_old', self.lambda_bi))
        self.lambda_old_new = float(kwargs.get('lambda_old_new', self.lambda_bi))
        self.lambda_cycle = float(kwargs.get('lambda_cycle', 2.0))
        self.pair_preserve = bool(kwargs.get('pair_preserve', True))
        self.lambda_pair = float(kwargs.get('lambda_pair', 0.05))
        self.multiplier = int(kwargs.get('multiplier', 32))
        self.shrink = float(kwargs.get('shrink', 0.0))
        self.normalize = bool(kwargs.get('normalize', True))
        self.rotation = bool(kwargs.get('rotation', True))
        self.adaptation_strategy = str(kwargs.get('adaptation_strategy', 'full')).lower()
        self.classifier_type = str(kwargs.get('classifier', 'bayes')).lower()
        self.adapter_arch = str(kwargs.get('adapter_arch', 'mlp')).lower()

        self.lr_adapter = float(kwargs.get('lr_adapter', 0.01))
        self.DA_lr = float(kwargs.get('DA_lr', 0.0))
        self.DA_wd = float(kwargs.get('DA_wd', 0.0))
        self.clipgrad = float(kwargs.get('clipgrad', 1.0))
        self.separate_optimizer_groups = bool(kwargs.get('separate_optimizer_groups', False))

        self.adapter_finetune_epochs = int(kwargs.get('adapter_finetune_epochs', 100))
        self.adapter_finetune_milestones = kwargs.get('adapter_finetune_milestones', [30, 60, 90])
        self.prototype_batch_size = int(kwargs.get('prototype_batch_size', 128))
        self.linear_head_samples = int(kwargs.get('linear_head_samples', 10000))
        self.linear_head_epochs = int(kwargs.get('linear_head_epochs', 30))
        self.warmup_detach_epochs = int(kwargs.get('warmup_detach_epochs', 2))
        self.current_epoch = 0
        self.verbose = bool(kwargs.get('verbose', False))

        self.task_idx = 0
        self.current_start = 0
        self.current_classes = self.init_cls_num
        self.seen_cls = 0
        self.classes_in_tasks = []
        self.task_offsets = []

        self.current_head = None
        self.distiller = None
        self.adapter = None
        self.adapter_module = None
        self.old_backbone = None
        self.pseudo_head = None

        self.means = torch.empty((0, self.S), device=self.device)
        self.covs = torch.empty((0, self.S, self.S), device=self.device)
        self.covs_raw = torch.empty((0, self.S, self.S), device=self.device)
        self.covs_inverted = None

    def train(self, mode=True):
        super().train(mode)
        if self.old_backbone is not None:
            self.old_backbone.eval()
        if self.adapter_module is not None:
            self.adapter_module.eval()
        return self

    def _features(self, model, x):
        out = model(x)
        if isinstance(out, dict):
            return out['features']
        return out

    def _build_map(self):
        if self.adapter_arch == 'linear':
            return LinearMap(self.S)
        if self.adapter_arch == 'mlp':
            return MLPMap(self.S, self.multiplier)
        if self.adapter_arch == 'xattn':
            return CrossAttentionMap(self.S)
        if self.adapter_arch == 'moe':
            return SparseMoEMap(self.S)
        raise ValueError(f"BiCYC supports adapter_arch in ['mlp', 'linear', 'xattn', 'moe'], got {self.adapter_arch}")

    def before_task(self, task_idx, buffer, train_loader, test_loaders):
        self.task_idx = task_idx
        self.current_start = self.seen_cls
        self.current_classes = self.init_cls_num if task_idx == 0 else self.inc_cls_num
        self.task_offsets.append(self.current_start)
        self.classes_in_tasks.append(self.current_classes)

        local_classes = self.current_classes * 4 if task_idx == 0 and self.rotation else self.current_classes
        self.distiller = self._build_map().to(self.device)
        self.adapter = self._build_map().to(self.device)
        self.current_head = nn.Linear(self.S, local_classes).to(self.device)

        self.old_backbone = copy.deepcopy(self.backbone).to(self.device).eval()
        for param in self.old_backbone.parameters():
            param.requires_grad_(False)

        for param in self.backbone.parameters():
            param.requires_grad_(True)

        print(
            f"[BiCYC] task={task_idx}, classes={self.current_start}:{self.current_start + self.current_classes}, "
            f"head_classes={local_classes}, classifier={self.classifier_type}"
        )

    def prepare_train_loader(self, dataloader, config):
        batch_size = int(config['batch_size'])
        if self.task_idx == 0 and self.rotation:
            batch_size = max(1, batch_size // 4)
        return DataLoader(
            dataloader.dataset,
            batch_size=batch_size,
            num_workers=dataloader.num_workers,
            shuffle=True,
            drop_last=True,
            pin_memory=getattr(dataloader, 'pin_memory', False),
        )

    def before_epoch(self, epoch_idx):
        self.current_epoch = int(epoch_idx)

    def observe(self, data):
        x = data['image'].to(self.device, non_blocking=True)
        y = data['label'].view(-1).to(self.device, non_blocking=True)
        local_y = y - self.current_start

        if self.task_idx == 0 and self.rotation:
            x, local_y = compute_rotations(x, local_y, self.current_classes)

        features = torch.nan_to_num(self._features(self.backbone, x), nan=0.0, posinf=1e4, neginf=-1e4)
        if self.current_epoch < self.warmup_detach_epochs:
            features = features.detach()
        logits = self.current_head(features)
        cls_loss = F.cross_entropy(logits, local_y)

        total_loss, kd_loss = self._distill_bidirectional(cls_loss, features, x)

        if self.alpha > 0:
            total_loss = total_loss + self.alpha * self._loss_ac(features)

        if not torch.isfinite(total_loss):
            print(f"[BiCYC] non-finite loss sanitized at task {self.task_idx}, batch {data.get('batch_id', -1)}")
            total_loss = torch.nan_to_num(total_loss, nan=0.0, posinf=1e4, neginf=-1e4)

        pred = torch.argmax(logits, dim=1)
        acc = torch.sum(pred == local_y).item() / max(x.size(0), 1)

        if self.verbose and data.get('batch_id', 0) == 0:
            print(
                f"[BiCYC] task {self.task_idx} batch0 loss={float(total_loss.detach()):.4f} "
                f"ce={float(cls_loss.detach()):.4f} kd={float(kd_loss.detach()):.4f}"
            )

        return pred, acc, total_loss

    def _loss_ac(self, features):
        if features.size(0) < 2:
            return torch.zeros((), device=self.device)
        centered = features - features.mean(dim=0, keepdim=True)
        cov = centered.T @ centered / max(features.size(0) - 1, 1)
        cov = self._symmetrize(cov)
        chol = self._safe_cholesky(cov)
        diag = torch.nan_to_num(torch.diag(chol), nan=0.0, posinf=self.beta, neginf=0.0)
        return -torch.clamp(diag, max=self.beta).mean()

    def _pairwise_geom_loss(self, z_ref, z_hat, metric='cos'):
        if z_ref.shape[0] > 128:
            idx = torch.randperm(z_ref.shape[0], device=z_ref.device)[:128]
            z_ref = z_ref[idx]
            z_hat = z_hat[idx]
        if metric == 'cos':
            ref = F.normalize(z_ref, dim=1) @ F.normalize(z_ref, dim=1).T
            hat = F.normalize(z_hat, dim=1) @ F.normalize(z_hat, dim=1).T
            return F.mse_loss(hat, ref)
        return F.mse_loss(torch.cdist(z_hat, z_hat), torch.cdist(z_ref, z_ref))

    def _distill_bidirectional(self, base_loss, features, images):
        if self.task_idx == 0:
            return base_loss, torch.zeros((), device=self.device)

        with torch.no_grad():
            z_old = torch.nan_to_num(self._features(self.old_backbone, images), nan=0.0, posinf=1e4, neginf=-1e4)

        z_new = features
        z_old_hat = self.distiller(z_new, z_old)
        z_new_hat = self.adapter(z_old, z_new.detach())

        loss_new2old = F.mse_loss(z_old_hat, z_old)
        loss_old2new = F.mse_loss(z_new_hat, z_new.detach())
        loss_cycle_new = F.mse_loss(self.adapter(z_old_hat.detach(), z_new.detach()), z_new.detach())
        loss_cycle_old = F.mse_loss(self.distiller(z_new_hat.detach(), z_old.detach()), z_old.detach())

        loss_pair = torch.zeros((), device=self.device)
        if self.pair_preserve and self.lambda_pair > 0:
            loss_pair = self._pairwise_geom_loss(z_new.detach(), z_new_hat)
            loss_pair = loss_pair + self._pairwise_geom_loss(z_old.detach(), z_old_hat)

        kd_loss = (
            self.lambda_new_old * loss_new2old
            + self.lambda_old_new * loss_old2new
            + self.lambda_cycle * (loss_cycle_new + loss_cycle_old)
            + self.lambda_pair * loss_pair
        )
        return base_loss + kd_loss, kd_loss

    def after_backward(self):
        params = [p for p in self.parameters() if p.requires_grad and p.grad is not None]
        for param in params:
            param.grad.data = torch.nan_to_num(param.grad.data, nan=0.0, posinf=self.clipgrad, neginf=-self.clipgrad)
        if params:
            torch.nn.utils.clip_grad_norm_(params, self.clipgrad)

    def after_task(self, task_idx, buffer, train_loader, test_loaders):
        eval_trfms = self._get_eval_transform(test_loaders, task_idx, train_loader)

        if task_idx > 0 and self.adaptation_strategy != 'none':
            print("[BiCYC] adapting old Gaussian prototypes")
            self._adapt_distributions(train_loader)

        print("[BiCYC] creating Gaussian prototypes for current task")
        self._create_distributions(train_loader, eval_trfms)
        self._prepare_covariance_inverse()

        self.seen_cls += self.current_classes
        self.adapter_module = copy.deepcopy(self.adapter).eval() if self.adapter is not None else None

        if self.classifier_type == 'linear':
            self._train_linear_head()

    def _get_eval_transform(self, test_loaders, task_idx, train_loader):
        if isinstance(test_loaders, (list, tuple)):
            return test_loaders[min(task_idx, len(test_loaders) - 1)].dataset.trfms
        if hasattr(test_loaders.dataset, 'trfms'):
            return test_loaders.dataset.trfms
        return train_loader.dataset.trfms

    def _filter_dataset_by_class(self, dataset, class_id, trfms):
        labels = np.asarray(dataset.labels)
        idx = np.where(labels == class_id)[0]
        ds = copy.copy(dataset)
        if isinstance(dataset.images, np.ndarray):
            ds.images = dataset.images[idx]
            ds.labels = labels[idx].tolist()
        else:
            ds.images = [dataset.images[i] for i in idx]
            ds.labels = labels[idx].tolist()
        ds.trfms = trfms
        return ds

    @torch.no_grad()
    def _create_distributions(self, train_loader, eval_trfms):
        self.backbone.eval()
        new_means = torch.zeros((self.current_classes, self.S), device=self.device)
        new_covs = torch.zeros((self.current_classes, self.S, self.S), device=self.device)
        new_covs_raw = torch.zeros((self.current_classes, self.S, self.S), device=self.device)

        for local_c in range(self.current_classes):
            class_id = self.current_start + local_c
            class_dataset = self._filter_dataset_by_class(train_loader.dataset, class_id, eval_trfms)
            loader = DataLoader(
                class_dataset,
                batch_size=self.prototype_batch_size,
                num_workers=train_loader.num_workers,
                shuffle=False,
                drop_last=False,
            )

            class_features = torch.empty((2 * len(class_dataset), self.S), device=self.device)
            offset = 0
            for batch in loader:
                images = batch['image'].to(self.device, non_blocking=True)
                bsz = images.size(0)
                feats = torch.nan_to_num(self._features(self.backbone, images), nan=0.0, posinf=1e4, neginf=-1e4)
                feats_flip = torch.nan_to_num(
                    self._features(self.backbone, torch.flip(images, dims=(3,))),
                    nan=0.0,
                    posinf=1e4,
                    neginf=-1e4,
                )
                class_features[offset:offset + bsz] = feats
                class_features[offset + bsz:offset + 2 * bsz] = feats_flip
                offset += 2 * bsz

            mu = class_features.mean(dim=0)
            cov_raw = self._cov(class_features)
            cov = self.shrink_cov(cov_raw, self.shrink)
            if self.adaptation_strategy == 'diag':
                cov = torch.diag(torch.diag(cov))

            new_means[local_c] = mu
            new_covs[local_c] = cov
            new_covs_raw[local_c] = cov_raw

        self.means = torch.cat([self.means, new_means], dim=0)
        self.covs = torch.cat([self.covs, new_covs], dim=0)
        self.covs_raw = torch.cat([self.covs_raw, new_covs_raw], dim=0)

    def _adapt_distributions(self, train_loader):
        if self.means.numel() == 0:
            return

        adapter = copy.deepcopy(self.adapter).to(self.device)
        adapter.train()
        optimizer, scheduler = self._get_adapter_optimizer(adapter.parameters())
        loader = DataLoader(
            train_loader.dataset,
            batch_size=train_loader.batch_size,
            num_workers=train_loader.num_workers,
            shuffle=True,
            drop_last=True,
        )

        for epoch in range(self.adapter_finetune_epochs):
            epoch_loss = 0.0
            seen = 0
            for batch in loader:
                images = batch['image'].to(self.device, non_blocking=True)
                optimizer.zero_grad()
                with torch.no_grad():
                    z_new = torch.nan_to_num(self._features(self.backbone, images), nan=0.0, posinf=1e4, neginf=-1e4)
                    z_old = torch.nan_to_num(self._features(self.old_backbone, images), nan=0.0, posinf=1e4, neginf=-1e4)
                z_old_to_new = adapter(z_old, z_new)
                loss = F.mse_loss(z_old_to_new, z_new)
                if self.alpha > 0:
                    loss = loss + self.alpha * self._loss_ac(z_old_to_new)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), self.clipgrad)
                optimizer.step()
                epoch_loss += float(loss.detach()) * images.size(0)
                seen += images.size(0)
            scheduler.step()
            if self.verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == self.adapter_finetune_epochs):
                print(f"[BiCYC] adapter epoch {epoch + 1:03d}/{self.adapter_finetune_epochs} loss={epoch_loss / max(seen, 1):.4f}")

        adapter.eval()
        old_means = self.means.clone()
        old_covs = self.covs.clone()
        with torch.no_grad():
            if self.adaptation_strategy == 'mean':
                self.means = adapter(self.means)
            elif self.adaptation_strategy in ('full', 'diag'):
                for c in range(old_means.size(0)):
                    dist = self._safe_mvn(old_means[c], old_covs[c])
                    samples = dist.sample((self.N,))
                    samples_new = adapter(samples)
                    cov = self.shrink_cov(self._cov(samples_new), self.shrink)
                    if self.adaptation_strategy == 'diag':
                        cov = torch.diag(torch.diag(cov))
                    self.means[c] = samples_new.mean(dim=0)
                    self.covs[c] = cov

        self.adapter = adapter

    def _prepare_covariance_inverse(self):
        covs = self.covs.clone()
        for i in range(covs.shape[0]):
            covs[i] = self._symmetrize(self.shrink_cov(covs[i], 3))
        if self.normalize:
            covs = self.norm_cov(covs)

        invs = []
        for i in range(covs.shape[0]):
            invs.append(self._safe_inverse(covs[i]))
        self.covs_inverted = torch.stack(invs, dim=0)

    def _train_linear_head(self):
        total_classes = self.means.size(0)
        distributions = [self._safe_mvn(self.means[c], self.covs[c]) for c in range(total_classes)]
        dataset = SampledDataset(distributions, self.linear_head_samples, total_classes)
        loader = DataLoader(dataset, batch_size=128, num_workers=0, shuffle=True)

        head = nn.Linear(self.S, total_classes).to(self.device)
        optimizer = torch.optim.SGD(head.parameters(), lr=0.1, weight_decay=5e-4, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[15], gamma=0.1)

        for epoch in range(self.linear_head_epochs):
            total_loss = 0.0
            seen = 0
            for x, y in loader:
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                optimizer.zero_grad()
                loss = F.cross_entropy(head(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), self.clipgrad)
                optimizer.step()
                total_loss += float(loss.detach()) * x.size(0)
                seen += x.size(0)
            scheduler.step()
            if self.verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == self.linear_head_epochs):
                print(f"[BiCYC] linear head epoch {epoch + 1:03d}/{self.linear_head_epochs} loss={total_loss / max(seen, 1):.4f}")

        self.pseudo_head = head.eval()

    @torch.no_grad()
    def inference(self, data):
        x = data['image'].to(self.device, non_blocking=True)
        y = data['label'].view(-1).to(self.device, non_blocking=True)
        features = torch.nan_to_num(self._features(self.backbone, x), nan=0.0, posinf=1e4, neginf=-1e4)

        if self.means.size(0) == 0:
            pred = torch.zeros_like(y)
            return pred, 0.0

        if self.classifier_type == 'linear':
            logits = self.pseudo_head(features)
            pred = torch.argmax(logits, dim=1)
        else:
            if self.normalize:
                diff = F.normalize(features.unsqueeze(1), p=2, dim=-1)
                diff = diff - F.normalize(self.means.unsqueeze(0), p=2, dim=-1)
            else:
                diff = features.unsqueeze(1) - self.means.unsqueeze(0)
            dist = diff.unsqueeze(2) @ self.covs_inverted.unsqueeze(0)
            dist = dist @ diff.unsqueeze(3)
            pred = torch.argmin(dist.squeeze(2).squeeze(2), dim=1)

        acc = torch.sum(pred == y).item() / max(x.size(0), 1)
        return pred, acc

    def forward(self, x):
        return self._features(self.backbone, x)

    def get_parameters(self, config):
        if self.current_head is None or self.distiller is None or self.adapter is None:
            return list(self.backbone.parameters())

        params = (
            list(self.backbone.parameters())
            + list(self.current_head.parameters())
            + list(self.distiller.parameters())
            + list(self.adapter.parameters())
        )

        base_lr = config['optimizer']['kwargs'].get('lr', 0.1)
        base_wd = config['optimizer']['kwargs'].get('weight_decay', 0.0)
        task_lr = base_lr * (0.1 if self.task_idx > 0 else 1.0)

        if not self.separate_optimizer_groups and self.DA_lr <= 0:
            return [{'params': params, 'lr': task_lr, 'weight_decay': base_wd}]

        return [
            {'params': self.backbone.parameters(), 'lr': task_lr, 'weight_decay': base_wd},
            {'params': self.current_head.parameters(), 'lr': task_lr, 'weight_decay': base_wd},
            {'params': self.distiller.parameters(), 'lr': self.DA_lr if self.DA_lr > 0 else task_lr,
             'weight_decay': self.DA_wd if self.DA_wd > 0 else base_wd},
            {'params': self.adapter.parameters(), 'lr': self.DA_lr if self.DA_lr > 0 else task_lr,
             'weight_decay': self.DA_wd if self.DA_wd > 0 else base_wd},
        ]

    def _get_adapter_optimizer(self, parameters):
        optimizer = torch.optim.SGD(parameters, lr=self.lr_adapter, weight_decay=5e-4, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[int(m) for m in self.adapter_finetune_milestones],
            gamma=0.1,
        )
        return optimizer, scheduler

    def _cov(self, features):
        features = torch.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4)
        if features.size(0) < 2:
            return torch.eye(features.size(1), device=features.device, dtype=features.dtype)
        centered = features - features.mean(dim=0, keepdim=True)
        return self._symmetrize(centered.T @ centered / max(features.size(0) - 1, 1))

    @torch.no_grad()
    def shrink_cov(self, cov, alpha1=1.0, alpha2=0.0):
        cov = self._symmetrize(cov)
        if alpha2 == -1.0:
            return cov + alpha1 * torch.eye(cov.shape[0], device=self.device, dtype=cov.dtype)
        diag_mean = torch.mean(torch.diagonal(cov))
        eye = torch.eye(cov.shape[0], device=self.device, dtype=cov.dtype)
        mask = eye == 0.0
        off_diag_mean = torch.mean(cov[mask]) if mask.any() else torch.tensor(0.0, device=self.device, dtype=cov.dtype)
        return cov + (alpha1 * diag_mean * eye) + (alpha2 * off_diag_mean * (1 - eye)) + 1e-8 * eye

    @torch.no_grad()
    def norm_cov(self, cov):
        diag = torch.diagonal(cov, dim1=1, dim2=2)
        std = torch.sqrt(diag + 1e-12)
        return cov / (std.unsqueeze(2) @ std.unsqueeze(1) + 1e-12)

    def _symmetrize(self, cov):
        return 0.5 * (cov + cov.T)

    def _safe_cholesky(self, cov, init_jitter=1e-6, max_tries=6):
        cov = torch.nan_to_num(self._symmetrize(cov), nan=0.0, posinf=1e4, neginf=-1e4)
        eye = torch.eye(cov.size(-1), device=cov.device, dtype=cov.dtype)
        jitter = 0.0
        for k in range(max_tries):
            try:
                return torch.linalg.cholesky(cov + jitter * eye)
            except RuntimeError:
                jitter = init_jitter if k == 0 else jitter * 10.0
        try:
            vals, vecs = torch.linalg.eigh(cov)
            vals = torch.clamp(vals, min=init_jitter)
            cov_spd = (vecs * vals) @ vecs.T
            return torch.linalg.cholesky(self._symmetrize(cov_spd))
        except RuntimeError:
            diag = torch.clamp(torch.diagonal(cov), min=init_jitter)
            return torch.diag(torch.sqrt(diag))

    def _safe_inverse(self, cov, init_jitter=1e-6, max_tries=6):
        cov = torch.nan_to_num(self._symmetrize(cov), nan=0.0, posinf=1e4, neginf=-1e4)
        eye = torch.eye(cov.size(-1), device=cov.device, dtype=cov.dtype)
        jitter = 0.0
        for k in range(max_tries):
            try:
                return torch.linalg.inv(cov + jitter * eye)
            except RuntimeError:
                jitter = init_jitter if k == 0 else jitter * 10.0
        try:
            return torch.linalg.pinv(cov + jitter * eye)
        except RuntimeError:
            diag = torch.clamp(torch.diagonal(cov), min=init_jitter)
            return torch.diag(1.0 / diag)

    def _safe_mvn(self, mean, cov):
        return torch.distributions.MultivariateNormal(mean, scale_tril=self._safe_cholesky(cov))
