"""Resumable training loop for LightGCN / SGL."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.rec_dataset import RecDataset
from src.eval.evaluator import Evaluator, flatten_metrics
from src.models.gclnt import GCLNT
from src.models.gclntpp import GCLNTPP
from src.models.gclntx import GCLNTX
from src.models.ii_graph import build_item_item_adj
from src.models.lightgcn import LightGCN
from src.models.sgl import SGL
from src.models.simgcl import SimGCL
from src.train.sampler import BPRSampler
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.logging_utils import CSVLogger, make_tb_writer


def cold_masks(cfg: dict[str, Any], dataset: RecDataset) -> tuple[np.ndarray, np.ndarray]:
    """Entities that receive the cold-noise boost.

    designated: the protocol's sparsified cold entities (privileged label).
    degree: every entity with train degree <= threshold (label-free control).
    """
    pp = cfg.get("gclntpp", {})
    source = str(pp.get("cold_mask", "designated")).lower()
    if source == "designated":
        return dataset.new_users, dataset.new_items
    if source == "degree":
        thr = int(pp.get("cold_degree_threshold", 5))
        e = np.asarray(dataset.train_edges)
        u_deg = np.bincount(e[:, 0], minlength=dataset.n_users)
        i_deg = np.bincount(e[:, 1], minlength=dataset.n_items)
        users, items = u_deg <= thr, i_deg <= thr
        print(f"[cold_mask] degree<= {thr}: users={int(users.sum())} items={int(items.sum())}", flush=True)
        return users, items
    raise ValueError(f"unknown gclntpp.cold_mask: {source}")


class Trainer:
    def __init__(self, cfg: dict[str, Any], dataset: RecDataset, device: torch.device, run_dir: Path):
        self.cfg = cfg
        self.dataset = dataset
        self.device = device
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        method = cfg.get("method", "lightgcn").lower()
        dim = cfg["model"]["embedding_dim"]
        layers = cfg["model"]["n_layers"]
        if method == "sgl":
            self.model = SGL(
                dataset.n_users,
                dataset.n_items,
                dim,
                layers,
                drop_ratio=cfg.get("sgl", {}).get("drop_ratio", 0.1),
                tau=cfg.get("sgl", {}).get("tau", 0.2),
                lambda_cl=cfg.get("sgl", {}).get("lambda_cl", 0.1),
            ).to(device)
        elif method == "simgcl":
            s = cfg.get("simgcl", {})
            self.model = SimGCL(
                dataset.n_users,
                dataset.n_items,
                dim,
                layers,
                noise_eps=float(s.get("noise_eps", 0.1)),
                tau=float(s.get("tau", 0.2)),
                lambda_cl=float(s.get("lambda_cl", 0.1)),
            ).to(device)
        elif method in ("gclnt", "gclntpp", "gclntx"):
            g = cfg.get("gclnt", {})
            common = dict(
                n_envs=int(g.get("n_envs", 8)),
                noise_eps=float(g.get("noise_eps", 0.1)),
                drop_ratio=float(g.get("drop_ratio", 0.1)),
                tau=float(g.get("tau", 0.2)),
                lambda_cl=float(g.get("lambda_cl", 0.1)),
                twarm_ratio=float(g.get("twarm_ratio", 0.2)),
                recluster_every=int(g.get("recluster_every", 10)),
                use_env=bool(g.get("use_env", True)),
                use_noise=bool(g.get("use_noise", True)),
                use_curriculum=bool(g.get("use_curriculum", True)),
                use_env_weights=bool(g.get("use_env_weights", True)),
                info_nce_mode=str(g.get("info_nce_mode", "corrected")),
            )
            pp = cfg.get("gclntpp", {})
            pp_kw = dict(
                cold_noise_boost=float(pp.get("cold_noise_boost", 2.0)),
                degree_noise=bool(pp.get("degree_noise", True)),
                debias_cl=bool(pp.get("debias_cl", True)),
                simgcl_view=bool(pp.get("simgcl_view", True)),
            )
            if method == "gclntx":
                x = cfg.get("gclntx", {})
                self.model = GCLNTX(
                    dataset.n_users,
                    dataset.n_items,
                    dim,
                    layers,
                    anneal_cold_noise=bool(x.get("anneal_cold_noise", False)),
                    anneal_start_boost=x.get("anneal_start_boost"),
                    anneal_end_boost=float(x.get("anneal_end_boost", 1.0)),
                    anneal_until_ratio=float(x.get("anneal_until_ratio", 0.5)),
                    use_ii=bool(x.get("use_ii", False)),
                    ii_beta=float(x.get("ii_beta", 0.3)),
                    pop_prior=float(x.get("pop_prior", 0.0)),
                    use_semantic=bool(x.get("use_semantic", False)),
                    semantic_dim=int(x.get("semantic_dim", 64)),
                    **pp_kw,
                    **common,
                ).to(device)
                self.model.set_cold_and_degree(dataset.train_edges, *cold_masks(cfg, dataset))
                if self.model.use_ii:
                    ii_cfg = x.get("ii", {})
                    print("[gclntx] building item-item co-occurrence graph...", flush=True)
                    ii_adj = build_item_item_adj(
                        dataset.train_edges,
                        dataset.n_items,
                        max_neighbors=int(ii_cfg.get("max_neighbors", 20)),
                        min_count=int(ii_cfg.get("min_count", 2)),
                        device=device,
                    )
                    self.model.set_ii_adj(ii_adj)
                    print(f"[gclntx] II nnz={ii_adj._nnz()}", flush=True)
                sem_path = x.get("semantic_path")
                if self.model.use_semantic and sem_path:
                    from pathlib import Path as _P

                    p = _P(sem_path)
                    if not p.is_absolute():
                        p = _P(__file__).resolve().parents[2] / p
                    self.model.semantic.load_numpy(p, device)
                    print(f"[gclntx] loaded semantic features from {p}", flush=True)
            elif method == "gclntpp":
                self.model = GCLNTPP(
                    dataset.n_users,
                    dataset.n_items,
                    dim,
                    layers,
                    **pp_kw,
                    **common,
                ).to(device)
                self.model.set_cold_and_degree(dataset.train_edges, *cold_masks(cfg, dataset))
            else:
                self.model = GCLNT(
                    dataset.n_users, dataset.n_items, dim, layers, **common
                ).to(device)
        else:
            self.model = LightGCN(dataset.n_users, dataset.n_items, dim, layers).to(device)

        self.method = method
        self._epoch = 1
        lr = cfg["train"]["lr"]
        self.weight_decay = float(cfg["train"].get("weight_decay", 1e-4))
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.batch_size = int(cfg["train"]["batch_size"])
        self.epochs = int(cfg["train"]["epochs"])
        self.eval_every = int(cfg["train"].get("eval_every", 5))
        self.ckpt_every = int(cfg["train"].get("checkpoint_every", 5))
        self.patience = int(cfg["train"].get("early_stop_patience", 40))
        self.min_delta = float(cfg["train"].get("early_stop_min_delta", 1e-4))
        self.primary = cfg["eval"].get("primary_metric", "ndcg@20")
        self.ks = list(cfg["eval"].get("topks", [10, 20, 50]))
        self.chunk = int(cfg["eval"].get("user_chunk_size", 512))
        self.mask_val_on_test = bool(cfg.get("data", {}).get("mask_val_on_test", True))

        self.adj = dataset.get_norm_adj(device)
        self.sampler = BPRSampler(
            dataset.train_edges,
            dataset.n_items,
            dataset.train_user_dict,
            seed=int(cfg.get("seed", 42)),
        )
        steps = max(1, int(len(dataset.train_edges) / self.batch_size))
        self.steps_per_epoch = steps

        self.csv = CSVLogger(self.run_dir / "metrics.csv")
        self.tb = None
        if cfg.get("logging", {}).get("tensorboard", True):
            self.tb = make_tb_writer(self.run_dir / "tb", "train")

        self.start_epoch = 1
        self.best_metric = -1.0
        self.best_epoch = 0
        self.bad_epochs = 0
        self.history: list[dict[str, Any]] = []

        self.evaluator_val = Evaluator(
            dataset.n_users,
            dataset.n_items,
            dataset.train_user_dict,
            ks=self.ks,
            user_chunk_size=self.chunk,
        )
        mask_extra = dataset.val_user_dict if self.mask_val_on_test else {}
        self.evaluator_test = Evaluator(
            dataset.n_users,
            dataset.n_items,
            dataset.train_user_dict,
            ks=self.ks,
            user_chunk_size=self.chunk,
            mask_extra=mask_extra,
        )

        (self.run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "epoch": self.start_epoch,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "cfg": self.cfg,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.start_epoch = int(state.get("epoch", 1))
        self.best_metric = float(state.get("best_metric", -1.0))
        self.best_epoch = int(state.get("best_epoch", 0))
        self.bad_epochs = int(state.get("bad_epochs", 0))

    def maybe_resume(self, resume: bool) -> None:
        last = self.run_dir / "checkpoint_last.pt"
        if resume and last.exists():
            state = load_checkpoint(last, map_location=str(self.device))
            self.load_state(state)
            print(f"Resumed from {last} at epoch {self.start_epoch} best={self.best_metric:.6f}")

    def _maybe_recluster(self, epoch: int) -> None:
        if self.method not in ("gclnt", "gclntpp", "gclntx"):
            return
        every = int(getattr(self.model, "recluster_every", 10))
        if (not getattr(self.model, "_clustered", False)) or (epoch == 1) or (epoch % every == 0):
            self.model.update_environments(
                self.dataset.train_user_dict,
                seed=int(self.cfg.get("seed", 42)) + epoch,
                train_edges=self.dataset.train_edges,
            )
            print(
                f"[{self.method}] clustered envs sizes={self.model.env_size.detach().cpu().tolist()}",
                flush=True,
            )

    def _filter_active(self, users: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor):
        """Curriculum: keep interactions whose user env is active."""
        if self.method not in ("gclnt", "gclntpp", "gclntx"):
            return users, pos, neg
        active = self.model.active_env_mask(self._epoch, self.epochs)
        keep = active[self.model.user_env[users]]
        if keep.sum() == 0:
            return users, pos, neg
        return users[keep], pos[keep], neg[keep]

    def _train_epoch(self) -> float:
        """Several graph updates/epoch: each = 1 propagate + micro-batch BPR (+ CL)."""
        self.model.train()
        micro = int(self.cfg["train"].get("micro_batches_per_update", 32))
        n_updates = max(1, self.steps_per_epoch // micro)
        total = 0.0
        use_cl = self.method in ("sgl", "simgcl", "gclnt", "gclntpp", "gclntx")

        for _ in range(n_updates):
            self.opt.zero_grad(set_to_none=True)
            u_emb, i_emb = self.model(self.adj)
            bpr_sum = u_emb.new_zeros(())
            reg_sum = u_emb.new_zeros(())
            cl_users = []
            cl_items = []
            n_bpr = 0
            for step in range(micro):
                users, pos, neg = self.sampler.sample_batch(self.batch_size)
                users = users.to(self.device)
                pos = pos.to(self.device)
                neg = neg.to(self.device)
                users, pos, neg = self._filter_active(users, pos, neg)
                if users.numel() == 0:
                    continue
                bpr_sum = bpr_sum + LightGCN.bpr_loss(u_emb[users], i_emb[pos], i_emb[neg])
                reg_sum = reg_sum + self.model.reg_loss(users, pos, neg)
                n_bpr += 1
                if use_cl and step < 4:
                    cl_users.append(users)
                    cl_items.append(torch.cat([pos, neg]))

            denom = max(1, n_bpr)
            loss = bpr_sum / denom + self.weight_decay * (reg_sum / denom)
            if use_cl and cl_users:
                u_unique = torch.unique(torch.cat(cl_users))
                i_unique = torch.unique(torch.cat(cl_items))
                if u_unique.numel() > 2048:
                    u_unique = u_unique[torch.randperm(u_unique.numel(), device=self.device)[:2048]]
                if i_unique.numel() > 2048:
                    i_unique = i_unique[torch.randperm(i_unique.numel(), device=self.device)[:2048]]
                if self.method in ("gclnt", "gclntpp", "gclntx"):
                    wu, wi = self.model.sample_weights_for(u_unique, i_unique)
                    cl = self.model.contrastive_loss(self.adj, u_unique, i_unique, wu, wi)
                    loss = loss + self.model.lambda_cl * cl
                else:
                    loss = loss + self.model.lambda_cl * self.model.contrastive_loss(
                        self.adj, u_unique, i_unique
                    )
            loss.backward()
            self.opt.step()
            total += float(loss.item())
        return total / n_updates

    @torch.no_grad()
    def _embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        return self.model(self.adj)

    def _eval_split(self, split: str) -> dict[str, dict[str, float]]:
        u_emb, i_emb = self._embeddings()
        parts = {k: self.dataset.partition_user_dict(split, k) for k in ("P1_ee", "P2_ne", "P3_en", "P4_nn")}
        overall = self.dataset.user_dict_for_split(split)
        ev = self.evaluator_val if split == "val" else self.evaluator_test
        return ev.evaluate_partitions(u_emb, i_emb, parts, overall_dict=overall)

    def _primary_value(self, nested: dict[str, dict[str, float]]) -> float:
        # prefer overall/ndcg@20
        metric = self.primary  # e.g. ndcg@20
        overall = nested.get("overall", {})
        if metric in overall:
            return float(overall[metric])
        # fallback
        return float(overall.get("ndcg@20", 0.0))

    def fit(self, resume: bool = False) -> dict[str, Any]:
        self.maybe_resume(resume)
        failures = self.run_dir / "failures.log"
        t_run0 = time.perf_counter()

        for epoch in range(self.start_epoch, self.epochs + 1):
            try:
                self._epoch = epoch
                if self.method == "gclntx" and hasattr(self.model, "set_epoch"):
                    self.model.set_epoch(epoch, self.epochs)
                self._maybe_recluster(epoch)
                t0 = time.perf_counter()
                loss = self._train_epoch()
                dt = time.perf_counter() - t0
                row: dict[str, Any] = {"epoch": epoch, "loss": loss, "train_sec": dt}

                do_eval = (epoch % self.eval_every == 0) or (epoch == self.epochs)
                if do_eval:
                    val_m = self._eval_split("val")
                    flat = flatten_metrics(val_m, prefix="val/")
                    row.update(flat)
                    primary = self._primary_value(val_m)
                    row["val_primary"] = primary
                    improved = primary > self.best_metric + self.min_delta
                    if improved:
                        self.best_metric = primary
                        self.best_epoch = epoch
                        self.bad_epochs = 0
                        save_checkpoint(self.run_dir / "checkpoint_best.pt", self.state_dict())
                    else:
                        self.bad_epochs += self.eval_every

                    print(
                        f"[{self.method}] epoch {epoch}/{self.epochs} "
                        f"loss={loss:.4f} val_{self.primary}={primary:.6f} "
                        f"best={self.best_metric:.6f}@{self.best_epoch} ({dt:.1f}s)",
                        flush=True,
                    )
                else:
                    print(
                        f"[{self.method}] epoch {epoch}/{self.epochs} loss={loss:.4f} ({dt:.1f}s)",
                        flush=True,
                    )

                if self.tb is not None:
                    self.tb.add_scalar("train/loss", loss, epoch)
                    if "val_primary" in row:
                        self.tb.add_scalar(f"val/{self.primary}", row["val_primary"], epoch)

                self.csv.log(row)
                self.history.append(row)

                self.start_epoch = epoch + 1
                if epoch % self.ckpt_every == 0 or do_eval:
                    save_checkpoint(self.run_dir / "checkpoint_last.pt", self.state_dict())

                if self.bad_epochs >= self.patience:
                    print(f"Early stop at epoch {epoch} (patience={self.patience})")
                    break

            except Exception as e:
                prev = failures.read_text(encoding="utf-8") if failures.exists() else ""
                failures.write_text(
                    prev + f"\n[epoch {epoch}] {e}\n{traceback.format_exc()}\n",
                    encoding="utf-8",
                )
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    save_checkpoint(self.run_dir / "checkpoint_last.pt", self.state_dict())
                    print(f"ERROR epoch {epoch}: {e} — checkpoint saved, re-raising")
                except Exception as save_e:
                    print(f"ERROR epoch {epoch}: {e} — checkpoint save also failed: {save_e}")
                raise

        # final test on best checkpoint
        best_path = self.run_dir / "checkpoint_best.pt"
        if best_path.exists():
            self.load_state(load_checkpoint(best_path, map_location=str(self.device)))
            print(f"Loaded best checkpoint epoch={self.best_epoch} metric={self.best_metric:.6f}")

        test_m = self._eval_split("test")
        val_m = self._eval_split("val")
        result = {
            "method": self.method,
            "dataset": self.dataset.summary(),
            "best_epoch": self.best_epoch,
            "best_val_primary": self.best_metric,
            "primary_metric": self.primary,
            "val": val_m,
            "test": test_m,
            "wall_seconds": time.perf_counter() - t_run0,
            "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0,
        }
        (self.run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        # also flat CSV row
        flat_row = {
            "method": self.method,
            "dataset": self.dataset.name,
            "protocol": self.dataset.protocol,
            "K": self.dataset.K,
            "seed": self.cfg.get("seed"),
            "best_epoch": self.best_epoch,
            "best_val_primary": self.best_metric,
        }
        flat_row.update(flatten_metrics(test_m, prefix="test/"))
        CSVLogger(self.run_dir / "final_test.csv").log(flat_row)
        if self.tb is not None:
            self.tb.close()
        return result
