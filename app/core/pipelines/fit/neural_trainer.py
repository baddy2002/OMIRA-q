# app/core/pipelines/fit/neural_trainer.py
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Optional
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np

from app.core.models.history import History

logger = logging.getLogger(__name__)


class NeuralTrainer:
    """
    trainer universale per reti neurali a grafo (GATv2, EGAT) 
    con supporto multi-task e NaN masking.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        epochs: int = 100,
        patience: int = 10,
        max_grad_norm: float | None = 1.0,
        ranking_fn=None,  # callable(y_true: np.ndarray, y_pred: np.ndarray) -> dict, solo diagnostica
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.epochs = epochs
        self.patience = patience
        self.max_grad_norm = max_grad_norm
        self.ranking_fn = ranking_fn
        self.pos_weight: torch.Tensor | None = None
        self.best_val_loss = float("inf")

    def state_dict_hash(self) -> str:
        hasher = hashlib.md5()
        state = self.model.state_dict()
        for key in sorted(state.keys()):
            tensor = state[key].detach().cpu()
            hasher.update(key.encode("utf-8"))
            hasher.update(str(tensor.dtype).encode("utf-8"))
            hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
            hasher.update(tensor.numpy().tobytes())
        return hasher.hexdigest()[:8]

    @torch.no_grad()
    def _compute_pos_weight(self, loader: DataLoader) -> torch.Tensor:
        """
        pos_weight per task = n_negativi / n_positivi, contati sul train (NaN esclusi).

        Calcolato una sola volta, prima del training, e tenuto fisso.
        """
        n_pos, n_neg = None, None
        for batch in loader:
            y = batch.y
            mask = ~torch.isnan(y)
            pos = ((y == 1) & mask).sum(dim=0).float()
            neg = ((y == 0) & mask).sum(dim=0).float()
            n_pos = pos if n_pos is None else n_pos + pos
            n_neg = neg if n_neg is None else n_neg + neg

        # task senza positivi: peso 1.0 per evitare divisione per zero
        weight = torch.where(n_pos > 0, n_neg / n_pos.clamp(min=1.0), torch.ones_like(n_pos))
        logger.info(f"pos_weight per task: {[round(w, 3) for w in weight.tolist()]}")
        return weight.to(self.device)
    
    def compute_masked_loss(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        mask = ~torch.isnan(targets)
        if not mask.any():
            return preds.sum() * 0.0

        # i NaN vanno sostituiti PRIMA della BCE: il backward di BCE moltiplica per y
        safe_targets = torch.where(mask, targets, torch.zeros_like(targets))
        raw_loss = F.binary_cross_entropy_with_logits(
            preds,
            safe_targets,
            pos_weight=self.pos_weight,  # shape [num_tasks], broadcast sulla dimensione batch
            reduction="none",
        )
        masked = raw_loss * mask.float()
        return masked.sum() / mask.float().sum().clamp(min=1.0)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> tuple[float, float]:
        """
        ritorna (val_loss_pesata, val_loss_non_pesata).

        la pesata decide il checkpoint; 
        la non pesata serve al confronto con i run precedenti.
        """
        self.model.eval()
        total_w, total_u = 0.0, 0.0
        n_batches = 0
        for batch in loader:
            batch = batch.to(self.device)
            preds = self.model(batch)
            total_w += self.compute_masked_loss(preds, batch.y).item()

            # stessa loss senza pesi, calcolata con pos_weight temporaneamente disattivato
            saved = self.pos_weight
            self.pos_weight = None
            total_u += self.compute_masked_loss(preds, batch.y).item()
            self.pos_weight = saved
            n_batches += 1
        n = max(n_batches, 1)
        return total_w / n, total_u / n

    @torch.no_grad()
    def collect_predictions(self, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        """
        predizioni (probabilità) e target del loader, in ordine. 
        Solo per diagnostica
        """
        self.model.eval()
        ys, ps = [], []
        for batch in loader:
            batch = batch.to(self.device)
            probs = torch.sigmoid(self.model(batch))
            ps.append(probs.cpu().numpy())
            ys.append(batch.y.cpu().numpy())
        return np.concatenate(ys, axis=0), np.concatenate(ps, axis=0)



    def compute_quantum_reservoir(self, loader: DataLoader, valid_smiles: list[str], missing_smiles: list[str]) -> Any:
        """
        ritorna il register (posizioni dei qubit) calcolato dal modello, 
        in base ai dati del loader.
        """
        self.model.eval()
        quantum_out = {}
        offset = 0
        for batch in loader:
            # torch geometric conta i grafi per capire quante molecole ci sono ancora nel batch
            current_batch_size = batch.num_graphs
            logger.info(f"test del nuovo metodo per ottenere batch_size: {current_batch_size}")
            batch_smiles = valid_smiles[offset : offset + current_batch_size]
            offset += current_batch_size

            batch = batch.to(self.device)
            register_dict = self.model.get_qubit_positions(batch, batch_smiles, missing_smiles)

            keys = list(register_dict.keys())[:2]
            s1, s2 = keys[0], keys[1]
            coords1 = np.array([np.asarray(v, dtype=float) for v in register_dict[s1].qubits.values()])
            coords2 = np.array([np.asarray(v, dtype=float) for v in register_dict[s2].qubits.values()])

            print("[DEBUG LAYOUT] s1:", s1, "| n_qubits:", len(coords1), "| prime 3 pos:", coords1[:3])
            print("[DEBUG LAYOUT] s2:", s2, "| n_qubits:", len(coords2), "| prime 3 pos:", coords2[:3])
            print("[DEBUG LAYOUT] Stessa shape?:", coords1.shape == coords2.shape)
            if coords1.shape == coords2.shape:
                print("[DEBUG LAYOUT] Max diff posizioni:", np.max(np.abs(coords1 - coords2)))

            quantum_out.update(self.model.apply_quantum_reservoir(register_dict, batch_smiles, missing_smiles))
        return quantum_out


    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            
            preds = self.model(batch)
            targets = batch.y  # shape [batch_size, n_tasks]
            
            loss = self.compute_masked_loss(preds, targets)
            
            loss.backward()
            projector = getattr(self.model, "position_projector", None)
            if projector is not None:
                # Prende il primo layer con pesi del proiettore
                first_weight = next((p for p in projector.parameters() if p.requires_grad), None)
                if first_weight is not None and first_weight.grad is not None:
                    grad_norm = first_weight.grad.norm().item()
                    grad_max = first_weight.grad.abs().max().item()
                    logger.info(f"[GRADIENT CHECK] position_projector grad_norm: {grad_norm:.8f} | grad_max: {grad_max:.8f}")
                else:
                    logger.warning("[GRADIENT CHECK] position_projector ha gradiente NONE (bloccato!)")

            # Controlliamo anche se la surrogate_net riceve/passa gradiente (se ha parametri)
            surrogate = getattr(self.model, "surrogate_net", None)
            if surrogate is not None:
                surr_weight = next((p for p in surrogate.parameters() if p.requires_grad), None)
                if surr_weight is not None and surr_weight.grad is not None:
                    logger.info(f"[GRADIENT CHECK] surrogate_net grad_norm: {surr_weight.grad.norm().item():.8f}")
           
            # controlla la norma del gradiente
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            
            self.optimizer.step()

            
            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> History:
        history = History()
        patience_counter = 0
        best_model_state = None

        self.pos_weight = self._compute_pos_weight(train_loader)

        logger.info(f"Avvio training neurale per {self.epochs} epoche (Device: {self.device})...")

        for epoch in range(1, self.epochs + 1):
            if hasattr(self.model, "current_epoch"):
                self.model.current_epoch = epoch
            train_loss = self.train_epoch(train_loader)
            val_loss_w, val_loss_u = self.evaluate(val_loader)
            
            rank = {}
            if self.ranking_fn is not None:
                y_val, p_val = self.collect_predictions(val_loader)
                rank = self.ranking_fn(y_val, p_val)  # solo diagnostica

            history.update(
                train_loss,
                val_loss_w,
                val_precision_at_k=rank.get("mean_precision_at_k"),
                val_auprc=rank.get("mean_auprc"),
            )

            log_rank = (
                f" | Val P@k: {rank['mean_precision_at_k']:.4f} | Val AUPRC: {rank['mean_auprc']:.4f}"
                if rank and rank.get("mean_precision_at_k") is not None and rank.get("mean_auprc") is not None
                else ""
            )
            logger.info(
                f"Epoca {epoch}/{self.epochs} - Train Loss: {train_loss:.4f} | "
                f"Val Loss (pesata): {val_loss_w:.4f} | Val Loss (non pesata): {val_loss_u:.4f}"
                + log_rank
            )

            # Checkpoint e early stopping sulla val loss PESATA
            if val_loss_w < self.best_val_loss:
                self.best_val_loss = val_loss_w
                patience_counter = 0
                best_model_state = {k: v.cpu() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.info(f"Early stopping attivato all'epoca {epoch}.")
                    break

        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        return history