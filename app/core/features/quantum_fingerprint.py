import os
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem

from torch_geometric.loader import DataLoader
from app.core.configs.configger import PipelineConfigger
from app.core.models.neural_estimator import NeuralEstimator
from app.core.utils.backend import get_optimal_device
logger = logging.getLogger(__name__)

configger = PipelineConfigger()

def _canonicalize_smiles(smiles: str) -> str:
    """Restituisce il canonical SMILES per garantire chiavi di cache univoche."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    return Chem.MolToSmiles(mol)


def _simulate_smiles_reservoir(missing_smiles: list[str], canonical_smiles: list[str], params: dict, device: torch.device, best_est: NeuralEstimator, data_loader: DataLoader) -> list[float]:
    """
    esegue la simulazione Pulser su una singola molecola ed estrae 
    le feature del Quantum Reservoir leggendo i limiti fisici dal dizionario params.
    """
    valid_smiles = []

    for smi in canonical_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            logger.warning(f"Attention the smile is NOT canonical!!")
            valid_smiles.append(smi)
            continue
        valid_smiles.append(Chem.MolToSmiles(mol))

    return best_est.trainer.compute_quantum_reservoir(data_loader, valid_smiles, missing_smiles)


def save_qubit_positions_to_cache(qubit_positions: np.ndarray, 
                                  cache_dir: Path = configger.global_cfg.get("qubit_positions_cache_dir", ".cache/qubit_positions")
                                  ):
    """
    Salva le posizioni dei qubit in un file di cache per evitare ricalcoli, verrà chiamata solo 
    se il modello dell'epoca è migliore dei precedenti, in modo che alla fine del train 
    ci sia solo il file con le posizioni dei qubit ottimali trovate dal model nella best epoch.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "qubit_positions.pt"
    try:
        torch.save(qubit_positions, cache_file)
        logger.info(f"[QUANTUM CACHE] Posizioni dei qubit salvate in {cache_file}")
    except Exception as e:
        logger.error(f"[QUANTUM CACHE] Errore durante il salvataggio delle posizioni dei qubit: {e}")

def load_qubit_positions_from_cache(
    cache_dir: Path = configger.global_cfg.get("qubit_positions_cache_dir", ".cache/qubit_positions")
) -> np.ndarray | None:
    """
    Carica le posizioni dei qubit dalla cache se esiste, altrimenti ritorna None.
    """
    cache_file = cache_dir / "qubit_positions.pt"
    if cache_file.exists():
        try:
            qubit_positions = torch.load(cache_file, map_location="cpu")
            logger.info(f"[QUANTUM CACHE] Posizioni dei qubit caricate da {cache_file}")
            return qubit_positions
        except Exception as e:
            logger.error(f"[QUANTUM CACHE] Errore durante il caricamento delle posizioni dei qubit: {e}")
            return None
    else:
        logger.info(f"[QUANTUM CACHE] Nessun file di cache trovato in {cache_file}")
        return None

def compute_quantum_fingerprints(
    smiles_list: list[str], 
    params: dict = None, 
    config_hash: str = None,
    best_est: NeuralEstimator = None,
    data_list: list = None,  # data_list di molecole
    cache_dir: Path = configger.global_cfg.get("quantum_cache_dir", ".cache/quantum_fingerprints"),
    max_workers: int = 4,
) -> list[list[float]]:
    """
    calcola o carica dalla cache le Quantum Fingerprint (21 feature) per una lista di SMILES,
    garantendo coerenza con i vincoli passati in params.
    """
    if params is None:
        params = {}

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    cache_file = cache_dir / f"quantum_fingerprints_{config_hash}.pt"
    cache_dict: dict[str, list[float]] = {}
    if cache_file.exists():
        try:
            cache_dict = torch.load(cache_file, map_location="cpu", weights_only=False)
            logger.info(f"[QUANTUM CACHE] Caricati {len(cache_dict)} fingerprint da {cache_file}")
        except Exception as e:
            logger.warning(f"[QUANTUM CACHE] Impossibile leggere il file di cache: {e}. Creazione nuovo dizionario.")

    canonical_smiles = [_canonicalize_smiles(s) for s in smiles_list]
    missing_smiles = list({s for s in canonical_smiles if s not in cache_dict})
    batch_size = configger.get_best_model_config().get("training", {}).get("batch_size", 64)
    
    device = get_optimal_device()
    s59 = canonical_smiles[59]
    print("s59 in cache_dict:", s59 in cache_dict, "| valore:", cache_dict.get(s59), "| canonical_smile: ", s59, "s3 in missing_smiles:", s59 in missing_smiles)
    if missing_smiles:
        logger.info(
            f"[QUANTUM FINGERPRINT] Mancano {len(missing_smiles)} molecole nella cache. "
            f"Avvio simulazioni parallele (workers={max_workers})..."
        )
        
        # carica il modello migliore in assoluto dal suo file dei pesi salvati se 
        # esiste dentro al model del neural estimator, fallo una sola volta fuori executor
        best_model_path = configger.paths["models_output_dir"] / configger.paths["best_model_dir"]
        best_est.load_best(best_model_path)
        logger.info(f"[QUANTUM FINGERPRINT] Modello migliore caricato da {best_model_path}")
        # metti in eval per non aggiornare pesi
        best_est.model.eval()
        data_loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
        # calcolo reservoir 
        # TODO: capire perchè non calcola anche gli altri
        cache_dict.update(_simulate_smiles_reservoir( missing_smiles, canonical_smiles, params, device, best_est, data_loader))
        

        # salvataggio atomico della cache aggiornata
        try:
            temp_cache_file = cache_dir / f"{cache_file.name}.tmp"
            torch.save(cache_dict, temp_cache_file)
            temp_cache_file.replace(cache_file)
            logger.info(f"[QUANTUM CACHE] Cache salvata in {cache_file} (Totale memorizzate: {len(cache_dict)})")
        except Exception as e:
            logger.error(f"[QUANTUM CACHE] Errore durante il salvataggio della cache: {e}")

    results = [cache_dict.get(s) for s in canonical_smiles]
    return results