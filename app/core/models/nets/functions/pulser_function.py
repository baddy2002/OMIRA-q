import torch
import torch.nn as nn
import numpy as np
import logging
import concurrent.futures
from functools import partial
from pulser import Register, Sequence, Pulse
from pulser.backend import NoiseModel
from pulser.backend import BitStrings
from emu_sv import SVBackend, SVConfig, StateResult
from pulser.waveforms import BlackmanWaveform, RampWaveform
from pulser.register import RectangularLatticeLayout
from pulser.waveforms import CustomWaveform
import multiprocessing as mp
from qadence import DiffMode
from qadence.backends.pyqtorch.config import Configuration as PyQConfig
from qadence import QuantumModel, Z, kron

from app.core.models.nets.layers.chebyshev_transformator import ChebyshevTransformator
from app.core.utils.backend import TrainConfig, get_optimal_device
from app.core.utils.parallel_utils import CPUProcessPoolSingleton, GPUProcessPoolSingleton

logger = logging.getLogger("PulserFunction")


class PulserFunction(torch.autograd.Function):
    log_printed = False
    #TODO: rendere apprendibili? 
    _EPS_POS: float =1e-1
    _EPS_POS_MIN: float =1e-3
    _EPS_POS_MAX: float = 1
    _pos_eps_state: dict[int, list[float]] = {}

    _EPS_WAVE: float =1e-3
    _EPS_WAVE_MIN: float =1e-4
    _EPS_WAVE_MAX: float =5e-1

    @classmethod
    def reset_pos_eps_state(cls) -> None:
        cls._pos_eps_state.clear()

    @staticmethod
    def _build_register(num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, qubit_positions_coords):
        # limite distanza massima dall'origine
        if isinstance(qubit_positions_coords, torch.Tensor):
            coords_t = torch.clamp(qubit_positions_coords, min=-qubit_max_origin_distance, max=qubit_max_origin_distance)
            coords_np = coords_t.detach().cpu().numpy()
        else:
            coords_np = np.clip(qubit_positions_coords, -qubit_max_origin_distance, qubit_max_origin_distance)
    
        # rispetto del fill factor necessario 
        total_traps_needed = num_qubits / max_layout_fill_factor
        # limite distanza minima tra qubits e
        cols = max(4, int(np.ceil(np.sqrt(total_traps_needed))))
        rows = int(np.ceil((total_traps_needed + cols - 1) // cols))
        spacing = max(6.0, qubit_min_distance + 1.0)

        # analog device richiede layout 
        layout = RectangularLatticeLayout(rows=rows, columns=cols, col_spacing=spacing, row_spacing=spacing)
        layout_coords = layout.coords # Elenco delle coordinate di tutte le trappole disponibili nel layout

        # associamo ciascuna coordinata (x, y) della GAT alla trappola libera più vicina
        chosen_trap_indices = []
        used_traps = set()
        for q_idx in range(num_qubits):
            target_pos = coords_np[q_idx]
            best_trap_id = -1
            min_d = float('inf')
            
            for trap_id, trap_coord in enumerate(layout_coords):
                # se la trappola è già stata scelta, salta
                if trap_id in used_traps:
                    continue
                # norma euclidea tra target della GAT e trappola candidata
                d = np.linalg.norm(target_pos - trap_coord)
                if d < min_d:
                    min_d = d
                    best_trap_id = trap_id
            
            if best_trap_id != -1:
                chosen_trap_indices.append(best_trap_id)
                used_traps.add(best_trap_id)
            else:
                # fallback di sicurezza se la griglia è satura
                available = [i for i in range(len(layout_coords)) if i not in used_traps]
                chosen_trap_indices.append(available[0])
                used_traps.add(available[0])

        # creazione formale del Register a partire dal layout (Risolve l'errore di AnalogDevice)
        qubit_ids = [f"atom_{i}" for i in range(num_qubits)]
        register = layout.define_register(*chosen_trap_indices, qubit_ids=qubit_ids)
        return register
        
        
        
    @staticmethod
    def _build_sequence(atom_features_sample, atom_mask_sample, register, device, backend_params, waves_size, phase_param_size):
        """
        Costruisce la sequenza di impulsi Pulser mappando le feature 
        distinte di ciascun atomo della GNN sui rispettivi target del circuito.
        @param: 
            atom_features_sample: features di tutto il grafo: [num_nodes, params_per_node]
            atom_mask_sample: mask per specifica molecola: [num_nodes]
        """ 
        min_amplitude = backend_params.get("min_amplitude", 0.0)
        max_amplitude = backend_params.get("max_amplitude", 12.556)
        min_detuning = backend_params.get("min_detuning", -125.56)
        max_detuning = backend_params.get("max_detuning", 125.56)
        seq = Sequence(register, device)

        # verifica la disponibilità di un canale locale o usa il canale locale di Rydberg global
        # per sicurezza sui canali disponibili del device:
        available_ch = list(device.channels.keys())
        # cerca un canale locale, altrimenti prendi primo disponibile
        local_channel_name = None
        for ch_name, ch_obj in device.channels.items():
            if ch_obj.basis == "rydberg": # o controllo sulle capacità locali
                local_channel_name = ch_name
                channel_name = local_channel_name
                if not PulserFunction.log_printed:
                    PulserFunction.log_printed = True
                    logger.info(f"canale locale trovato: {local_channel_name}")
                break
        
        if local_channel_name is None:
            channel_name = available_ch[0]
            if not PulserFunction.log_printed:
                PulserFunction.log_printed = True
                logger.warning(f"canale locale non trovato, ripiegato sul primo {available_ch[0]}")
            
        # se ci sono canali locali 
        # dichiariamo il canale con un target iniziale sul primo atomo
        if local_channel_name is not None: 
            first_atom = f"atom_0"
            seq.declare_channel('local_rydberg', channel_name, initial_target=first_atom)
        else:
            # altrimenti canale globale
            seq.declare_channel('rydberg_global', channel_name)

        # trasforma tensore pytorch in numpy forma sempre: [num_nodes, params_per_node]
        if isinstance(atom_features_sample, torch.Tensor):
            features_np = atom_features_sample.detach().cpu().numpy()
        else:
            features_np = np.asarray(atom_features_sample)
        if features_np.ndim == 1:
            # forza forma 2D [num_nodes, 1] se era 1D (per gestire diversi numeri di param)
            features_np = features_np[:, np.newaxis] 
        # maschera decisionale per applicare l'impulso laser su determinato qubit
        if isinstance(atom_mask_sample, torch.Tensor):
            mask_np = atom_mask_sample.detach().cpu().numpy() # [max_num_nodes] di booleani con num_nodes elementi a true
        else:
            mask_np = np.asarray(atom_mask_sample) 
        num_nodes = int(mask_np.sum().item())
       
        # iteriamo i nodi della gat e applichiamo per ognuno un impulso 
        # la cui ampiezza è dettata esclusivamente dalla feature del rispettivo nodo GNN.
        
        pulse = PulserFunction._build_pulse(
            seq,
            mask=mask_np, 
            features=features_np, 
            waves_size=waves_size,
            min_amplitude=min_amplitude,
            max_amplitude=max_amplitude,
            min_detuning=min_detuning,
            max_detuning=max_detuning,
            local_channel_name=local_channel_name, 
            phase_param_size=phase_param_size, 
            num_nodes=num_nodes
        )
            
        if local_channel_name is not None: 
            seq.add(pulse, 'local_rydberg')

        else: 
            seq.add(pulse, 'rydberg_global')
        return seq

    @staticmethod
    def _build_pulse( seq: Sequence, mask, features, waves_size, min_amplitude, max_amplitude, min_detuning, max_detuning, local_channel_name, phase_param_size, num_nodes):
        all_amps = []
        all_dets = []
        all_phases = []
        for target_qubit in range(num_nodes):
            safe_amp, safe_det, safe_phase = None, None, None
            amp_waveform, det_waveform = None, None
            is_real_node = bool(mask[target_qubit])

            if is_real_node:
                # parametri nodo i-esimo
                feat_node = features[target_qubit]
                
                # meno di 3 parametri 
                if waves_size <= 1:
                    amp_scalar = float(feat_node[0]) if feat_node.size > 0 else 0.0
                    det_scalar = float(feat_node[1]) if feat_node.size > 1 else 0.0
                    phase_scalar = float(feat_node[2]) if feat_node.size > 2 else 0.0
                    safe_amp = np.clip(amp_scalar, min_amplitude, max_amplitude)
                    safe_det = np.clip(det_scalar, min_detuning, max_detuning)
                    safe_phase = np.clip(phase_scalar, -6.28, 6.28) #radianti
                elif waves_size % 4 == 0:
                    raw_amp_values = feat_node[:waves_size] # primi N valori
                    raw_det_values = feat_node[waves_size : 2 * waves_size] # N valori in mezzo
                    raw_phase_values = feat_node[2*waves_size: 2*waves_size+phase_param_size] # ultimo valore phase
                    amp_values = np.clip(raw_amp_values, min_amplitude, max_amplitude) 
                    det_values = np.clip(raw_det_values, min_detuning, max_detuning)
                    phase_values = np.clip(raw_phase_values, -6.28, 6.28)
                    
                else: 
                    raise ValueError("Numero di parametri deve essere minore di 3 o divisibile per 4")

                all_amps.append(amp_values)
                all_dets.append(det_values)
                all_phases.append(float(phase_values[0]) if phase_values.size > 0 else 0.0)
            else:
                # altrimenti spegniamo il laser (ampiezza = 0.0) così non disturba la simulazione
                if waves_size <= 1:
                    safe_amp = 0.0
                    safe_det = 0.0
                    safe_phase = 0.0
                elif waves_size % 4 == 0:
                    amp_values = np.zeros(waves_size)
                    det_values = np.zeros(waves_size)
                    phase_values = np.zeros(phase_param_size)
                    all_amps.append(amp_values)
                    all_dets.append(det_values)
                    all_phases.append(float(phase_values[0]) if phase_values.size > 0 else 0.0)
                else:
                    raise ValueError("Numero di parametri deve essere minore di 3 o divisibile per 4")

            if local_channel_name is not None:
                # spostiamo il target del canale laser sul k-esimo atomo
                seq.target(f"atom_{target_qubit}", 'local_rydberg')

        
        if waves_size <= 1:
            slot_duration = max(16, (1000 // max(1, num_nodes)) // 4 * 4) # Minimo 16 ns, multiplo di 4
            pulse = Pulse.ConstantPulse(
                duration=slot_duration,
                amplitude=safe_amp,
                detuning=safe_det,
                phase=safe_phase
            )
        else: 
            full_amp = np.concatenate(all_amps)  
            full_det = np.concatenate(all_dets)

            # sfasamento tra nodi consecutivi senza salti artificiali di 2*pi
            '''cl
            unwrapped_node_phases = np.unwrap(all_phases)
            phase_diffs = np.diff(unwrapped_node_phases, prepend=unwrapped_node_phases[0])

            # Spalma ogni salto di fase sull'intera durata del blocco (waves_size in µs)
            # invece che su 1 singolo ns, così non satura il clip ed è visto fedelmente anche a dt=8 o dt=16
            step_duration_us = waves_size * 1e-3
            node_det_shifts = phase_diffs / step_duration_us
            phase_detuning_shift = np.repeat(node_det_shifts, waves_size)

            full_det_eff = np.clip(full_det - phase_detuning_shift, min_detuning, max_detuning)
            '''
            amp_waveform = CustomWaveform(full_amp)
            det_waveform = CustomWaveform(full_det) 
            pulse = Pulse(
                amplitude=amp_waveform,
                detuning=det_waveform,
                phase=0.0 #fase fissa come vuole emu-sv
            )
        return pulse

    @staticmethod
    def build_sv_config(backend_name, noise_model, infrastructure_params):
        if backend_name == 'neutral_atom_sim':
            if noise_model is not None:
                return SVConfig(
                    noise_model=noise_model,
                    prefer_device_noise_model=True,
                    observables=[StateResult(evaluation_times=[1.0])],
                    log_level=logging.WARNING,
                    dt=4,  # Passo di discretizzazione in ns (default è 10 ns; abbassa a 4 ns per maggiore precisione (sarà più lento))
                    gpu=infrastructure_params.get("pulser_sv_gpu", False),
                )
            else:
                return SVConfig(
                    observables=[StateResult()],
                    log_level=logging.WARNING,
                    dt=4,
                    gpu=infrastructure_params.get("pulser_sv_gpu", False),
                    #observables=[BitStrings(num_shots=50)],
                    #options={"n_steps": 50000},   
                )
        else:
            raise NotImplementedError("Real QPU training not implemented")

    @staticmethod
    def build_qadence_pyqtorch_config(
        backend_name: str,
        infrastructure_params: dict,
        *,
        with_noise: bool = False,
    ) -> TrainConfig:
        if backend_name != "neutral_atom_sim":
            raise NotImplementedError("Differentiable QPU training is not supported")

        use_gpu = bool(infrastructure_params.get("pulser_sv_gpu", False))
        pyq_cfg = PyQConfig(
            loop_expectation=True,
            use_gradient_checkpointing=False,
            use_single_qubit_composition=True,
        )
        # Nota: con rumore/sistemi aperti o vincoli d'impulso stretti,
        # verifica sempre il comportamento del backend installato nella tua venv.
        _ = with_noise
        logging.getLogger(__name__).warning(
            "PyQTorch config does not enforce Pulser dt/channel constraints; re-target to Pulser for QPU."
        )
        return TrainConfig(
            backend="pyqtorch",
            diff_mode=DiffMode.AD,
            pyq_config=pyq_cfg,
            use_gpu=use_gpu,
        )

    @classmethod
    def run_step(cls, seq, params, backend_name, noise_model, infrastructure_params, *, training: bool):
        if training:
            train_cfg = cls.build_qadence_pyqtorch_config(backend_name, infrastructure_params)
            # Qui NON passi `seq`: passi `params` al tuo blocco/modello Qadence (costruito a mano,
            # non derivato in automatico da `seq`), fai backward() e aggiorni `params`.
            # Poi ricostruisci `seq = build_sequence_from_params(params)` per il passo sotto.
            _ = train_cfg
            raise NotImplementedError("Collega qui il tuo qadence_block(params) -> loss.backward()")

        # Inferenza / verifica fisica su `seq` (il tuo codice di prima)
        sv_cfg = cls.build_sv_config(backend_name, noise_model, infrastructure_params)
        backend = SVBackend(sequence=seq, config=sv_cfg, mimic_qpu=True)
        return backend.run()

    @staticmethod
    def map_to_layout(
        num_qubits, qubit_positions_embedding_sample, 
        qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor
    ):

        return PulserFunction._build_register(
                    num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, qubit_positions_embedding_sample
                )

    @staticmethod
    def apply_adiabatic_trasformation(device, params, register_dict: dict, infrastructure_params, batch_smiles: list[str], missing_smiles: list[str]):
        batch_size = len(register_dict.keys())
        classical_device = get_optimal_device()
        is_gpu = classical_device.type in ["cuda", "mps"]
        if not is_gpu:
            executor = CPUProcessPoolSingleton.get_executor(max_workers=infrastructure_params.get("cpu_max_workers", mp.cpu_count()))
            logger.info(f"--- [FORWARD QPU/SIM] Esecuzione parallela su CPU (max_workers={executor._max_workers}) ---")
            outputs = PulserFunction.handle_cpu_adiabatic_trasformation(
                batch_size, device, params, executor, register_dict, batch_smiles, missing_smiles
            )
        else:
            gpu_pool = GPUProcessPoolSingleton.get_executor(max_workers=infrastructure_params.get("cpu_max_workers", mp.cpu_count()))
            logger.info(f"--- [FORWARD QPU/SIM] Esecuzione parallela su GPU (max_workers={gpu_pool._max_workers}) ---")
            outputs = PulserFunction.handle_gpu_adiabatic_trasformation(
                batch_size, device, params, gpu_pool, register_dict, infrastructure_params, batch_smiles, missing_smiles
            )

        return outputs
        #out_tensor = torch.tensor(np.array(outputs), device=classical_device, dtype=torch.float32)
        #return out_tensor

    def handle_gpu_adiabatic_trasformation(batch_size, device, params, gpu_pool, register_dict, infrastructure_params, batch_smiles, missing_smiles):
        missing_set = set(missing_smiles)
        task_smiles = []
        
        tasks_kwargs = []
        out_dict = {}
        for b in range(batch_size):
            smi = batch_smiles[b]
            
            # calcola solo se è tra i mancanti
            if smi not in missing_set and smi not in task_smiles:
                continue

            tasks_kwargs.append(
                dict(
                    device=device,
                    params=params,
                    register=register_dict[smi]
                )
                
            )
            task_smiles.append(smi)
        num_tasks = len(tasks_kwargs)
        logger.info(f"--- [FORWARD QPU/SIM] Inizio simulazione Adiabatica (Totale: {num_tasks} molecole) ---")
        try:
            num_workers = infrastructure_params.get("cpu_max_workers", mp.cpu_count())
            chunk = max(1, num_tasks// num_workers)
            outputs = list(gpu_pool.map(PulserFunction._simulate_single_adiabatic_trasformation, tasks_kwargs, chunksize=chunk))
            completed = len(outputs)
            if num_tasks > 0:
                logger.info(f"[FEATURIZER] Completate {completed}/{num_tasks} molecole ({(completed/num_tasks)*100:.1f}%)")
            else:
                logger.warning(f"[FEATURIZER] nessuna molecola da calcolare in questo batch")
            if completed > 0:
                arr_batch = np.asarray(outputs, dtype=np.float64)  # shape: (batch, 21)
                stds = np.std(arr_batch, axis=0)
                logger.info(f"Std min/mean/max sulle 21 feature: {stds.min()}, {stds.mean()}, {stds.max()}")
                logger.info(f"Feature con std > 1e-5: {np.sum(stds > 1e-5)} / 21")
                first_res = np.asarray(outputs[0], dtype=np.float64)
                last_res = np.asarray(outputs[-1], dtype=np.float64)
                print("diff vettore (21):", last_res - first_res)
                print("diff single (primi 6):", last_res[:6] - first_res[:6])
                print("diff pairs (ultimi 15):", last_res[6:] - first_res[6:])
                logger.info(f"[FEATURIZER] Ultimo mean_prob: {np.mean(last_res):.6f}")
        except Exception as e:
            logger.error(f"unexpected error: {e}")
            raise RuntimeError(f"errore inaspettato nel forward pass del layer di classificazione pulser:  {e}")
        for smi, feat in zip(task_smiles, outputs):
            out_dict[smi] = feat
        return out_dict

    def handle_cpu_adiabatic_trasformation(batch_size, device, params, executor, register_dict, batch_smiles, missing_smiles):
        missing_set = set(missing_smiles)
        task_smiles = []
        
        tasks = []
        out_dict = {}
        for b in range(batch_size):
            smi = batch_smiles[b]
                        
            # calcola solo se è tra i mancanti
            if smi not in missing_set:
                continue

            simulate_fn = partial(
                PulserFunction.simulate_single_adiabatic_trasformation,
                device=device,
                params=params,
                register=register_dict[smi]
            )
            tasks.append(simulate_fn)
            task_smiles.append(smi)

        # Esecuzione parallela sul batch tramite ThreadPool
        future_to_idx = {executor.submit(fn): idx for idx, fn in enumerate(tasks)}
        outputs = [None] * batch_size
        completed = 0

        logger.info(f"--- [FORWARD QPU/SIM] Inizio simulazione Adiabatica (Totale: {batch_size} molecole) ---")
        try:
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                res = future.result()
                outputs[idx] = res
                completed += 1
                
                # Logga l'avanzamento (es. ogni 4 molecole o ad ogni singola molecola)
                if completed == batch_size:
                    logger.info(f"[FORWARD] Completate {completed}/{batch_size} molecole ({(completed/batch_size)*100:.1f}%) | Ultimo mean_prob: {np.mean(res):.3f}")
        except Exception as e:
            logger.error(f"unexpected error: {e}")
            raise RuntimeError(f"errore inaspettato nel forward pass del layer di classificazione pulser:  {e}")
        for smi, feat in zip(task_smiles, outputs):
            out_dict[smi] = feat
        return out_dict

    @staticmethod
    def simulate_single_adiabatic_trasformation(device, params, register):
        # canale rydberg globale per tutti i qubit
        seq = Sequence(register, device)
        seq.declare_channel("rydberg_global", "rydberg_global")
        channel_obj = device.channels["rydberg_global"]
    
        # durata impulso standard per transizione adiabatica
        pulse_duration = 1600  # ns (1.6 us)
        duration_us = pulse_duration * 1e-3
    
        # ampiezza (rad/µs)
        max_amp_cfg = float(params.get("max_amplitude", 12.566))
        max_amp_hardware = channel_obj.max_amp if channel_obj.max_amp is not None else 12.566
        # margine di sicurezza 15%
        target_peak_amp = min(max_amp_cfg, max_amp_hardware) * 0.85  
    
        # BlackmanWaveform: area della campana è il 42% dell'area totale
        # Area = Peak * 0.42 * T_us
        safe_area = float(target_peak_amp * 0.42 * duration_us)
        amp_wf = BlackmanWaveform(pulse_duration, area=safe_area)
    
        # limiti Detuning
        min_det_cfg = float(params.get("min_detuning_feat", -6.28))
        max_det_cfg = float(params.get("max_detuning_feat", 6.28))
    
        # controlla se i limiti vanno bene per il canale
        if channel_obj.max_abs_detuning is not None:
            hw_max_det = float(channel_obj.max_abs_detuning)
            start_det = max(min_det_cfg, -hw_max_det)
            stop_det = min(max_det_cfg, hw_max_det)
        else:
            start_det = min_det_cfg
            stop_det = max_det_cfg
    
        # waveform di detuning dal min al max in modo lineare
        det_wf = RampWaveform(pulse_duration, start=start_det, stop=stop_det)
        seq.add(Pulse(amp_wf, det_wf, phase=0.0), "rydberg_global")

        classical_device = get_optimal_device()
        is_gpu = classical_device.type in ["cuda", "mps"]
        # esecuzione con StateResult
        config = SVConfig(
            observables=[StateResult()],
            log_level=logging.WARNING,
            dt=1,
            gpu=is_gpu,
        )
        backend = SVBackend(sequence=seq, config=config, mimic_qpu=True)
        results = backend.run()
    
        if hasattr(results, "final_state"):
            final_state = results.final_state
        elif hasattr(results, "get_final_state"):
            final_state = results.get_final_state()
        else:
            final_state = results.get_result("state", 1.0)
        num_qubits = params.get("max_qubits", 6)
        # estrazione 1-body e 2-body correlators (Reservoir)
        single_probs = np.zeros(num_qubits, dtype=np.float32)
        two_body = np.zeros((num_qubits, num_qubits), dtype=np.float32)
    
        if hasattr(final_state, "probabilities"):
            probs_obj = final_state.probabilities()
            if isinstance(probs_obj, dict):
                for state_str, p in probs_obj.items():
                    if p <= 1e-7:
                        continue
                    #pulisci la stringa di stato e converti in bit
                    clean = state_str.replace("|", "").replace(">", "").replace(",", "").strip()
                    bits = [1 if c in ('1', 'r', 'R') else 0 for c in clean[:num_qubits]]
                    
                    for i in range(num_qubits):
                        if bits[i] == 1:
                            single_probs[i] += p
                    
                    for i in range(num_qubits):
                        for j in range(i + 1, num_qubits):
                            if bits[i] == 1 and bits[j] == 1:
                                two_body[i, j] += p
    
        else:
            if hasattr(final_state, "data"):
                vec = final_state.data
            elif hasattr(final_state, "vector"):
                vec = final_state.vector
            else:
                vec = final_state
    
            #probabilità secondo regola di born
            if hasattr(vec, "detach"):
                probs_flat = (vec.abs() ** 2).detach().cpu().numpy().ravel()
            else:
                probs_flat = (np.abs(np.asarray(vec)) ** 2).ravel()
    
            # numero effettivo di atomi nello statevector
            n_active = int(round(np.log2(probs_flat.size)))
    
            # controlla l'ordine degli autostati in emu-sv: di default eigenstates=('r', 'g'),
            # quindi indice 0 = 'r' (eccitato) e indice 1 = 'g' (ground).
            eigenstates = getattr(final_state, "eigenstates", ("r", "g"))
            # c'è un bug in emu-sv che inverte l'ordine degli autostati dentro il vettore .data
            r_idx = 1 if str(eigenstates[0]).lower() in ("r", "1") else 0
    
            # reshape: un asse per ogni atomo con 2 elementi
            probs_tensor = probs_flat.reshape((2,) * n_active) # [2, 2, ..., 2]
    
            single_probs = np.zeros(num_qubits, dtype=np.float32)
            two_body = np.zeros((num_qubits, num_qubits), dtype=np.float32)
    
            limit = min(n_active, num_qubits)
            # somma su tutti gli assi tranne i (probabilità di eccitazione 1-corpo <n_i>)
            for i in range(limit):
                # l'asse del qubit i-esimo è escluso, in questo modo otteniamo la somma delle probabilità
                # di tutti gli stati mantenendo la separazione 0 - 1 solo per il qubit i-esimo
                axes_to_sum = tuple(ax for ax in range(n_active) if ax != i)
                # prendi solo quella di eccitazione (r_idx)
                single_probs[i] = probs_tensor.sum(axis=axes_to_sum)[r_idx] 
    
            # somma su tutti gli assi tranne (i, j) (correlazione 2-corpi <n_i n_j>)
            for i in range(limit):
                for j in range(i + 1, limit):
                    # come prima raggruppiamo le probabilità dei vari stati ottenendo 
                    # le probabilità per ogni combinazione di eccitazione dei due qubit (i, j)
                    axes_to_sum = tuple(ax for ax in range(n_active) if ax not in (i, j))
                    # prendi solo quella di eccitazione di entrambi (r_idx, r_idx)
                    two_body[i, j] = probs_tensor.sum(axis=axes_to_sum)[r_idx, r_idx]
    
        # covarianza quantistica: C_ij = <n_i n_j> - <n_i><n_j>
        # misuro quanto lo stato di due atomi varia in modo dipendente o indipendente
        upper_pairs = []
        for i in range(num_qubits):
            for j in range(i + 1, num_qubits):
                cov = two_body[i, j] - (single_probs[i] * single_probs[j])
                upper_pairs.append(cov)
    
        
        features = np.concatenate([single_probs, np.array(upper_pairs, dtype=np.float32)])
        return features.tolist()

    @staticmethod
    def simulate_single(x_projected_sample, mask_sample, device, backend_params, waves_size, phase_param_size, 
                        backend_name, noise_model, num_qubits, qubit_positions_embedding_sample, 
                        qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, infrastructure_params):
        
        register = PulserFunction._build_register(
            num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, qubit_positions_embedding_sample
        )
        # ==== costruzione sequenza parametrizzata per il campione corrente =======
        seq = PulserFunction._build_sequence(
            x_projected_sample, 
            mask_sample, 
            register,
            device, 
            backend_params, 
            waves_size, 
            phase_param_size
        )
       
        train_cfg = PulserFunction.build_qadence_pyqtorch_config(
                backend_name, infrastructure_params
            )
        model = QuantumModel(
                circuit=circuit,
                observable=observable,
                backend=train_cfg.backend,
                diff_mode=train_cfg.diff_mode,
                configuration=train_cfg.pyq_config,
            )
        if train_cfg.use_gpu and torch.cuda.is_available():
            model = model.to("cuda")

        # Obbligatorio dentro autograd.Function.forward per avere un grafo in backward
        p_req = params.detach().requires_grad_(True)
        with torch.enable_grad():
            param_map = {"theta": p_req}  # mappa ai nomi dei parametri del circuit
            out = model.expectation(values=param_map)

        config = PulserFunction.build_sv_config(backend_name, noise_model, infrastructure_params)
        backend = SVBackend(sequence=seq, config=config, mimic_qpu=True)
        results = backend.run()
        if hasattr(results, "final_state"):
            state_obj = results.final_state
        elif hasattr(results, "get_final_state"):
            state_obj = results.get_final_state()
        else:
            state_obj = results.get_result("state", 1.0)
        
          
        return PulserFunction.extract_statevector_features(state_obj, num_qubits)

    @staticmethod
    def extract_single_result(string_counts, num_qubits):
        total_shots = sum(string_counts.values()) if string_counts else 1
        
        qubit_probs = np.zeros(num_qubits, dtype=np.float32)
        if total_shots > 0 and string_counts:
            for bitstring, count in string_counts.items():
                for atom_idx in range(num_qubits):
                    if atom_idx < len(bitstring) and bitstring[atom_idx] == '1':
                        qubit_probs[atom_idx] += count
            qubit_probs /= float(total_shots)
        logger.debug(f"[DEBUG SIM] Risultato simulazione batch (mean): {np.mean(qubit_probs):.4f}")
        return qubit_probs.tolist()

    @staticmethod
    def get_layout(device, backend_params, qubit_positions, infrastructure_params, batch_smiles: list[str], missing_smiles: list[str]):
        batch_size = qubit_positions.shape[0]
        num_qubits = backend_params["max_qubits"]
        qubit_max_origin_distance = backend_params.get("qubit_max_origin_distance", 38)
        qubit_min_distance = backend_params.get("qubit_min_distance", 5)
        max_layout_fill_factor = backend_params.get("max_layout_fill_factor", 0.5)

        classical_device = get_optimal_device()
        is_gpu = classical_device.type in ["cuda", "mps"]

        # Preparazione worker forward indicizzando correttamente il singolo campione [b]
        qubit_pos_np = qubit_positions.detach().cpu().numpy()
        if not is_gpu:
            executor = CPUProcessPoolSingleton.get_executor(max_workers=infrastructure_params.get("cpu_max_workers", mp.cpu_count()))
            logger.info(f"--- [FORWARD QPU/SIM] Esecuzione parallela su CPU (max_workers={executor._max_workers}) ---")
            outputs = PulserFunction.handle_cpu_get_layout(
                batch_size, qubit_pos_np, num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, executor, batch_smiles, missing_smiles
            )
        else:
            gpu_pool = GPUProcessPoolSingleton.get_executor(max_workers=infrastructure_params.get("cpu_max_workers", mp.cpu_count()))
            logger.info(f"--- [FORWARD QPU/SIM] Esecuzione parallela su GPU (max_workers={gpu_pool._max_workers}) ---")
            outputs = PulserFunction.handle_gpu_get_layout(
                batch_size, qubit_pos_np, num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, gpu_pool, infrastructure_params, batch_smiles, missing_smiles
            )

        return outputs


    @staticmethod
    def forward(ctx, 
                x_projected, mask, device, backend_name, use_noise, backend_params, waves_size, phase_param_size, qubit_positions, infrastructure_params, cheby_transformator):

        ctx.backend_name = backend_name
        ctx.use_noise = use_noise
        ctx.backend_params = backend_params
        ctx.waves_size = waves_size
        ctx.phase_param_size = phase_param_size
        ctx.device = device
        ctx.infrastructure_params = infrastructure_params
        ctx.cheby_transformator = cheby_transformator
        
        if torch.isnan(x_projected).any() or torch.isinf(x_projected).any():
            logger.warning("ATTENZIONE: Trovati NaN o Inf nelle feature proiettate dalla GNN!")

        classical_device = get_optimal_device()
        is_gpu = classical_device.type in ["cuda", "mps"]
        ctx.is_gpu = is_gpu

        out_tensor = PulserFunction._compute_forward_detached(
                    x_projected=x_projected,
                    mask=mask,
                    qubit_positions=qubit_positions,
                    ctx=ctx,
                    is_forward=True,
                    cheby_transformator=cheby_transformator
                )

        ctx.save_for_backward(x_projected.detach(), mask.detach(), qubit_positions.detach())
        ctx.target_dtype = out_tensor.dtype
        ctx.target_device = out_tensor.device
        return out_tensor

    @staticmethod
    def handle_cpu_get_layout(batch_size, qubit_pos_np, num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, executor, batch_smiles, missing_smiles):
        tasks = []
        task_smiles = []
        layout_dict = {}
        missing_set = set(missing_smiles)
        for b in range(batch_size):
            smi = batch_smiles[b]
            
            # calcola solo se è tra i mancanti
            if smi not in missing_set:
                continue

            simulate_fn = partial(
                PulserFunction.map_to_layout,
                num_qubits=num_qubits,
                qubit_positions_embedding_sample=qubit_pos_np[b], # Singolo campione coordinate 2D: [num_qubits, 2]
                qubit_max_origin_distance=qubit_max_origin_distance,
                qubit_min_distance=qubit_min_distance,
                max_layout_fill_factor=max_layout_fill_factor
            )
            tasks.append(simulate_fn)
            task_smiles.append(smi)

        # Esecuzione parallela sul batch tramite ThreadPool
        future_to_idx = {executor.submit(fn): idx for idx, fn in enumerate(tasks)}
        registers = [None] * batch_size
        completed = 0

        logger.info(f"--- [FORWARD QPU/SIM] Inizio simulazione Batch (Totale: {batch_size} molecole) ---")
        try:
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                res = future.result()
                registers[idx] = res
                completed += 1
                
                # Logga l'avanzamento (es. ogni 4 molecole o ad ogni singola molecola)
                if completed == batch_size:
                    logger.info(f"[FORWARD] Completate {completed}/{batch_size} molecole ({(completed/batch_size)*100:.1f}%) | Ultimo mean_prob: {np.mean(res):.3f}")
        except Exception as e:
            logger.error(f"unexpected error: {e}")
            raise RuntimeError(f"errore inaspettato nel forward pass del layer di classificazione pulser:  {e}")
        for smi, feat in zip(task_smiles, registers):
            layout_dict[smi] = feat
        return layout_dict

    @staticmethod
    def handle_cpu_forward(batch_size, x_proj_np, mask_np, qubit_pos_np, device, backend_params, waves_size, phase_param_size, backend_name, noise_model, num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, executor, infrastructure_params, is_forward):
        tasks = []
        for b in range(batch_size):
            simulate_fn = partial(
                PulserFunction.simulate_single,
                x_projected_sample=x_proj_np[b],           # Singolo campione 2D: [max_nodes, params_per_node]
                mask_sample=mask_np[b],                     # Singola maschera 1D: [max_nodes]
                device=device,
                backend_params=backend_params,
                waves_size=waves_size,
                phase_param_size=phase_param_size,
                backend_name=backend_name,
                noise_model=noise_model,
                num_qubits=num_qubits,
                qubit_positions_embedding_sample=qubit_pos_np[b], # Singolo campione coordinate 2D: [num_qubits, 2]
                qubit_max_origin_distance=qubit_max_origin_distance,
                qubit_min_distance=qubit_min_distance,
                max_layout_fill_factor=max_layout_fill_factor,
                infrastructure_params=infrastructure_params
            )
            tasks.append(simulate_fn)

        # Esecuzione parallela sul batch tramite ThreadPool
        future_to_idx = {executor.submit(fn): idx for idx, fn in enumerate(tasks)}
        outputs = [None] * batch_size
        completed = 0

        logging_string = "[FORWARD QPU/SIM]" if is_forward else "[BACKWARD QPU/SIM]"

        logger.info(f"--- {logging_string} Inizio simulazione Batch (Totale: {batch_size} molecole) ---")
        try:
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                res = future.result()
                outputs[idx] = res
                completed += 1
                
                # Logga l'avanzamento (es. ogni 4 molecole o ad ogni singola molecola)
                if completed == batch_size:
                    logger.info(f"{logging_string} Completate {completed}/{batch_size} molecole ({(completed/batch_size)*100:.1f}%) | Ultimo mean_prob: {np.mean(res):.3f}")
        except Exception as e:
            logger.error(f"unexpected error: {e}")
            raise RuntimeError(f"errore inaspettato nel forward pass del layer di classificazione pulser:  {e}")
        return outputs

    @staticmethod
    def _map_to_layout_worker(kwargs):
        return PulserFunction.map_to_layout(**kwargs)

    @staticmethod
    def handle_gpu_get_layout(batch_size,qubit_pos_np, num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, gpu_pool, infrastructure_params, batch_smiles, missing_smiles):
        missing_set = set(missing_smiles)
        task_smiles = []
        
        tasks_kwargs = []
        layout_dict = {}
        for b in range(batch_size):
            smi = batch_smiles[b]

            # calcola solo se è tra i mancanti
            if smi not in missing_set:
                continue

            tasks_kwargs.append(
                dict(
                    num_qubits=num_qubits,
                    qubit_positions_embedding_sample=qubit_pos_np[b],
                    qubit_max_origin_distance=qubit_max_origin_distance,
                    qubit_min_distance=qubit_min_distance,
                    max_layout_fill_factor=max_layout_fill_factor
                )
            )
            task_smiles.append(smi)
        
        num_tasks = len(tasks_kwargs)
        logger.info(f"--- [FORWARD QPU/SIM] Inizio simulazione Layout (Totale: {num_tasks} molecole) ---")
        try:
            num_workers = infrastructure_params.get("cpu_max_workers", mp.cpu_count())
            chunk = max(1, num_tasks // num_workers)
            registers = list(gpu_pool.map(PulserFunction._map_to_layout_worker, tasks_kwargs, chunksize=chunk))
            completed = len(registers)
            if num_tasks > 0:
                logger.info(f"[FORWARD] Completate {completed}/{num_tasks} molecole ({(completed/num_tasks)*100:.1f}%)")
            else:
                logger.warning(f"[FORWARD] nessuna molecola da calcolare in questo batch")
        except Exception as e:
            logger.error(f"unexpected error: {e}")
            raise RuntimeError(f"errore inaspettato nel forward pass del layer di classificazione pulser:  {e}")
        
        for smi, feat in zip(task_smiles, registers):
            layout_dict[smi] = feat
        return layout_dict

    @staticmethod
    def _simulate_single_adiabatic_trasformation(kwargs):
        return PulserFunction.simulate_single_adiabatic_trasformation(**kwargs)

    @staticmethod
    def _simulate_single_worker(kwargs):
        return PulserFunction.simulate_single(**kwargs)

    @staticmethod
    def handle_gpu_forward(batch_size, x_proj_np, mask_np, qubit_pos_np, device, backend_params, waves_size, phase_param_size, backend_name, noise_model, num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, gpu_pool, infrastructure_params, is_forward):
        tasks_kwargs = [
            dict(
                x_projected_sample=x_proj_np[b],
                mask_sample=mask_np[b],
                device=device,
                backend_params=backend_params,
                waves_size=waves_size,
                phase_param_size=phase_param_size,
                backend_name=backend_name,
                noise_model=noise_model,
                num_qubits=num_qubits,
                qubit_positions_embedding_sample=qubit_pos_np[b],
                qubit_max_origin_distance=qubit_max_origin_distance,
                qubit_min_distance=qubit_min_distance,
                max_layout_fill_factor=max_layout_fill_factor,
                infrastructure_params=infrastructure_params
            )
            for b in range(batch_size)
        ]

        logging_string = "[FORWARD QPU/SIM]" if is_forward else "[BACKWARD QPU/SIM]"
        
        logger.info(f"--- {logging_string} Inizio simulazione Batch (Totale: {batch_size} molecole) ---")
        try:
            num_workers = infrastructure_params.get("cpu_max_workers", mp.cpu_count())
            chunk = max(1, batch_size // num_workers)
            outputs = list(gpu_pool.map(PulserFunction._simulate_single_worker, tasks_kwargs, chunksize=chunk))
            completed = len(outputs)
            last_res = outputs[-1]
            logger.info(f"{logging_string} Completate {completed}/{batch_size} molecole ({(completed/batch_size)*100:.1f}%) | Ultimo mean_prob: {np.mean(last_res):.3f}")
        except Exception as e:
            logger.error(f"unexpected error: {e}")
            raise RuntimeError(f"errore inaspettato nel forward pass del layer di classificazione pulser:  {e}")
        return outputs
    
    @staticmethod
    def extract_statevector_features(final_state, num_qubits):
        """
        Estrae il reservoir quantistico: sia le probabilità a singolo corpo <n_i>
        sia le correlazioni a due corpi <n_i n_j> (entanglement / Rydberg blockade footprint).
        """
        if hasattr(final_state, "probabilities"):
            probs_dict = final_state.probabilities() if hasattr(final_state, "probabilities") else {}
            
            #  dizionario standard delle probabilità degli stati di base
            single_probs = np.zeros(num_qubits, dtype=np.float32)
            two_body = np.zeros((num_qubits, num_qubits), dtype=np.float32)
            
            for state_str, p in probs_dict.items():
                if p <= 1e-7:
                    continue
                clean_str = state_str.replace("|", "").replace(">", "").replace(",", "").strip()
                bits = [1 if c in ('1', 'r', 'R') else 0 for c in clean_str[:num_qubits]]
                
                # 1-corpo
                for i in range(num_qubits):
                    if bits[i] == 1:
                        single_probs[i] += p
                        
                # 2-corpi
                for i in range(num_qubits):
                    for j in range(i + 1, num_qubits):
                        if bits[i] == 1 and bits[j] == 1:
                            two_body[i, j] += p

        else:
            if hasattr(final_state, "data"):
                vec = final_state.data
            elif hasattr(final_state, "vector"):
                vec = final_state.vector
            else:
                vec = final_state

            #probabilità secondo regola di born
            if hasattr(vec, "detach"):
                probs_flat = (vec.abs() ** 2).detach().cpu().numpy().ravel()
            else:
                probs_flat = (np.abs(np.asarray(vec)) ** 2).ravel()

            # numero effettivo di atomi nello statevector
            n_active = int(round(np.log2(probs_flat.size)))

            # controlla l'ordine degli autostati in emu-sv: di default eigenstates=('r', 'g'),
            # quindi indice 0 = 'r' (eccitato) e indice 1 = 'g' (ground).
            eigenstates = getattr(final_state, "eigenstates", ("r", "g"))
            # c'è un bug in emu-sv che inverte l'ordine degli autostati dentro il vettore .data
            r_idx = 1 if str(eigenstates[0]).lower() in ("r", "1") else 0 

            # reshape: un asse per ogni atomo con 2 elementi
            probs_tensor = probs_flat.reshape((2,) * n_active) # [2, 2, ..., 2] con num_qubits assi

            single_probs = np.zeros(num_qubits, dtype=np.float32)
            two_body = np.zeros((num_qubits, num_qubits), dtype=np.float32)

            limit = min(n_active, num_qubits)
            # somma su tutti gli assi tranne i (probabilità di eccitazione 1-corpo <n_i>)
            for i in range(limit):
                # l'asse del qubit i-esimo è escluso, in questo modo otteniamo la somma delle probabilità
                # di tutti gli stati mantenendo la separazione 0 - 1 solo per il qubit i-esimo
                axes_to_sum = tuple(ax for ax in range(n_active) if ax != i)
                # prendi solo quella di eccitazione (r_idx)
                single_probs[i] = probs_tensor.sum(axis=axes_to_sum)[r_idx] 

            # somma su tutti gli assi tranne (i, j) (correlazione 2-corpi <n_i n_j>)
            for i in range(limit):
                for j in range(i + 1, limit):
                    # come prima raggruppiamo le probabilità dei vari stati ottenendo 
                    # le probabilità per ogni combinazione di eccitazione dei due qubit (i, j)
                    axes_to_sum = tuple(ax for ax in range(n_active) if ax not in (i, j))
                    # prendi solo quella di eccitazione di entrambi (r_idx, r_idx)
                    two_body[i, j] = probs_tensor.sum(axis=axes_to_sum)[r_idx, r_idx]

        # estri la parte triangolare superiore delle coppie (15 valori per 6 qubit)
        upper_pairs = []
        for i in range(num_qubits):
            for j in range(i + 1, num_qubits):
                # Covarianza quantistica connessa: <n_i n_j> - <n_i><n_j>
                cov = two_body[i, j] - (single_probs[i] * single_probs[j])
                upper_pairs.append(cov)
                
        #  6 valori 1-corpo + 15 correlatori = 21 feature
        features = np.concatenate([single_probs, np.array(upper_pairs, dtype=np.float32)])
        return features.tolist()

    def compute_quantum_fidelity(state_A, state_B):
        """
        Calcola la fedeltà quantistica K(A, B) = |<psi_A | psi_B>|^2
        """
        psi_A = state_A.state_vector.full().flatten() # vettore numpy [64]
        psi_B = state_B.state_vector.full().flatten()
        
        # Prodotto scalare Hermitiano
        inner_prod = np.vdot(psi_A, psi_B)
        fidelity = np.abs(inner_prod) ** 2
        return float(fidelity)

    @staticmethod
    def _eval_forward_detached( 
            x_projected: torch.Tensor,
            mask: torch.Tensor | None,
            qubit_positions: torch.Tensor | None,
            ctx
    ) -> torch.Tensor:
        """
        Esegue il forward fisico senza grafo autograd e restituisce un tensore su device/dtype di grad_out.
        """
        with torch.no_grad():
           out = PulserFunction._compute_forward_detached(
                    x_projected=x_projected,
                    mask=mask,
                    qubit_positions=qubit_positions,
                    ctx=ctx,
                    is_forward=False,
                    cheby_transformator=ctx.cheby_transformator
                )
        if not isinstance(out, torch.Tensor):
            out = torch.as_tensor(out, dtype=ctx.target_dtype, device=ctx.target_device)
        return out


    @staticmethod
    def _compute_forward_detached(
        x_projected: torch.Tensor,
        mask: torch.Tensor | None,
        qubit_positions: torch.Tensor | None,
        ctx,
        is_forward: bool = True,
        cheby_transformator: ChebyshevTransformator = None
    ) -> torch.Tensor:
        x_projected = cheby_transformator.compute_waves_from_param(x_projected=x_projected)
        batch_size = x_projected.shape[0]
        num_qubits = ctx.backend_params["max_qubits"]
        qubit_max_origin_distance = ctx.backend_params.get("qubit_max_origin_distance", 38)
        qubit_min_distance = ctx.backend_params.get("qubit_min_distance", 5)
        max_layout_fill_factor = ctx.backend_params.get("max_layout_fill_factor", 0.5)

        noise_model = None
        if ctx.backend_name == 'neutral_atom_sim' and ctx.use_noise:
            noise_model = NoiseModel(
                state_prep_error=0.01,
                dephasing_rate=0.05,
                temperature=10.0,
                trap_waist=1.0,
                trap_depth=100.0
            )

        # preparazione worker forward indicizzando correttamente il singolo campione [b]
        x_proj_np = x_projected.detach().cpu().numpy()
        mask_np = mask.detach().cpu().numpy()
        qubit_pos_np = qubit_positions.detach().cpu().numpy()

        logging_string = "[FORWARD QPU/SIM]" if is_forward else "[BACKWARD QPU/SIM]"
        
        if not ctx.is_gpu:
            executor = CPUProcessPoolSingleton.get_executor(max_workers=ctx.infrastructure_params.get("cpu_max_workers", mp.cpu_count()))
            
            logger.info(f"--- {logging_string} Esecuzione parallela su CPU (max_workers={executor._max_workers}) ---")
            outputs = PulserFunction.handle_cpu_forward(
                batch_size, x_proj_np, mask_np, qubit_pos_np, ctx.device,  ctx.backend_params, ctx.waves_size, ctx.phase_param_size, ctx.backend_name, noise_model, num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, executor, ctx.infrastructure_params, is_forward
            )
        else:
            gpu_pool = GPUProcessPoolSingleton.get_executor(max_workers=ctx.infrastructure_params.get("cpu_max_workers", mp.cpu_count()))
            logger.info(f"--- {logging_string} Esecuzione parallela su GPU (max_workers={gpu_pool._max_workers}) ---")
            outputs = PulserFunction.handle_gpu_forward(
                batch_size, x_proj_np, mask_np, qubit_pos_np, ctx.device, ctx.backend_params, ctx.waves_size, ctx.phase_param_size, ctx.backend_name, noise_model, num_qubits, qubit_max_origin_distance, qubit_min_distance, max_layout_fill_factor, gpu_pool, ctx.infrastructure_params, is_forward
            )

        out_tensor = torch.tensor(np.array(outputs), device=x_projected.device, dtype=torch.float32)
        return out_tensor

    @staticmethod
    def _central_diff_x_projected(
        x_base: torch.Tensor,      # [B, N, D]
        grad_out: torch.Tensor,    # [B, N, 21] oppure [B, 21]
        mask: torch.Tensor,        # [B, N] bool
        eps: float,
        eval_fn,                   # accetta [B, N, D] -> stessa shape di out
        active_dims: list[int] | None = None,
    ) -> torch.Tensor:
        B, N, D = x_base.shape
        logger.info(f"shape di x_base: {x_base.shape}")
        grad_x = torch.zeros_like(x_base, dtype=grad_out.dtype, device=grad_out.device)
        active_nodes = mask.to(device=x_base.device, dtype=torch.bool)  # [B, N]

        if not active_nodes.any():
            return grad_x

        dims_to_check = active_dims if active_dims is not None else list(range(D))

        for d in dims_to_check:
            #norma del tensore 
            vals_d = x_base[:, :, d][active_nodes].abs()
            if vals_d.numel() > 0:
                # RMS o 75° percentile per resistere a zeri e outlier
                scale_d = torch.sqrt((vals_d ** 2).mean()).item()
            else:
                scale_d = 1.0

            raw_eps_d = eps * max(scale_d, 1e-2)
            eps_d = max(PulserFunction._EPS_WAVE_MIN, min(PulserFunction._EPS_WAVE_MAX, raw_eps_d))
            two_eps = 2.0 * eps_d

            x_plus = x_base.clone()
            x_minus = x_base.clone()

            x_plus[:, :, d] = torch.where(active_nodes, x_base[:, :, d] + eps_d, x_base[:, :, d])
            x_minus[:, :, d] = torch.where(active_nodes, x_base[:, :, d] - eps_d, x_base[:, :, d])

            y_plus = eval_fn(x_plus)
            y_minus = eval_fn(x_minus)
            diff_abs = (y_plus - y_minus).abs()
            
            # dy_dd ha la stessa shape di y_plus / grad_out
            dy_dd = (y_plus - y_minus) / two_eps
            vjp = (grad_out * dy_dd).sum(dim=-1)  # [B, N] se out è [B, N, 21]

            if vjp.shape == active_nodes.shape:
                grad_x[:, :, d] = torch.where(active_nodes, vjp, torch.zeros_like(vjp))
            else:
                # Se out è aggregato per molecola [B, 21], vjp ha shape [B]
                grad_x[:, :, d] = torch.where(
                    active_nodes,
                    vjp.unsqueeze(1).expand(B, N),
                    torch.zeros((B, N), dtype=grad_x.dtype, device=grad_x.device),
                )
            grad_d = grad_x[:, :, d]
            # logging esagerato
            with torch.no_grad():
                vals_attivi = x_base[:, :, d][active_nodes].abs()
                if vals_attivi.numel() > 0:
                    x_min = vals_attivi.min().item()
                    x_med = vals_attivi.median().item()
                    x_max = vals_attivi.max().item()
                else:
                    x_min = x_med = x_max = 0.0

                diff_flat = diff_abs.reshape(-1)
                pct_zero = (diff_flat == 0.0).float().mean().item() * 100.0
                pct_sotto_soglia = (diff_flat < 1e-6).float().mean().item() * 100.0
                diff_med = diff_flat.median().item()

                rms_grad_out = torch.sqrt((grad_out.float() ** 2).mean()).item()
                rms_derivata = torch.sqrt((dy_dd.float() ** 2).mean()).item()

                grad_attivi = grad_d[active_nodes]
                if grad_attivi.numel() > 0:
                    grad_rms = torch.sqrt((grad_attivi.float() ** 2).mean()).item()
                    grad_max = grad_attivi.abs().max().item()
                    grad_mean = grad_attivi.mean().item()
                else:
                    grad_rms = grad_max = grad_mean = 0.0

                n_attivi = int(active_nodes.sum().item())
                logger.info(
                    f"FD onde [d={d}] attivi={n_attivi}/{active_nodes.numel()} | "
                    f"scala={scale_d:.2e}, eps_d={eps_d:.2e} | "
                    f"valore assoluto x: min={x_min:.2e}, mediana={x_med:.2e}, max={x_max:.2e} | "
                    f"differenza y: media={diff_abs.mean().item():.2e}, mediana={diff_med:.2e}, max={diff_abs.max().item():.2e}, "
                    f"zeri={pct_zero:.1f}%, sotto_1e-6={pct_sotto_soglia:.1f}% | "
                    f"rms grad_out={rms_grad_out:.2e}, rms derivata={rms_derivata:.2e} | "
                    f"gradiente d: media={grad_mean:+.2e}, rms={grad_rms:.2e}, max={grad_max:.2e}"
                )
        return grad_x


    @staticmethod
    def _central_diff_tensor(
        base_tensor: torch.Tensor,
        grad_out: torch.Tensor,
        eps: float,
        eval_fn,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Perturba in parallelo tutti i B campioni per ciascun parametro `m` in `0..M-1`.
        Richiede 2 * M chiamate a `eval_fn` (ciascuna su batch completo [B, ...]),
        invece di 2 * B * M chiamate.
        """
        logger.info(f"base_tensor: {base_tensor.shape}")
        logger.info(f"grad_out tensor: {grad_out.shape}")

        orig_shape = base_tensor.shape
        batch_size = orig_shape[0]
        flat_base = base_tensor.reshape(batch_size, -1)  # [B, M]
        num_params = flat_base.shape[1]
        #setdefault non sovrascrive una chiave già presente, se num_params esiste già in _pos_eps_state, restituisce la lista esistente
        eps_state = PulserFunction._pos_eps_state.setdefault(
            num_params, [float(eps)] * num_params
        )
        if mask is not None:
            if mask.shape != orig_shape:
                raise ValueError(
                    f"Shape mismatch: mask.shape={mask.shape} != base_tensor.shape={orig_shape}"
                )
            flat_active = mask.reshape(batch_size, -1).to(device=flat_base.device, dtype=torch.bool)
        else:
            flat_active = torch.ones_like(flat_base, dtype=torch.bool)

        grad_flat = torch.zeros_like(flat_base, dtype=grad_out.dtype, device=grad_out.device)
        
        active_vals = flat_base[flat_active].abs()
        global_scale = torch.quantile(active_vals, 0.75).item() if active_vals.numel() > 0 else 1.0

        for p in range(num_params):
            active_p = flat_active[:, p]  # [B]
            if not active_p.any():
                continue


            eps_p = max(
                PulserFunction._EPS_POS_MIN,
                min(PulserFunction._EPS_POS_MAX, float(eps_state[p])),
            )

            two_eps = 2.0 * eps_p
            
            # Costruisci batch +eps e -eps solo dove active_p è True
            pert_plus_flat = flat_base.clone()
            pert_minus_flat = flat_base.clone()

            pert_plus_flat[active_p, p] = flat_base[active_p, p] + eps_p
            pert_minus_flat[active_p, p] = flat_base[active_p, p] - eps_p

            y_plus = eval_fn(pert_plus_flat.reshape(orig_shape))    # [B, 21]
            y_minus = eval_fn(pert_minus_flat.reshape(orig_shape))  # [B, 21]
            diff = (y_plus - y_minus).abs()

            
            if (diff == 0.0).all():
                eps_state[p] = min(PulserFunction._EPS_POS_MAX, eps_p * 1.5)
            elif diff.max().item() > 0.15:
                eps_state[p] = max(PulserFunction._EPS_POS_MIN, eps_p * 0.7)

            # d(y) / d(theta_p) -> [B, 21]
            dy_dp = (y_plus - y_minus) / two_eps

            # VJP per ciascun campione b del batch -> [B]
            vjp_b = (grad_out * dy_dp).sum(dim=-1)

            grad_flat[active_p, p] = vjp_b[active_p]
            with torch.no_grad():
                p_vals = flat_base[active_p, p].abs()
                p_min = p_vals.min().item()
                p_med = p_vals.median().item()
                p_max = p_vals.max().item()

                diff_flat = diff.reshape(-1)
                pct_zero = (diff_flat == 0.0).float().mean().item() * 100.0
                pct_sotto_soglia = (diff_flat < 1e-6).float().mean().item() * 100.0
                diff_med = diff_flat.median().item()

                rms_grad_out = torch.sqrt((grad_out.float() ** 2).mean()).item()
                rms_derivata = torch.sqrt((dy_dp.float() ** 2).mean()).item()

                vjp_attivi = vjp_b[active_p]
                vjp_rms = torch.sqrt((vjp_attivi.float() ** 2).mean()).item()
                vjp_max = vjp_attivi.abs().max().item()
                vjp_mean = vjp_attivi.mean().item()

                n_attivi_b = int(active_p.sum().item())
                logger.info(
                    f"FD posizioni [p={p}/{num_params}] campioni_attivi={n_attivi_b}/{batch_size} | "
                    f"scala_globale={global_scale:.2e}, eps_p={eps_p:.2e} | "
                    f"valore assoluto theta: min={p_min:.2e}, mediana={p_med:.2e}, max={p_max:.2e} | "
                    f"differenza y: media={diff.mean().item():.2e}, mediana={diff_med:.2e}, max={diff.max().item():.2e}, "
                    f"zeri={pct_zero:.1f}%, sotto_1e-6={pct_sotto_soglia:.1f}% | "
                    f"rms grad_out={rms_grad_out:.2e}, rms derivata={rms_derivata:.2e} | "
                    f"vjp: media={vjp_mean:+.2e}, rms={vjp_rms:.2e}, max={vjp_max:.2e}"
                )

        return grad_flat.reshape(orig_shape)
        
    @staticmethod
    def backward(ctx, *grad_outputs):
        grad_out = grad_outputs[0]      # shape: [..., 21]
        x_projected, mask, qubit_positions = ctx.saved_tensors

        
        # calcola i gradienti (via differenze finite centrali)
        # rispetto agli input differenziabili: x_projected e qubit_positions
        grad_x_projected = None
        if ctx.needs_input_grad[0]:
            grad_x_projected = PulserFunction._central_diff_x_projected(
                x_base=x_projected,
                grad_out=grad_out,
                eps=PulserFunction._EPS_WAVE,
                eval_fn=lambda x_pert: PulserFunction._eval_forward_detached(
                    x_projected=x_pert,
                    mask=mask,
                    qubit_positions=qubit_positions,
                    ctx=ctx,
                ),
                 mask=mask,
            )
        else:
            logger.error(f"x_projected doesn't need gradient!")

        grad_qubit_positions = None
        if ctx.needs_input_grad[8]:
            grad_qubit_positions = PulserFunction._central_diff_tensor(
               base_tensor=qubit_positions,
                grad_out=grad_out,
                eps=PulserFunction._EPS_POS,
                eval_fn=lambda pos_pert: PulserFunction._eval_forward_detached(
                    x_projected=x_projected,
                    mask=mask,
                    qubit_positions=pos_pert,
                    ctx=ctx,
                ),
                mask=None,
            )
        else:
            logger.error(f"qubit_positions doesn't need gradient")

        # stessa lunghezza degli argomenti di forward 
        return (
            grad_x_projected,       # x_projected
            None,                   # mask
            None,                   # device 
            None,                   # backend_name
            None,                   # use_noise
            None,                   # backend_params
            None,                   # waves_size
            None,                   # phase_param_size
            grad_qubit_positions,   # qubit_positions
            None,                    # infrastructure_params
            None                    # cheby_transformator
        )
