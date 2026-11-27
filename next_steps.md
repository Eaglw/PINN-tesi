# Next Steps — Check Codice 4-Roll Mill (`final_roll/`)

Analisi tecnica dei bug individuati, dei miglioramenti di accuratezza/stabilità e del piano di snellimento del codice in `final_roll/`.

---

## 1. Bug da risolvere (in ordine di gravità)

1. **Iniezione mancante in `builtins` su `train_4roll_main.py` (CRITICO)**
   - In `final_roll/train_4roll_main.py` (righe 294–297) le costanti maiuscole vengono copiate nei moduli `src.*`, ma **non** in `builtins.__dict__` (a differenza di `final_roll/train_4roll_main_mauri.py`, righe 290–294).
   - Poiché `src/physics.py` e `src/train.py` leggono molti parametri **solo** da `builtins` (`WARMUP_UNLOCK_EPOCH`, `GUESS_FACTOR`, `GUESS_LAM`, `W_DATA_1/2`, `W_BC_1/2`, `W_DRIFT`, `ETA_MIN`, `TRAIN_ALPHA`, `TRAIN_EPS`, ecc.), su `train_4roll_main.py` questi valori vengono silenziosamente ignorati e sostituiti dai default hardcoded.

2. **Warmup Fase 1 rotto con `CosineAnnealingLR` (CRITICO)**
   - In `final_roll/src/train.py` (righe 539–543), se `WARMUP_UNLOCK_EPOCH > 0`, il `param_group[1]` (parametri fisici) viene creato con `lr = 0.0`, e `CosineAnnealingLR` memorizza `base_lrs[1] = 0.0`.
   - Allo sblocco (righe 571–572) viene impostato `optimizer.param_groups[1]["lr"] = BASE_LR * PARAM_LR_FACTOR`, ma al passo successivo `scheduler.step()` ricalcola il LR da `base_lrs[1] == 0.0`, riportandolo subito a `eta_min` (`2.5e-6`).

3. **Plot mancanti su `train_4roll_main_mauri.py`**
   - In `final_roll/train_4roll_main_mauri.py` (righe 422–424) non vengono chiamati né `history.plot_l2_errors(...)` né `generate_all_diagnostics(...)` (nonostante quest'ultima sia importata a riga 44).

4. **`convert_to_fp32` corrompe i tensori interi (`indices`)**
   - In `final_roll/src/utils.py` (righe 89–90) manca il controllo `and value.is_floating_point()` (presente invece in `convert_to_fp64` a riga 68). Di conseguenza `boundary_groups[label]["indices"]` passa da `torch.long` a `torch.float32`.

5. **Rischio OOM nel calcolo di `u_ckpt_cache` (Fase 2)**
   - In `final_roll/src/train.py` (righe 890–895 e 914–919), `physics.get_velocity(model, xy_all)` viene eseguito su **tutti** i punti in un unico blocco senza chunking (particolarmente rischioso in FP64 a fine L-BFGS Fase 1 su mesh 125k).

6. **Bug minori / codice morto / nota metodologica**
   - In `final_roll/src/train.py` (righe 1090–1098), `pbar.set_postfix(pf)` con `mu_tot`/`mu_s` viene immediatamente sovrascritto alle righe 1235–1243.
   - In `final_roll/train_4roll_main_mauri.py` (righe 238–243), `--smoke-test` imposta `LBFGS_MAX_ITERS_PHASE2 = 2` ma lascia `USE_LBFGS_PHASE2 = False`, quindi non testa davvero L-BFGS Fase 2.
   - `USE_CURL_CONSTRAINT`, `compute_curl_loss` e `log_curl_epoch_diagnostics` in `src/train.py` (righe 449–456) e `src/physics.py` (riga 720) sono riferimenti a metodi inesistenti (codice morto).
   - **Nota metodologica (data leakage sullo scaling)**: in `final_roll/src/utils.py` (righe 257–262), `p_scale` e `tau_scale_vec` sono calcolati dal `max` dei campi COMSOL su tutto il dominio interno. In un problema inverso "full-blind", andrebbero stimati solo dalla scala fisica `tau_ref = eta_0 * U_ref / H` (o al massimo dai valori di stress sui rulli se la BC sui rulli è attiva).

---

## 2. Miglioramenti di Accuratezza e Ottimizzazione

- **Coordinate centrate in $[-1, 1]$**: attualmente `x_nd, y_nd` sono in $[0, 1]$ (`src/utils.py`, righe 231–234). Centrarle in $[-1, 1]$ migliora il condizionamento iniziale dei layer lineari con `SiLU`/`Tanh` e Xavier init.
- **L-BFGS più pulito**: chiamare `LBFGS(..., max_iter=1)` in un `for` loop di 10.000 iterazioni aggiunge overhead e resetta parte dello stato interno ad ogni step; meglio usare blocchi da `max_iter=50` o `100` con logging tra un blocco e l'altro.

---

## 3. Piano di Snellimento del Codice (da ~5.750 righe a ~1.800–2.000)

1. **Unificare `train_4roll_main.py` (585 righe) e `train_4roll_main_mauri.py` (535 righe) in un solo script (~200 righe)**:
   - Sono identici al 95%. Sostituire il parsing manuale `for i, arg in enumerate(sys.argv)` (~60 righe) con `argparse` e introdurre un flag `--profile mauri` (o un file di config) elimina alla radice i bug di disallineamento tra i due PC.
2. **Sostituire l'iniezione in `builtins` / `module.__dict__` con una `@dataclass class Config`**:
   - Passare `cfg` esplicitamente a `load_data(cfg)`, `Physics(cfg, ...)`, `train(model, physics, data, cfg)`. Niente più variabili globali magiche né bug silenziosi.
3. **Ridurre `src/train.py` da 1.479 righe a ~450 righe**:
   - Le 4 fasi (Adam F1, L-BFGS F1, Adam F2, L-BFGS F2) duplicano 4 volte la stessa logica di logging, `compute_l2_errors`, salvataggio checkpoint, `loss_dict` e TensorBoard.
   - Bastano 3 funzioni pulite: `run_adam_phase(...)`, `run_lbfgs_phase(...)` e `log_step(...)`.
4. **Spezzare `src/utils.py` (1.116 righe)**:
   - Separare caricamento dati + parser `.mphtxt` (`src/data.py`), plotting (`src/plotting.py`) e utility/VRAM/report (`src/io_utils.py`), rimuovendo il codice morto (es. export Obsidian se non più usato, o spostandolo in uno script separato).
