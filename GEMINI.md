# PINN Tesi Project - Gemini Instructions

This project focuses on the research and application of Physics-Informed Neural Networks (PINNs) to solve viscoelastic fluid flows. It supports both direct problems (solving velocity, pressure, and stress fields) and inverse problems (identifying physical parameters like viscosities, relaxation time, and model parameters).

## Project Structure

- **`train_4roll_main.py`**: Main entry point for training and running current experiments (Windows personal machine).
- **`train_4roll_main_mauri.py`**: Main entry point for training on Mauri's machine.
- **`postprocess_run.py`**: Post-processing tool for evaluating runs and generating diagnostic plots.
- **`sync_inverse_runs.py`**: Aggregator for database and markdown run summaries (`inverse_runs.csv` and `inverse_runs.md`).
- **`src/`**: Core source code module:
    - `train.py`: Implementation of the model architecture (`CombinedModel`) and the training process.
    - `physics.py`: Viscoelastic physics definition, including losses, adimensional parameters, and boundary conditions.
    - `utils.py`: Utility functions for loading datasets and plotting fields.
    - `debug.py`: Helper tools for debugging magnitudes and random point evaluations.
- **`Datasets/`**: Storage folder for reference datasets (e.g., `Datasets/4roll/Datasets/4_roll_mill_*.csv`).
- **`output/`**: Directory where results, plots, logs, and models are saved.
    - `checkpoints/`: Archival directory for transfer learning checkpoints organized by constitutive model (`oldroyd`, `giesekus`, `ptt`).
    - `inverse_runs.csv` / `inverse_runs.md`: Centralized run benchmark database.
- **`PINN-wiki/`**: Project Obsidian vault and documentation.
- **`OLD/`**: Archival directory containing legacy components (e.g., `Latex/` thesis chapters, presentations, `Prep-tests/`, `Channel/`, `active_learning/`).
- **`scripts/`**: Versioned utility runners for cloud GPU execution:
    - `run_colab.py`: Headless Google Colab GPU runner (`google-colab-cli`), bundles code + dataset + `.mphtxt`, tracks CCU usage, downloads `output/`, and guarantees session termination.
    - `run_kaggle.py`: Headless Kaggle GPU runner (`kaggle` CLI), pushes private GPU kernels, polls status, and downloads logs + `output/`.
- **`scratch/`**: Workspace folder dedicated to quick tests, exploratory scripts, and temporary experiments. Definitive and production code should not reside here.

## Setup & Installation

### Virtual Environment
Use the standard virtual environment on Windows:
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### Dependencies
Install dependencies from the workspace root:
```powershell
.\venv\Scripts\pip install -r requirements.txt
```
Key libraries: `torch`, `numpy`, `matplotlib`, `tqdm`, `pandas`.

## Running the Experiments

### Viscoelastic PINN Solver (4-Roll Mill)
Run the main script directly from the workspace root:
```powershell
.\venv\Scripts\python train_4roll_main.py
```

## Development Conventions

### 1. File Placement & Workflow
- **`final_roll/`**: Only clean, production-ready, or verified modifications to the core PINN script and components must be checked into this directory.
- **`scratch/`**: All random tests, trial-and-error scripts, temporary plots, and draft implementations must be kept in this directory. 
- **`Prep-tests/`**: Contains historical, deprecated, or archived tests. Do not work directly in this folder.

### 2. Precision & Numerical Stability
- **Staged Precision Strategy**: 
    - Fase 1: Fast exploration with **Adam @ FP32** (leverages TF32 on Ampere GPUs).
    - Fase 2: Physical refinement with **L-BFGS @ FP64** for scientific-grade precision.
- **Default Type**: `torch.set_default_dtype(torch.float64)` is used during L-BFGS and final inference.

### 3. Architecture & Physics Standards
- **Stream-Function Formulation**: The network predicts the stream function $\psi$ instead of velocity components $u$ and $v$ directly, automatically satisfying the incompressibility constraint:
  $$u = \frac{\partial \psi}{\partial y}, \quad v = -\frac{\partial \psi}{\partial x}$$
- **Separate Network Heads**:
  - `model_psi` predicts stream function $\psi$ (dimension: 1 output).
  - `model_p` predicts pressure $p$ (dimension: 1 output).
  - `model_tau` predicts extra-stress tensor components $\tau = (\tau_{xx}, \tau_{xy}, \tau_{yy})$ (dimension: 3 outputs).
- **Constitutive Models**: Supports Oldroyd-B, PTT (Phan-Thien-Tanner), and Giesekus formulations through Weissenberg ($Wi$), Reynolds ($Re$), viscosity ratio ($\beta$), and model parameters ($\epsilon, \alpha$).

### 4. Staged Training Strategy (ViscoelasticNet Framework)
To ensure optimization stability, training is split into distinct decoupled stages (Fase 3 di ottimizzazione congiunta globale è deprecata/esclusa in quanto deleteria per la stabilità fisica dei campi):
1. **Phase 1 (Cinematica e Reologia - Adam + L-BFGS)**: Train stream function $\psi$ (velocity fields) and stress tensor $\tau$, while pressure $p$ is frozen and momentum is off ($w_{mom}=0$). Learns $\lambda$ and topological stress distribution.
2. **Phase 2 (Idrodinamica e Pressione - Adam + L-BFGS)**: Freeze ONLY stress tensor $\tau$. **La stream function $\psi$ (`model_psi`) NON DEVE MAI essere congelata in Fase 2, ma deve rimanere mobile (trainable)** unitamente a `model_p` con la Momentum equation attiva ($w_{mom}=1$). Se $\psi$ venisse congelata, non potrebbe mai compensare per la parte irrotazionale del campo di velocità, impedendo di trovare il corretto gradiente di pressione $\nabla p$ (fatto già ampiamente dimostrato anche nell'analisi del problema diretto). In questa fase si identifica il parametro di viscosità (o $\mu_{tot}$) ancorando le scale fisiche.

## Multi-Device Workflow & Setup Hardware

1. **Dispositivo di Sviluppo (macOS)**:
   - Utilizzato **esclusivamente per la scrittura del codice, il refactoring, la pianificazione e l'analisi dei risultati**.
   - **Regola Tassativa**: **Non eseguire MAI esperimenti o script di training in locale su macOS**. Il codice preparato su macOS viene eseguito esclusivamente su macchine esterne/remote dotate di GPU CUDA.
2. **PC Principale Personale (Windows / GPU CUDA)**:
   - Macchina primaria di addestramento e produzione per i run principali.
   - Script di riferimento: `train_4roll_main.py`.
3. **PC Maurizio all'Università (Windows / GPU CUDA)**:
   - Postazione remota/universitaria dedicata per esperimenti, benchmark e test paralleli.
   - Script di riferimento: `train_4roll_main_mauri.py`.
4. **Cloud / Google Colab / Kaggle (Headless CLI da VM Cloud)**:
   - **Dipendenze automatiche**: `.agents/environment.json` installa automaticamente PyTorch (CPU), `requirements.txt`, `kaggle` CLI e `google-colab-cli` (con `keyrings.alt` per persistenza OAuth in ambiente headless).
   - **Autenticazione (da ripetere in nuove VM cloud; MAI committare credenziali nel repo)**:
     - **Google Colab (`colab-cli`)**: lanciare `colab usage` (con `PATH="$HOME/.local/bin:$PATH"`), aprire il link OAuth2 nel browser e incollare il codice di autorizzazione. Il token resta salvato nel keyring locale della VM. Verificare sempre a fine lavoro `colab sessions` e `colab usage` (`Active assignments: 0`); in emergenza `colab stop --all`.
     - **Kaggle (`kaggle` CLI)**: salvare il token `KAGGLE_API_TOKEN` (da Kaggle → *Settings → API*) in `~/.kaggle/access_token` (`chmod 600`) ed esportarlo in `~/.bashrc` (`export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token 2>/dev/null)"`).
   - **Esecuzione tramite runner versionati (`scripts/`)**:
     - **Colab**: `python3 scripts/run_colab.py --gpu T4 --mesh 12k --adam1 1000 --lbfgs1 100` (usa `--timeout 43200` di default per evitare il bug del timeout a 30 s di `jupyter-kernel-client`, include automaticamente CSV + geometria `.mphtxt`, scarica `output/` in `output/remote_runs/` e chiude sempre la sessione in `finally` anche su `SIGTERM`/errori).
     - **Kaggle**: `python3 scripts/run_kaggle.py --no-wait --mesh 12k --adam1 5000 --lbfgs1 500` (embedda il codice locale ~45 KB, scarica CSV + `.mphtxt` da GitHub raw, auto-shutdown garantito fino a 12h; stato e download con `kaggle kernels status <user>/<slug>` e `kaggle kernels output <user>/<slug> -p <dir>`).
   - **Scelta GPU ottimale (da benchmark reali su mesh `12k`)**:
     - **Colab `T4` (`1.32 CCU/hr`, ~151 h su 200 CCU, avvio ~4 s)**: miglior rapporto prestazioni/CCU sia per Adam FP32 che per L-BFGS FP64; scelta di default per test rapidi e prototipazione.
     - **Colab `L4` (`2.73 CCU/hr`, 23 GB VRAM)**: ~1.55× più veloce di T4 ma ~31% più cara in CCU (non conviene lo split `T4 Adam + L4 L-BFGS`); usarla solo per mesh grandi (`52k`–`125k`) dove servono >15 GB VRAM.
     - **Colab `A100`** (disponibilità variabile): conveniente solo per L-BFGS FP64 molto lunghi o mesh `125k` grazie alle unità FP64 native.
     - **Kaggle (`2× Tesla T4`, 0 CCU, 30 h/sett)**: stessa velocità di Colab T4 ma con coda variabile; ideale per run batch lunghe asincrone (`--no-wait`).
   - **Salvataggio selettivo su Git per post-processing altrove**:
     - `.gitignore` ignora `*.pth`, `*.png` e `output/*` eccetto `output/checkpoints/**/*.pth`, `output/inverse_runs.{csv,md}`, `PINN-wiki/Runs/**/*.png` e `Latex/media/**/*.png`.
     - Per portare una run sugli altri PC basta promuovere il solo `checkpoint_lbfgs_phase1.pth` (~2.7 MB) in `output/checkpoints/{oldroyd|giesekus|ptt}/` (con nomenclatura `L-P-S-A-E_M`), copiare `metrics_summary.json` e aggiornare il database con `python3 sync_inverse_runs.py`. Sugli altri PC `postprocess_run.py` rigenera tutti i grafici a partire dal solo `.pth`.

## Note aggiunte
- Prima di implementare o modificare effettivamente qualsiasi codice (escluse le letture, analisi del repo o prove innocue), spiegami sempre cosa stai cercando di fare. 
- **Allineamento Script (`train_4roll_main.py` e `train_4roll_main_mauri.py`)**: quando vengono apportate modifiche strutturali o architetturali (es. formulazioni fisiche, logica di loss, meccanismo dei pesi delle componenti, ecc.), entrambi gli script (`train_4roll_main.py` e `train_4roll_main_mauri.py`) vanno aggiornati e sincronizzati. Se invece si tratta di setup specifici per una run in particolare (es. numero di epoche, tentativi/seed, variazioni spot di parametri), la modifica deve essere applicata esclusivamente allo script espressamente richiesto.
- Se sei su windows non usare && per dare più comandi in uno, usa il modo corretto o runna singolarmente i comandi.
- Su Windows, esegui SEMPRE i comandi python e pip facendo riferimento all'interprete del virtual environment (es. `.\venv\Scripts\python` o `.\venv\Scripts\pip`), senza dare per scontato che l'eseguibile globale sia presente nel PATH.
- Inoltre, non passare mai i dati di stress provenienti da COMSOL alla PINN (tranne nelle BC sui rulli), poiché non avrebbe senso usare una PINN avendo già tutti i dati a disposizione.
- **Stream Function $\psi$ Mobile in Fase 2**: nella Fase 2 NON si deve MAI congelare $\psi$ (`model_psi`), perché altrimenti non può compensare per la parte irrotazionale del campo di velocità, impedendo di trovare il gradiente di pressione $\nabla p$. Solo il tensore degli sforzi $\boldsymbol{\tau}$ (`model_tau`) viene congelato. Questo principio è stato dimostrato rigorosamente sia nel problema diretto che in quello inverso.
- **Regola Tassativa su Git**: Non eseguire MAI `git push` o  `git commit`senza che l'utente lo chieda o lo autorizzi espressamente. Salva sempre modifiche e commit solo in locale se non viene espressamente ordinato un push.
- **Convenzione Nomenclatura Parametrica `L-P-S-A-E_M` (Tassativa e Rigorosa, Senza Fallback)**: Per identificare univocamente le configurazioni fisiche dei fluidi viscoelastici (Oldroyd-B, Giesekus, PTT) e la risoluzione di griglia, utilizzare SEMPRE lo schema standard `L{lambda}-P{eta_p}-S{eta_s}-A{alpha}-E{eps}_M{mesh}` (es. `L0.05-P0.5-S0.5-A0-E0_M125k`):
  - Dataset: `Datasets/4roll/Datasets/4_roll_mill_L{lambda}-P{eta_p}-S{eta_s}-A{alpha}-E{eps}_M{mesh}.csv` (es. `4_roll_mill_L0.05-P0.5-S0.5-A0-E0_M125k.csv`).
  - Checkpoint Fase 1: `output/checkpoints/{oldroyd|giesekus|ptt}/checkpoint_inverso_fase1_L{lambda}-P{eta_p}-S{eta_s}-A{alpha}-E{eps}_M{mesh}_{budget}.pth` (archiviazione e lookup automatici organizzati per modello costitutivo).
  - Cartelle di output run: devono contenere obbligatoriamente il tag `[{PARAM_TAG}]`, ad esempio `[{timestamp}][INV][L0.05-P0.5-S0.5-A0-E0_M125k][{budget_tag}]` (il tag `[STAGED]` e la dicitura `epochs` sono esclusi/deprecati, focalizzandosi sullo standard Fase 1).
  - Questa convenzione si applica rigorosamente a `train_4roll_main.py` e `train_4roll_main_mauri.py`. È vietato qualsiasi fallback silenzioso: se un dataset o file non è presente o non rispetta lo standard, il codice solleva immediatamente un errore bloccante.
- **Cartella Figure e Immagini LaTeX (Esclusivamente `Latex/media/`)**: tutte le figure, grafici, schemi e diagrammi della tesi risiedono e devono essere esportati esclusivamente in `Latex/media/`. È tassativamente vietato creare o salvare immagini nella cartella `Latex/images/`.
- **Compilazione PDF Tesi (Esclusivamente `TESI.pdf`)**: l'unico file PDF da compilare e produrre è `Latex/TESI.pdf`, generato a partire dal file sorgente `Latex/main.tex` impostando esplicitamente `-jobname TESI` (es. `texres -pdf -interaction=nonstopmode -synctex=1 -jobname TESI Latex/main.tex`). È vietato compilare o generare `main.pdf`.
- **Formattazione Sorgenti LaTeX (Line Wrapping)**: nei file sorgente `.tex`, formattare sempre il testo andando a capo a una lunghezza leggibile (circa 80--90 caratteri per riga, o semantic line breaks), evitando tassativamente righe uniche chilometriche che costringono allo scrolling orizzontale nell'editor di testo. Mantenere sempre rigorosamente intatti i comandi di sezionamento e i titoli (`\chapter`, `\section`, `\subsection`, ecc.) per non toccare la struttura dell'indice.