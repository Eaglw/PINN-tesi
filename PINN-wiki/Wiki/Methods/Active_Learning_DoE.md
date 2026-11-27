# Method: Active Learning & Bayesian Experimental Design (DoE)

## Overview
Questo metodo formalizza l'applicazione di **Processi Gaussiani (GP)** e **Active Learning** (`active_learning/`) per l'identificazione autonoma della **frontiera di convergenza e operabilità** delle Physics-Informed Neural Networks (PINNs) applicate a flussi viscoelastici nel Four-Roll Mill.

A differenza della classica **Bayesian Optimization (BO)** mirata alla minimizzazione globale di una funzione costo, questo protocollo implementa una **Level Set Estimation (LSE)** (*Active Contour Finding*). L'obiettivo primario è campionare lo spazio dei parametri attorno alla transizione critica ($10\%$ di errore massimo sui parametri) dove la PINN incontra difficoltà di identificabilità o gradient stiffness dovuti all'[[High_Weissenberg_Number_Problem]] (HWNP).

---

## 1. Definizione Matematica dello Spazio dei Parametri (7D)

Nel codice reale (`active_learning/config.py`, `data_loader.py`, `gp_boundary.py`), $\eta_s$ è stata **rimossa dalle feature del GP** per evitare collinearità lineare esatta con $\eta_p$ (dato il vincolo $\eta_s = 1.0 - \eta_p$) e sostituita da due indicatori di modello costitutivo. Lo spazio delle feature è **7-dimensionale**:
$$\mathbf{x} = \big[ \lambda,\, \eta_p,\, \alpha,\, \varepsilon,\, \mathbb{I}_{\text{Giesekus}},\, \mathbb{I}_{\text{PTT}},\, \log_{10}(N_{\text{pts}}) \big] \in \mathbb{R}^7$$

| Feature / Parametro | Descrizione Fisica | `PARAM_BOUNDS` (`config.py`) | Note Reologiche e Numeriche |
|---|---|---|---|
| **$\lambda$** | Tempo di rilassamento | $(0.005,\, 2.00)\,\mathrm{s}$ | Tetto CLI di default `--max-lambda 1.0` in `suggest_batch.py`. |
| **$\eta_p$** | Viscosità polimerica | $(0.02,\, 0.98)\,\mathrm{Pa\cdot s}$ | $\eta_s = 1.0 - \eta_p$ derivata per mantenere $\eta_{\text{tot}} = 1.0\,\mathrm{Pa\cdot s}$. |
| **$\alpha$** | Mobilità di Giesekus | $(0.00,\, 0.50)$ | $\alpha=0$ per Oldroyd-B/PTT. |
| **$\varepsilon$** | Estensibilità PTT | $(0.00,\, 0.50)$ | Supporta `lPTT` lineare (default in `physics.py`) e `ePTT` esponenziale (`--ptt-form exp`). |
| **$\mathbb{I}_{\text{Giesekus}}, \mathbb{I}_{\text{PTT}}$** | Indicatori modello | $\{0, 1\}$ | Codifica one-hot del modello costitutivo (`(0,0)` = Oldroyd-B). |
| **$\log_{10}(N_{\text{pts}})$** | Densità mesh FEM | $(\log_{10} 5000,\, \log_{10} 130000)$ | `MESH_NODES`: `5k` (5.086), `12k` (12.760), `29k` (29.401), `52k` (52.648), `88k` (88.000), `125k` (125.000). |

---

## 2. Metrica Target, GP-ARD e Validazione LOO-CV

### A. Errore Parametrico Massimo
Da `final_roll/output_4rollmill/inverse_runs.csv`, viene estratto l'errore massimo sui soli parametri attivi del modello considerato:
$$E_{\text{param}}(\mathbf{x}) = \max\Big( |\text{err}_\lambda\%|,\, |\text{err}_{\eta_p}\%|,\, |\text{err}_\alpha\%|,\, |\text{err}_\varepsilon\%| \Big)$$
modellato in scala logaritmica:
$$z(\mathbf{x}) = \log_{10}\big(\max(E_{\text{param}},\, 0.05)\big), \qquad \gamma_{\log} = \log_{10}(10.0) = 1.0$$

### B. Gaussian Process Regressor con ARD Regolarizzata e LOO-CV Analitica
Il modello surrogato in `active_learning/gp_boundary.py` impiega un kernel **Matérn 5/2** con *Automatic Relevance Determination* (ARD) su coordinate normalizzate in $[0, 1]^7$, con **bound regolarizzati sulle length-scale** $\ell_i \in [0.65, 2.50]$ per prevenire l'overfitting su dataset sparsi:
$$d(\mathbf{x}, \mathbf{x}') = \sqrt{\sum_{i=1}^{7} \left(\frac{x_i - x'_i}{\ell_i}\right)^2}, \qquad k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \left( 1 + \sqrt{5}d + \frac{5}{3}d^2 \right) \exp(-\sqrt{5}d) + \sigma_n^2 \delta(\mathbf{x}, \mathbf{x}')$$
Il modulo include inoltre il calcolo analitico esatto della **Leave-One-Out Cross-Validation (LOO-CV)** tramite matrice di precisione $K^{-1}$ (`compute_loo_metrics`: LOO-RMSE, $R^2_{\text{LOO}}$, NLPD e accuratezza di classificazione sulla soglia del $10\%$).

---

## 3. Funzione di Acquisizione: *Straddle* (con Opzione Cost-Aware)

L'euristica di **Straddle** (Bryan et al., 2005) bilancia esplorazione e prossimità al contorno $\gamma_{\log} = 1.0$:
$$a(\mathbf{x}) = \beta_{\text{exp}} \cdot \sigma(\mathbf{x}) - \big| \mu(\mathbf{x}) - \gamma_{\log} \big|$$
con default $\beta_{\text{exp}} = 1.96$. Quando è attivo il flag `--cost-aware`, l'acquisizione viene divisa per il costo computazionale stimato della mesh (`MESH_COST` in `config.py`, da $1.0$ per `5k` a $4.0$ per `125k`), favorendo mesh più leggere a parità di informazione di frontiera.

---

## 4. Algoritmo di Batching: *Kriging Believer*

Per proporre un batch diversificato di $k$ esperimenti senza collassare in un singolo cluster (`active_learning/gp_boundary.py`):
1. Seleziona $\mathbf{x}_1 = \arg\max_{\mathbf{x}} a(\mathbf{x})$.
2. Assegna la pseudo-osservazione $\hat{z}_1 = \mu(\mathbf{x}_1)$ al set di training temporaneo.
3. Esegue un nuovo `gp_temp.fit(X_curr, y_curr)` (ri-ottimizzando gli iperparametri via L-BFGS-B con il punto fittizio) per aggiornare la varianza posteriore e azzerare localmente $\sigma(\mathbf{x}_1)$.
4. Ripete fino a completare il batch (`--batch-size`, default $3$).

---

## 5. Uso Operativo, CLI e Output Grafico

```powershell
# Esecuzione standard (batch=3, max-lambda=1.0)
.\venv\Scripts\python active_learning/suggest_batch.py

# Batch diversificato sui 3 modelli costitutivi e acquisizione cost-aware
.\venv\Scripts\python active_learning/suggest_batch.py --diverse-models --cost-aware

# Opzioni principali disponibili in suggest_batch.py
# --model {Oldroyd-B,Giesekus,PTT}  --batch-size N  --beta 1.96  --threshold 10.0
# --composition {exact,surrogate}  --max-lambda 1.0  --diverse-models  --cost-aware
```

Lo script stampa la tabella dei candidati con naming COMSOL `4_roll_mill_L{lambda}-P{etap}-S{etas}-A{alpha}-E{eps}_M{mesh}.csv` e genera un **diagramma diagnostico a 3 pannelli** in `active_learning/plots/convergence_boundary_doe.png` (proiezioni 2D per Oldroyd-B $\lambda$ vs $\eta_p$, Giesekus $\lambda$ vs $\alpha$, PTT $\lambda$ vs $\varepsilon$).

---

## References & Back-links
- [[Viscoelastic_Training]]
- [[Viscoelastic_Fluids]]
- [[High_Weissenberg_Number_Problem]]
- [[ViscoelasticNet]]
- [[Mesh_Convergence_Protocol]]
