# Method: COMSOL Boundary Extraction

## Overview
Questa pagina documenta sia la procedura di definizione dei confini in **COMSOL Multiphysics** tramite Selezioni Esplicite, sia la pipeline Python implementata in `final_roll/src/utils.py` (`_extract_boundary_groups`) per estrarre i gruppi al contorno della geometria **Four-Roll Mill** dai file `.mphtxt`.

---

## 1. Procedura in COMSOL Multiphysics (Explicit Selections)

1. **Albero del Modello (Model Builder)**: Aprire il file `.mph` ed espandere il componente (es. **Component 1**).
2. **Accedere alle Selezioni**: Fare clic destro su **Definitions** $\to$ **Selections** $\to$ **Explicit**.
3. **Configurare la Selezione**: Impostare **Geometric entity level** su **Boundary** (o **Point** per il punto singolo di pressione) e selezionare le entità geometriche desiderate.
4. **Assegnare i Nomi Canonici del Four-Roll Mill**:
   - `Walls`: pareti esterne quadrate del dominio ($x, y = \pm 0.025\,\mathrm{m}$).
   - `Roll1`, `Roll2`, `Roll3`, `Roll4`: i 4 cilindri rotanti interni ($R = 5\,\mathrm{mm}$).
   - `PressurePoint`: singolo nodo di riferimento Dirichlet per fissare la costante di gauge della pressione ([[Pressure_Point_Anchoring]]).
   *(In geometrie storiche come il canale 1D venivano usati `Inlet`, `Outlet`, `Walls`.)*

---

## 2. Pipeline Python Reale (`_extract_boundary_groups` in `final_roll/src/utils.py`)

Quando `load_data()` carica un dataset CSV da `COMSOL/4roll/Datasets/`, abbina la corrispondente mesh geometrica `COMSOL/4roll/Geom/4_roll_mill_geom_{mesh_tag}.mphtxt` (disponibile per `5k, 12k, 29k, 52k, 88k, 125k`):
1. **Parsing delle Selezioni Esplicite / Fallback Canonico**: Legge gli indici dei vertici dai nodi *Explicit Selection* nel `.mphtxt`; se mancanti, applica la mappatura geometrica canonica sulle entità di bordo (`Walls`, `Roll1–4`).
2. **Calcolo delle Normali Esterne**: Ricostruisce le normali uscenti dagli elementi triangolari adiacenti a ciascun segmento di bordo.
3. **Matching Topologico (`scipy.spatial.cKDTree`)**: Mappa i nodi della mesh `.mphtxt` sulle coordinate reali presenti nel dataset CSV.
4. **Auto-Generazione del `PressurePoint`**: Se `"PressurePoint"` non è definito come selezione esplicita, seleziona automaticamente il primo nodo del primo gruppo di bordo disponibile (tipicamente `Walls`, vedi [[Pressure_Point_Anchoring]]).

## Riferimenti
- [[00_Index]]
- [[Pressure_Point_Anchoring]]
- [[Viscoelastic_Training]]
- [[Mesh_Convergence_Protocol]]
