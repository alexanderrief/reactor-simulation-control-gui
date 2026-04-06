# Code nachvollziehen – Anleitung

Diese Anleitung hilft dir, den **Ablauf von der GUI bis zur numerischen Simulation** zu verstehen und die **Rollen von Klassen, Fabriken (Factories) und Services** einzuordnen. Ergänze die markierten Stellen mit **eigenen Bildern** (z. B. Screenshots der GUI, handschriftliche Skizzen, exportierte UML aus der IDE).

---

## 1. Schnellstart im Projekt

| Schritt | Was du tust |
|--------|----------------|
| Projektroot | Ordner, in dem `libs/`, `gui/` und `requirements.txt` liegen. |
| GUI starten | Im Projektroot: `python -m gui` (nicht `python gui -m`). |
| Einstiegspunkt | `gui/__main__.py` → `gui/app.py` → `MainWindow` + `MainPresenter`. |

**Empfohlene Lesereihenfolge (einmal durchgehen):**

1. `gui/app.py` – Fenster erzeugen, Größe, `mainloop`.
2. `gui/views/main_window.py` – nur Darstellung (Tabs, Variablen, Fortschrittsbalken).
3. `gui/mvc/main_presenter.py` – Logik: Parameter lesen, Thread starten, Service aufrufen, Plots öffnen.
4. `gui/services/simulation_service.py` – baut aus Strings/Parametern die **libs**-Objekte und startet Open- oder Closed-Loop.
5. `gui/registry/components.py` – **Factories**: `build_model`, `build_solver`, `build_observer`, `build_controller`.
6. `libs/simulation/open_loop.py` / `closed_loop.py` – eigentliche Zeitintegration.
7. `libs/solvers/base.py` + konkrete Solver – wo `integrate(..., progress_callback=...)` lebt.

---

## 2. Grobe Architektur (Schichten)

```mermaid
flowchart TB
    subgraph gui_layer["gui/ – Oberfläche"]
        MW[MainWindow]
        MP[MainPresenter]
        SS[SimulationService]
        REG[registry/components.py]
        PW[plot_windows]
    end

    subgraph libs_layer["libs/ – Fachlogik, ohne Tk"]
        M[models/ ReactorModel, SensorReactorModel]
        SL[solvers/ SciPy, RK4, Euler]
        C[controllers/]
        O[observers/ ReactorLuenbergerObserver]
        SIM[simulation/ OpenLoop, ClosedLoop]
    end

    MW --> MP
    MP --> SS
    SS --> REG
    SS --> SIM
    REG --> M
    REG --> SL
    REG --> C
    REG --> O
    MP --> PW
    SIM --> SL
    SIM --> M
    SIM --> C
    SIM --> O
```

**Merksatz:** `gui` kennt Tkinter und Threads; `libs` ist **rein numerisch** und testbar ohne GUI.

---

## 3. MVC in diesem Projekt

| Begriff | Hier konkret |
|--------|----------------|
| **Model** | `AppState` (`gui/mvc/state.py`) + die fachlichen Objekte in `libs/` (Modell, Solver, …). |
| **View** | `MainWindow` – Widgets, `StringVar`, keine Simulation. |
| **Controller** | `MainPresenter` – reagiert auf Klicks, orchestriert Service und Plot-Fenster. |

```mermaid
sequenceDiagram
    participant User
    participant View as MainWindow
    participant Pres as MainPresenter
    participant Svc as SimulationService
    participant Lib as OpenLoopSimulation / ClosedLoopSimulation

    User->>View: Simulation starten
    View->>Pres: Callback
    Pres->>Pres: Thread starten
    Pres->>Svc: run_open_loop / run_closed_loop
    Svc->>Lib: run_reactor / run / …
    Lib-->>Svc: SimulationResult
    Svc-->>Pres: SimulationResult
    Pres->>View: Fortschritt (after)
    Pres->>Pres: Plot-Fenster (matplotlib)
```

### Bildplatzhalter – MVC

Lege z. B. unter `docs/assets/` eine Datei ab und binde sie hier ein:

```markdown
![MVC Übersicht](assets/dein-screenshot-mvc.png)
```

*Vorschlag:* Screenshot mit **MainWindow** links und einem Pfeil zu **MainPresenter** / **SimulationService** (kann auch eine handschriftliche Skizze sein).

---

## 4. Factories / Registry (`gui/registry/components.py`)

Die Comboboxen in der GUI liefern **Strings** (Modellname, Solvername, Controller-ID). Die echten Python-Objekte entstehen zentral in **Factory-Funktionen**:

| Funktion | Ergebnis |
|----------|-----------|
| `build_model(name, params)` | `ReactorModel` oder `SensorReactorModel` |
| `build_solver(name, rtol, atol)` | `ScipyIvpSolver`, `RK4FixedSolver`, `EulerFixedSolver` |
| `build_observer(params, L)` | `ReactorLuenbergerObserver` |
| `build_controller(id, obs, spec)` | `StateFeedbackController` oder `FlatnessFeedbackController` |

```mermaid
flowchart LR
    subgraph inputs["Eingaben aus der GUI"]
        N[Modell-String]
        S[Solver-String]
        C[Controller-ID + spec Dict]
        L[Beobachter L Vektor]
    end

    subgraph factories["components.py"]
        BM[build_model]
        BS[build_solver]
        BO[build_observer]
        BC[build_controller]
    end

    N --> BM
    S --> BS
    L --> BO
    C --> BC
    BO --> BC
```

**Wichtig:** Neue Stellgrößen oder Regler müssen hier und in den `list_*()`-Funktionen konsistent eingetragen werden, sonst findet die GUI sie nicht.

### Bildplatzhalter – Factories

Einfügen (wenn du ein Bild hast), z. B.:

`![Factory-Zusammenspiel](assets/factories.png)`

Der Ordner `docs/assets/` ist dafür gedacht (siehe `docs/assets/README.md`). Ohne Bild: die Mermaid-Grafik oben reicht.

---

## 5. Ablauf Open-Loop vs. Closed-Loop

### Open-Loop

1. `MainPresenter._run_open_loop` liest alle Felder aus `MainWindow`.
2. `SimulationService.run_open_loop` erzeugt **Plant** (`build_model`) und **Solver** (`build_solver`), packt sie in `OpenLoopSimulation`.
3. Je nach Modell: `run_reactor` (3 Zustände) oder `run_sensor_reactor` (5 Zustände).
4. Ergebnis: `SimulationResult` → `show_open_loop_figure` in `gui/services/plot_windows.py`.

### Closed-Loop

1. `run_closed_loop` baut **Observer** (`build_observer`), **Controller** (`build_controller`), **Solver** (`build_solver`).
2. `ClosedLoopSimulation.run` verkettet Rechterhandseite (ODE) und ruft `solver.integrate(...)` auf.
3. Plot: `show_closed_loop_figure`.

```mermaid
flowchart TB
    subgraph OL["Open-Loop"]
        OL1[OpenLoopSimulation]
        OL2[Plant + Solver]
        OL1 --> OL2
    end

    subgraph CL["Closed-Loop"]
        CL1[ClosedLoopSimulation]
        CL2[Observer + Controller + Solver]
        CL1 --> CL2
    end
```

---

## 6. Simulation in `libs/simulation`

| Klasse | Aufgabe |
|--------|---------|
| `OpenLoopSimulation` | Nur Streckenmodell; kein Reglerkreis. |
| `ClosedLoopSimulation` | Zustand = Anlage + Beobachter; `control_law` liefert Stellgröße. |
| `SimulationResult` | Einheitlicher Container für `t`, `x`, optional `x_hat`, `u`. |

Die Solver implementieren ein gemeinsames Interface (`libs/solvers/base.py`): `integrate(fun, t_span, y0, t_eval, *, progress_callback)`.

### Bildplatzhalter – Datenfluss Ergebnis

Screenshot oder Skizze: `SimulationResult` mit Arrays `t`, `x` und bei Closed-Loop `u`, `x_hat`.

---

## 7. Thread und Fortschrittsbalken

Lange Läufe blockieren nicht das Tk-Fenster:

- `MainPresenter` startet einen **`threading.Thread`**.
- Der Solver ruft `progress_callback(p)` mit `p ∈ [0,1]` auf.
- Die GUI aktualisiert den Balken nur im Hauptthread: `root.after(0, ...)`.

```mermaid
flowchart LR
    T[Worker-Thread] -->|integrate| SOL[Solver]
    SOL -->|progress_callback| CB[Callback]
    CB -->|after| UI[Hauptthread Tk]
```

---

## 8. Ordnerüberblick (vereinfacht)

```
Projektroot/
├── gui/
│   ├── __main__.py          # Start: PYTHONPATH = Projektroot
│   ├── app.py               # Tk root, MainWindow, MainPresenter
│   ├── views/main_window.py
│   ├── mvc/main_presenter.py, state.py
│   ├── services/
│   │   ├── simulation_service.py
│   │   ├── plot_windows.py
│   │   └── plot_export.py
│   └── registry/components.py   # Factories
├── libs/
│   ├── models/
│   ├── solvers/
│   ├── controllers/
│   ├── observers/
│   ├── simulation/
│   └── parameter.py
├── Regelung/, Steuerung/, …     # ältere/Skripte (oft getrennt von gui)
└── docs/
    └── CODE_NACHVOLLZIEHEN.md   # diese Datei
```

---

## 9. Tipps zum selbst Erkunden

1. **Debugger:** Breakpoint in `MainPresenter._run_open_loop` / `_run_closed_loop` und einen Schritt in `SimulationService`.
2. **Print nur temporär:** In `ClosedLoopSimulation.run` siehst du die Größe von `z0` und die Struktur der ODE.
3. **Keine GUI:** `SimulationService` direkt in einem kleinen Skript importieren und mit festen Strings aufrufen – schneller als jedes Mal die GUI zu bedienen.

---

## 10. Checkliste „habe ich’s verstanden?“

- [ ] Wo wird entschieden, ob 3- oder 5-Zustandsmodell simuliert wird?
- [ ] Welche Funktion wandelt den String `"SciPy RK45"` in eine Klasse?
- [ ] Warum darf `progress_callback` nicht direkt aus dem Worker-Thread Widgets anfassen?
- [ ] Wo liegt die rechte Seite der ODE für den geschlossenen Kreis?

Wenn du diese Punkte erklären kannst (auch mündlich), hast du den Kern durchdrungen.

---

*Erstellt für das PR-Projekt Simulation & Regelung. Passe Pfade zu Bildern unter `docs/assets/` nach Belieben an.*
