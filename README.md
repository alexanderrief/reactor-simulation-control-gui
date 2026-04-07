# PR Simulation and Control

Desktop application for reactor simulation and control design (open-loop and closed-loop) with a clean MVC GUI and modular numerical backend.

## Features

- Open-loop simulation for `ReactorModel` and `SensorReactorModel`
- Closed-loop simulation with:
  - State Feedback + Prefilter
  - State Feedback + Feedforward (flatness-based)
- Multiple solver options (`SciPy RK45`, `RK4`, `Euler`)
- Progress bar for long-running simulations
- Separate matplotlib plot windows with CSV/PNG export

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the GUI from project root:

```bash
python -m gui
```

## Project Structure

- `gui/` - Tkinter UI, presenter/controller logic, plotting services
- `libs/` - models, solvers, controllers, observers, simulation core

## Tech Stack

- Python 3
- NumPy, SciPy, Matplotlib
- python-control (`control`)
- SymPy

## Notes

- The app is structured so GUI and simulation logic are clearly separated (`gui` vs `libs`).

