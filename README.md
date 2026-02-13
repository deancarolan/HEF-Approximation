# HEF-Approximation

This project provides tools for chess position evaluation and analysis, focusing on heuristic evaluation function (HEF) approximation. It generates labeled chess datasets from PGN games and implements position evaluation logic.

## Files

- **`eval.py`**: Core chess evaluation module
  - FEN board parsing and position representation
  - Piece movement and attack calculation
  - Position evaluation metrics and heuristics
  - 953 lines of chess logic

- **`sample.py`**: Dataset generation script
  - Extracts chess positions from PGN game files
  - Evaluates positions using Stockfish chess engine with tanh normalization
  - Converts centipawn and mate scores to [-1, 1] range using tanh
  - Filters positions by player Elo rating
  - Generates labeled CSV datasets for training/analysis
  - Configurable depth, position frequency, and Elo ranges

- **`requirements.txt`**: Project dependencies
  - `chess` / `python-chess`: Chess game handling and pgn parsing
  - `numpy`, `pandas`: Data processing
  - `tqdm`: Progress bars

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure `sample.py` before running:
   - Set `STOCKFISH_PATH` to your Stockfish installation path (currently `/usr/games/stockfish`)
   - Set `PGN_PATH` to your PGN games file path (currently empty - **must be set**)
   - Adjust parameters like `DEPTH`, `LOW_ELO_MIN/MAX`, and `N_GAMES_TARGET` as needed

## Usage

Run the dataset generation script:
```bash
python sample.py
```

This will:
- Parse the specified PGN file
- Extract positions from games within your Elo range
- Evaluate each position using Stockfish
- Save labeled positions to the configured CSV file

## Configuration (sample.py)

Key parameters:
- `STOCKFISH_PATH`: Path to Stockfish engine executable
- `PGN_PATH`: Path to input PGN file (required)
- `OUT_CSV`: Output CSV filename (default: `fen_tnorm.csv`)
- `LOW_ELO_MIN/MAX`: Filter games by player rating
- `DEPTH`: Stockfish search depth (higher = stronger eval, slower)
- `CP_TANH_K`: Tanh scaling factor for centipawn normalization (400.0)
- `MIN_PLIES/MAX_PLIES`: Skip opening and long endgame positions
- `POSITIONS_PER_GAME`: Number of positions to extract per game
