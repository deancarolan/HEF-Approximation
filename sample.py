import random
import math
import csv
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict
from tqdm import tqdm


import chess
import chess.pgn
import chess.engine


# -----------------------------
# Config
# -----------------------------

STOCKFISH_PATH = "/usr/games/stockfish"  # <-- change this
PGN_PATH = ""                            # <-- your 100k games file
OUT_CSV = "fen_tnorm.csv"

LOW_ELO_MIN = 400
LOW_ELO_MAX = 2000
BIN_SIZE = 100
N_GAMES_TARGET = 5000

# Position extraction
MIN_PLIES = 10        # skip very early opening
MAX_PLIES = 120       # skip very long games / endgame grind
POSITIONS_PER_GAME = 1  # set >1 if you want more than one position per game

# Stockfish settings
DEPTH = 12            # increase for stronger eval, slower
CP_TANH_K = 400.0     # tanh scaling factor for cp normalization


# -----------------------------
# Helpers
# -----------------------------

def safe_int(x: Optional[str]) -> Optional[int]:
    try:
        return int(x) if x is not None else None
    except ValueError:
        return None

def get_elo(game: chess.pgn.Game) -> Tuple[Optional[int], Optional[int]]:
    w = safe_int(game.headers.get("WhiteElo"))
    b = safe_int(game.headers.get("BlackElo"))
    return w, b

def in_low_elo_band(w: Optional[int], b: Optional[int]) -> bool:
    if w is None or b is None:
        return False
    return (LOW_ELO_MIN <= w <= LOW_ELO_MAX) and (LOW_ELO_MIN <= b <= LOW_ELO_MAX)

def avg_elo_bin(w: int, b: int) -> int:
    avg = (w + b) // 2
    return (avg // BIN_SIZE) * BIN_SIZE

def centipawn_to_tnorm(cp: int, k: float = CP_TANH_K) -> float:
    # squash cp into [-1,1]
    return float(math.tanh(cp / k))

def mate_to_tnorm(mate_in: int) -> float:
    # mate_in > 0 means side-to-move mates in N; <0 means gets mated
    sgn = 1.0 if mate_in > 0 else -1.0
    n = abs(mate_in)
    # approaches 1 as mate gets closer; stays in (-1,1)
    return sgn * (1.0 - 1.0 / (n + 1.0))

def eval_position(engine: chess.engine.SimpleEngine, board: chess.Board, depth: int) -> float:
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    score = info["score"].pov(board.turn)  # score from side-to-move POV

    if score.is_mate():
        mate_n = score.mate()
        # mate() returns int (can be None in some cases; be safe)
        if mate_n is None:
            return 1.0  # treat as winning if mate flagged but N missing
        return mate_to_tnorm(mate_n)

    cp = score.score(mate_score=100000)
    # score() should be int here; still guard
    if cp is None:
        return 0.0
    return centipawn_to_tnorm(int(cp))

def pick_positions_from_game(game: chess.pgn.Game, positions_per_game: int) -> List[chess.Board]:
    """
    Returns up to positions_per_game boards sampled from the game.
    We sample a random ply in [MIN_PLIES, min(MAX_PLIES, game_length)].
    """
    node = game
    moves = []
    while node.variations:
        node = node.variations[0]
        moves.append(node.move)

    if len(moves) < MIN_PLIES + 1:
        return []

    upper = min(len(moves), MAX_PLIES)
    if upper <= MIN_PLIES:
        return []

    boards = []
    # sample unique ply indices
    ply_indices = random.sample(range(MIN_PLIES, upper), k=min(positions_per_game, upper - MIN_PLIES))
    ply_indices.sort()

    board = game.board()
    idx_set = set(ply_indices)

    for i, mv in enumerate(moves):
        board.push(mv)
        # i is 0-based ply index after pushing mv; board now at ply i+1
        if (i + 1) in idx_set:
            boards.append(board.copy(stack=False))

    return boards

def read_lowelo_games_by_bin(pgn_path: str, max_games_scan: Optional[int] = None) -> Dict[int, List[int]]:
    """
    First pass: scan PGN and collect file offsets for games that meet low-elo criteria, grouped by rating bin.
    This avoids storing 100k game objects in memory.
    """
    bins: Dict[int, List[int]] = {}
    with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
        game_count = 0
        while True:
            offset = f.tell()
            game = chess.pgn.read_game(f)
            if game is None:
                break
            game_count += 1
            if max_games_scan is not None and game_count > max_games_scan:
                break

            w, b = get_elo(game)
            if not in_low_elo_band(w, b):
                continue
            bin_key = avg_elo_bin(w, b)  # type: ignore[arg-type]
            bins.setdefault(bin_key, []).append(offset)

    return bins

def uniform_sample_offsets(bins: Dict[int, List[int]], n_target: int) -> List[int]:
    """
    Uniform across bins: pick equal count per bin where possible, then fill remainder.
    """
    bin_keys = sorted(bins.keys())
    if not bin_keys:
        raise ValueError("No games found in the specified low-elo band.")

    # how many per bin
    per_bin = n_target // len(bin_keys)
    sampled: List[int] = []

    # sample per bin
    for bk in bin_keys:
        offsets = bins[bk]
        if not offsets:
            continue
        k = min(per_bin, len(offsets))
        sampled.extend(random.sample(offsets, k=k))

    # fill remainder from all remaining offsets
    remaining = n_target - len(sampled)
    if remaining > 0:
        all_offsets = []
        already = set(sampled)
        for bk in bin_keys:
            for off in bins[bk]:
                if off not in already:
                    all_offsets.append(off)
        if all_offsets:
            sampled.extend(random.sample(all_offsets, k=min(remaining, len(all_offsets))))

    random.shuffle(sampled)
    return sampled[:n_target]

def load_game_at_offset(pgn_path: str, offset: int) -> Optional[chess.pgn.Game]:
    with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
        f.seek(offset)
        return chess.pgn.read_game(f)

def main():
    random.seed(0)

    # Pass 1: bin low-elo games by average rating
    bins = read_lowelo_games_by_bin(PGN_PATH)
    offsets = uniform_sample_offsets(bins, N_GAMES_TARGET)
    print(f"Selected {len(offsets)} games across {len(bins)} rating bins.")

    # Stockfish
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)

    try:
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["fen", "T_norm"])

            rows_written = 0

            for off in tqdm(offsets, desc="Evaluating games", unit="game"):
                game = load_game_at_offset(PGN_PATH, off)
                if game is None:
                    continue

                boards = pick_positions_from_game(game, POSITIONS_PER_GAME)
                if not boards:
                    continue

                for board in boards:
                    # Evaluate from White POV, not side-to-move POV:
                    # We computed from side-to-move POV in eval_position(),
                    # so convert to White POV by flipping sign if it's Black to move.
                    t = eval_position(engine, board, DEPTH)
                    if board.turn == chess.BLACK:
                        t = -t

                    writer.writerow([board.fen(), t])
                    rows_written += 1

            print(f"Wrote {rows_written} rows to {OUT_CSV}")

    finally:
        engine.quit()

if __name__ == "__main__":
    main()
