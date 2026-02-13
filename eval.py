from __future__ import annotations
import itertools
import pandas as pd
import math
import statistics as stat
import numpy as np
import chess
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

FILES = "abcdefgh"

ROOK_DIRS = [(1,0), (-1,0), (0,1), (0,-1)]
BISHOP_DIRS = [(1,1), (1,-1), (-1,1), (-1,-1)]
QUEEN_DIRS = ROOK_DIRS + BISHOP_DIRS
KING_DELTAS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if not (dr == 0 and dc == 0)]

KNIGHT_DELTAS = [
    (2,1), (2,-1), (-2,1), (-2,-1),
    (1,2), (1,-2), (-1,2), (-1,-2)
]

@dataclass(frozen=True)
class Piece:
    kind: str   # piece char as in FEN board: 'N','b', etc.
    color: str  # 'w' or 'b'
    r: int      # 0..7 (0 is rank 8)
    c: int      # 0..7 (0 is file a)

def in_bounds(r: int, c: int) -> bool:
    return 0 <= r < 8 and 0 <= c < 8

def parse_fen_board(fen: str) -> Tuple[List[List[Optional[str]]], str]:
    """
    Returns (board, side_to_move). board[r][c] is piece char or None.
    FEN ranks: r=0 is rank 8.
    """
    parts = fen.strip().split()
    if len(parts) < 2:
        raise ValueError("FEN must have at least board + side-to-move fields.")
    board_part, stm = parts[0], parts[1]
    rows = board_part.split("/")
    if len(rows) != 8:
        raise ValueError("Board part must have 8 ranks separated by '/'.")

    board: List[List[Optional[str]]] = [[None]*8 for _ in range(8)]
    for r, row in enumerate(rows):
        c = 0
        for ch in row:
            if ch.isdigit():
                c += int(ch)
            else:
                if c >= 8:
                    raise ValueError("Too many files in a rank.")
                board[r][c] = ch
                c += 1
        if c != 8:
            raise ValueError("Each rank must expand to 8 files.")
    return board, stm

def iter_pieces(board: List[List[Optional[str]]]) -> List[Piece]:
    pieces: List[Piece] = []
    for r in range(8):
        for c in range(8):
            p = board[r][c]
            if p is None:
                continue
            color = "w" if p.isupper() else "b"
            pieces.append(Piece(kind=p, color=color, r=r, c=c))
    return pieces

def chebyshev_adjacent(a: Tuple[int,int], b: Tuple[int,int]) -> bool:
    return max(abs(a[0]-b[0]), abs(a[1]-b[1])) == 1

def seen_knight(r: int, c: int) -> Set[Tuple[int,int]]:
    s: Set[Tuple[int,int]] = set()
    for dr, dc in KNIGHT_DELTAS:
        rr, cc = r+dr, c+dc
        if in_bounds(rr, cc):
            s.add((rr, cc))
    return s

def seen_king(r: int, c: int) -> Set[Tuple[int, int]]:
    s: Set[Tuple[int, int]] = set()
    for dr, dc in KING_DELTAS:
        rr, cc = r + dr, c + dc
        if in_bounds(rr, cc):
            s.add((rr, cc))
    return s

def pawn_advancement(p: Piece) -> float:
    if p.kind.upper() != 'P':
        return 0.0
    if p.color == 'w':
        advancement = 6 - p.r
    else:
        advancement = p.r - 1
    advancement = max(0, min(6, advancement)) 
    return advancement / 6

def pieces_count_side(board, side):
    pieces = iter_pieces(board)
    count = 0
    for p in pieces:
        if p.color == side:
            count+=1
    return count

def seen_sliding_xray_enemies(
    board: List[List[Optional[str]]],
    piece: Piece,
    dirs: List[Tuple[int,int]]
) -> Set[Tuple[int,int]]:
    """
    Ray-trace to edge.
    Include occupied squares.
    Stop beyond ALLY pieces.
    Continue beyond ENEMY pieces (x-ray through enemies).
    """
    seen: Set[Tuple[int,int]] = set()
    for dr, dc in dirs:
        rr, cc = piece.r + dr, piece.c + dc
        while in_bounds(rr, cc):
            seen.add((rr, cc))
            occ = board[rr][cc]
            if occ is not None:
                occ_color = "w" if occ.isupper() else "b"
                if occ_color == piece.color:
                    break  # ally blocks
                # enemy does not block: keep going
            rr += dr
            cc += dc
    return seen

def seen_squares(board: List[List[Optional[str]]], piece: Piece) -> Set[Tuple[int,int]]:
    k = piece.kind.upper()
    if k == "N":
        return seen_knight(piece.r, piece.c)
    if k == "B":
        return seen_sliding_xray_enemies(board, piece, BISHOP_DIRS)
    if k == "R":
        return seen_sliding_xray_enemies(board, piece, ROOK_DIRS)
    if k == "Q":
        return seen_sliding_xray_enemies(board, piece, QUEEN_DIRS)
    return set()

def max_seen_squares(piece: Piece) -> int:
    k = piece.kind.upper()
    if k == "N":
        return 8
    if k == "B":
        return 13
    if k == "R":
        return 14
    if k == "Q":
        return 27
    else: 
        return 1

def piece_activity(board, p: Piece) -> float:
    k = p.kind.upper()
    if k == 'P':
        return pawn_advancement(p)
    elif k == 'K':
        return 0
    else:
        return len(seen_squares(board, p))

def grab_kings(pieces: List[Piece]) -> List[Piece]:
    kings = []
    for p in pieces:
        if p.kind in ('K','k'):
            kings.append(p)
    return kings

def piece_value(piece: Piece) -> int:
    p = piece.kind.upper()
    if p == 'Q':
        return 9
    if p == 'R':
        return 5
    if p in ('B', 'N'):
        return 3
    if p == 'P':
        return 1
    return 0

def has_bishop_pair(pieces: List[Piece], color: str) -> bool:
    return sum(1 for p in pieces if p.color == color and p.kind.upper() == "B") >= 2

def pawns_by_file(board: List[List[Optional[str]]], color: str) -> List[int]:
    counts = [0] * 8
    target = "P" if color == "w" else "p"
    for r in range(8):
        for c in range(8):
            if board[r][c] == target:
                counts[c] += 1
    return counts

def doubled_pawn_count(board: List[List[Optional[str]]], color: str) -> int:
    counts = pawns_by_file(board, color)
    return sum(1 for k in counts if k >= 2)  # number of files with >=2 pawns

def isolated_pawn_count(board: List[List[Optional[str]]], color: str) -> int:
    counts = pawns_by_file(board, color)
    iso = 0
    for f in range(8):
        if counts[f] == 0:
            continue
        left = counts[f-1] if f-1 >= 0 else 0
        right = counts[f+1] if f+1 <= 7 else 0
        if left == 0 and right == 0:
            iso += counts[f]  # all pawns on this file are isolated
    return iso

def pawn_squares(board: List[List[Optional[str]]], color: str) -> List[Tuple[int,int]]:
    target = "P" if color == "w" else "p"
    out: List[Tuple[int,int]] = []
    for r in range(8):
        for c in range(8):
            if board[r][c] == target:
                out.append((r,c))
    return out

def is_passed_pawn(board: List[List[Optional[str]]], r: int, c: int, color: str) -> bool:
    enemy = "p" if color == "w" else "P"
    files = [fc for fc in (c-1, c, c+1) if 0 <= fc < 8]

    if color == "w":
        # squares "ahead" are decreasing r (toward rank 8)
        for rr in range(r-1, -1, -1):
            for fc in files:
                if board[rr][fc] == enemy:
                    return False
    else:
        # black ahead is increasing r (toward rank 1 from black side; in this indexing r increases downward)
        for rr in range(r+1, 8):
            for fc in files:
                if board[rr][fc] == enemy:
                    return False
    return True

def passed_pawn_count(board: List[List[Optional[str]]], color: str) -> int:
    cnt = 0
    for r,c in pawn_squares(board, color):
        if is_passed_pawn(board, r, c, color):
            cnt += 1
    return cnt

def pawn_structure_score(board: List[List[Optional[str]]], color: str) -> float:
    """
    Returns a pawn-structure quality score in [0,1].
    Higher is better.
    """
    passed_ = passed_pawn_count(board, color) / 8.0     # good, in [0,1]
    isolated_ = isolated_pawn_count(board, color) / 8.0 # bad, in [0,1]
    doubled_ = doubled_pawn_count(board, color) / 8.0   # bad, in [0,1]

    # Weighted combination: tune weights later via LS if you split into separate features.
    # Here we keep it simple and bounded.
    score = 0.60 * passed_ + 0.20 * (1.0 - isolated_) + 0.20 * (1.0 - doubled_)

    return max(0.0, min(1.0, score))

def enemy_half_squares(color: str) -> Set[Tuple[int,int]]:

    s = set()
    if color == "w":
        rs = range(0, 4)
    else:
        rs = range(4, 8)
    for r in rs:
        for c in range(8):
            s.add((r,c))
    return s

def pawn_space(board: List[List[Optional[str]]], color: str) -> float:
    target = "P" if color == "w" else "p"
    enemy_half = enemy_half_squares(color)
    cnt = 0
    for r in range(8):
        for c in range(8):
            if board[r][c] == target and (r,c) in enemy_half:
                cnt += 1
    return cnt / 8.0

def control_space(board: List[List[Optional[str]]], pieces: List[Piece], color: str) -> float:

    enemy_half = enemy_half_squares(color)
    controlled: Set[Tuple[int,int]] = set()

    for p in pieces:
        if p.color != color:
            continue
        k = p.kind.upper()
        if k == "P":
            if p.color == "w":
                for dc in (-1, 1):
                    rr, cc = p.r - 1, p.c + dc
                    if in_bounds(rr, cc):
                        controlled.add((rr, cc))
            else:
                for dc in (-1, 1):
                    rr, cc = p.r + 1, p.c + dc
                    if in_bounds(rr, cc):
                        controlled.add((rr, cc))
        elif k == "K":
            continue
        else:
            controlled |= seen_squares(board, p)

    controlled &= enemy_half
    return len(controlled) / 32.0 

def space_score(board: List[List[Optional[str]]], pieces: List[Piece], color: str) -> float:
    ps = pawn_space(board, color)
    cs = control_space(board, pieces, color)
    score = 0.60 * ps + 0.40 * cs
    return max(0.0, min(1.0, score))

def file_squares(file_c: int) -> List[Tuple[int,int]]:
    return [(r, file_c) for r in range(8)]

def sliding_stop(board: List[List[Optional[str]]], piece: Piece, dirs: List[Tuple[int,int]]) -> Set[Tuple[int,int]]:
    seen: Set[Tuple[int,int]] = set()
    for dr, dc in dirs:
        rr, cc = piece.r + dr, piece.c + dc
        while in_bounds(rr, cc):
            seen.add((rr, cc))
            if board[rr][cc] is not None:
                break
            rr += dr
            cc += dc
    return seen

def seen_file_control_squares(board: List[List[Optional[str]]], p: Piece) -> Set[Tuple[int,int]]:
    k = p.kind.upper()
    if k == "R":
        return sliding_stop(board, p, ROOK_DIRS)
    if k == "Q":
        return sliding_stop(board, p, ROOK_DIRS)
    return set()

def key_file_control_components(board: List[List[Optional[str]]], pieces: List[Piece]) -> Tuple[float, float]:
    per_file = []
    for file_c in range(8):
        squares = set(file_squares(file_c))

        w_ctrl = 0
        b_ctrl = 0
        for p in pieces:
            if p.kind.upper() not in ("R", "Q"):
                continue
            ctrl = seen_file_control_squares(board, p) & squares
            if p.color == "w":
                w_ctrl += len(ctrl)
            else:
                b_ctrl += len(ctrl)

        keyness = w_ctrl + b_ctrl
        per_file.append((keyness, w_ctrl, b_ctrl))

    central_order = [3, 4, 2, 5, 1, 6, 0, 7]  # d,e,c,f,b,g,a,h
    best = None
    best_key = -1
    for idx in central_order:
        keyness, w_ctrl, b_ctrl = per_file[idx]
        if keyness > best_key:
            best_key = keyness
            best = (w_ctrl, b_ctrl)

    if best is None or best_key <= 0:
        return 0.0, 0.0

    w_ctrl, b_ctrl = best

    w = min(8, w_ctrl) / 8.0
    b = min(8, b_ctrl) / 8.0
    return w, b

def pawn_attack_map(board: List[List[Optional[str]]], color: str) -> Set[Tuple[int,int]]:
    attacked: Set[Tuple[int,int]] = set()
    target = "P" if color == "w" else "p"

    for r in range(8):
        for c in range(8):
            if board[r][c] != target:
                continue
            if color == "w":
                for dc in (-1, 1):
                    rr, cc = r - 1, c + dc
                    if in_bounds(rr, cc):
                        attacked.add((rr, cc))
            else:
                for dc in (-1, 1):
                    rr, cc = r + 1, c + dc
                    if in_bounds(rr, cc):
                        attacked.add((rr, cc))
    return attacked

def candidate_hole_squares() -> Set[Tuple[int,int]]:
    return {(r, c) for r in range(2, 6) for c in range(2, 6)}

def minor_control_map(board: List[List[Optional[str]]], pieces: List[Piece], color: str) -> Set[Tuple[int,int]]:

    controlled: Set[Tuple[int,int]] = set()
    for p in pieces:
        if p.color != color:
            continue
        if p.kind.upper() in ("N", "B"):
            controlled |= seen_squares(board, p)
    return controlled

def hole_control_score(board: List[List[Optional[str]]], pieces: List[Piece], color: str) -> float:
    opp = "b" if color == "w" else "w"

    cand = candidate_hole_squares()
    opp_pawn_attacks = pawn_attack_map(board, opp)

    holes = cand - opp_pawn_attacks
    if not holes:
        return 0.0

    my_minor_ctrl = minor_control_map(board, pieces, color)

    occupied_by_minor = {
        (p.r, p.c) for p in pieces
        if p.color == color and p.kind.upper() in ("N", "B")
    }

    controlled_holes = {sq for sq in holes if (sq in my_minor_ctrl) or (sq in occupied_by_minor)}

    return len(controlled_holes) / 16.0

def king_position(pieces: List[Piece], color: str) -> Optional[Piece]:
    for p in pieces:
        if p.color == color and p.kind.upper() == "K":
            return p
    return None

def attackers_to_squares(board: List[List[Optional[str]]], pieces: List[Piece], color: str) -> Set[Tuple[int,int]]:
    attacked: Set[Tuple[int,int]] = set()
    for p in pieces:
        if p.color != color:
            continue
        if p.kind.upper() == "K":
            continue
        attacked |= seen_squares(board, p)
    return attacked

def king_zone_squares(king: Piece) -> Set[Tuple[int,int]]:

    z = seen_king(king.r, king.c)
    z.add((king.r, king.c))
    return z

def initiative_score(board: List[List[Optional[str]]], pieces: List[Piece], attacker_color: str) -> float:
    defender_color = "b" if attacker_color == "w" else "w"
    k_def = king_position(pieces, defender_color)
    if k_def is None:
        return 0.0

    zone = king_zone_squares(k_def)
    attacked = attackers_to_squares(board, pieces, attacker_color)

    pressured = zone & attacked
    return len(pressured) / max(1, len(zone))

def safe_moves_score(board: chess.Board, color: chess.Color, cap: int = 30) -> float:
    b = board.copy(stack=False)
    b.turn = color

    safe = 0
    for mv in b.legal_moves:
        moved_piece = b.piece_at(mv.from_square)
        if moved_piece is None:
            continue

        b.push(mv)

        to_sq = mv.to_square
        opp = not color

        attacked = b.is_attacked_by(opp, to_sq)

        defended = b.is_attacked_by(color, to_sq)

        if not (attacked and not defended):
            safe += 1

        b.pop()

    return min(safe, cap) / float(cap)

def dynamic_static_score(dynamic: float, static: float) -> float:
    return (dynamic - static) / (1.0 + dynamic + static)

PIECE_VALUE = {"P":1, "N":3, "B":3, "R":5, "Q":9, "K":0}

def attacks_map(board, pieces: List[Piece], color: str) -> Set[Tuple[int,int]]:
    s: Set[Tuple[int,int]] = set()
    for p in pieces:
        if p.color != color:
            continue
        if p.kind.upper() == "K":
            continue
        if p.kind.upper() == "P":
            if color == "w":
                for dc in (-1, 1):
                    rr, cc = p.r - 1, p.c + dc
                    if in_bounds(rr, cc): s.add((rr, cc))
            else:
                for dc in (-1, 1):
                    rr, cc = p.r + 1, p.c + dc
                    if in_bounds(rr, cc): s.add((rr, cc))
        else:
            s |= seen_squares(board, p)
    return s

def defended_map(board, pieces: List[Piece], color: str) -> Set[Tuple[int,int]]:
    return attacks_map(board, pieces, color)

def en_prise_count(board, pieces: List[Piece], victim_color: str) -> int:
    attacker_color = "b" if victim_color == "w" else "w"
    attacked_by_attacker = attacks_map(board, pieces, attacker_color)
    defended_by_victim = defended_map(board, pieces, victim_color)

    cnt = 0
    for p in pieces:
        if p.color != victim_color:
            continue
        if p.kind.upper() == "K":
            continue  # usually exclude king from 'hanging'
        sq = (p.r, p.c)
        if (sq in attacked_by_attacker) and (sq not in defended_by_victim):
            cnt += 1
    return cnt

def tactics_score_side(board, pieces: List[Piece], color: str) -> float:
    opp = "b" if color == "w" else "w"
    opp_pieces = [p for p in pieces if p.color == opp and p.kind.upper() != "K"]
    denom = max(1, len(opp_pieces))
    hanging = en_prise_count(board, pieces, victim_color=opp)
    return hanging / denom  # in [0,1]


# Lead in Development
def H_A(fen) -> Tuple[float, float, float]:
    board, _ = parse_fen_board(fen)
    pieces = iter_pieces(board)

    act_w = act_b = 0.0
    max_w = max_b = 0.0

    for p in pieces:
        act = piece_activity(board, p)
        den = max_seen_squares(p)

        if p.color == "w":
            act_w += act
            max_w += den
        else:
            act_b += act
            max_b += den

    A_w = act_w / max(1.0, max_w)
    A_b = act_b / max(1.0, max_b)
    return (A_w - A_b), A_w, A_b

# King Safety
def H_B(fen) -> Tuple[float, float, float]:
    board,_ = parse_fen_board(fen)
    pieces = iter_pieces(board)
    total_white, total_black = 0, 0

    for king in grab_kings(pieces):
        adj = seen_king(king.r, king.c)
        if not adj:
            return 0, 0, 0

        threatened: Set[Tuple[int, int]] = set()
        for p in pieces:
            if p.color == king.color:
                continue
            threatened |= seen_squares(board, p)

        threatened_adj = adj & threatened
        proportion = len(threatened_adj) / len(adj)
        safety = 1.0 - proportion

        if king.color == 'w':
            total_white = safety
        else:
            total_black = safety

    return (total_white - total_black), total_white, total_black

# Material
def H_C(fen) -> Tuple[float, float, float]:
    board,_ = parse_fen_board(fen)
    pieces = iter_pieces(board)
    total_white, total_black = 0, 0

    for p in pieces:
        if p.color == 'w':
            total_white += piece_value(p)
        else:
            total_black += piece_value(p)

    return (total_white - total_black)/39, total_white/39, total_black/39

# Superior Minor Piece
def H_D(fen) -> Tuple[float, float, float]:
    board,_ = parse_fen_board(fen)
    pieces = iter_pieces(board)

    def minor_quality(color: str) -> float:
        vals = []
        for p in pieces:
            if p.color == color and p.kind.upper() in ("N", "B"):
                den = max_seen_squares(p)
                if den <= 0:
                    continue
                vals.append(piece_activity(board, p) / den)

        if not vals:
            return 0.0

        vals.sort(reverse=True)
        top = vals[:2]
        avg = sum(top) / len(top)

        if has_bishop_pair(pieces, color):
            avg += 0.05

        return max(0.0, min(1.0, avg))

    total_white = minor_quality("w")
    total_black = minor_quality("b")

    return (total_white - total_black), total_white, total_black

# Pawn Structure
def H_E(fen) -> Tuple[float, float, float]:
    board, _ = parse_fen_board(fen)
    total_white = pawn_structure_score(board, "w")
    total_black = pawn_structure_score(board, "b")
    return (total_white - total_black), total_white, total_black

# Space
def H_F(fen) -> Tuple[float, float, float]:
    board, _ = parse_fen_board(fen)
    pieces = iter_pieces(board)

    total_white = space_score(board, pieces, "w")
    total_black = space_score(board, pieces, "b")

    return (total_white - total_black), total_white, total_black

# Control of a Key File
def H_G(fen) -> Tuple[float, float, float]:
    board, _ = parse_fen_board(fen)
    pieces = iter_pieces(board)

    total_white, total_black = key_file_control_components(board, pieces)
    return (total_white - total_black), total_white, total_black

# Control of a Hole/Weak Square
def H_H(fen: str) -> Tuple[float, float, float]:
    board, _ = parse_fen_board(fen)
    pieces = iter_pieces(board)

    total_white = hole_control_score(board, pieces, "w")
    total_black = hole_control_score(board, pieces, "b")

    return (total_white - total_black), total_white, total_black

# Initiative
def H_I(fen: str) -> Tuple[float, float, float]:
    board = chess.Board(fen)

    w = safe_moves_score(board, chess.WHITE, cap=30)
    b = safe_moves_score(board, chess.BLACK, cap=30)

    return (w - b), w, b

# Statics vs. Dynamics
def H_SD(fen) -> Tuple[float, float, float]:
    _, A_w, A_b = H_A(fen)
    _, INIT_w, INIT_b = H_I(fen)

    _, C_w, C_b = H_C(fen)
    _, E_w, E_b = H_E(fen)
    _, HOLE_w, HOLE_b = H_H(fen)

    # dynamic and static aggregates
    dyn_w = A_w + INIT_w
    dyn_b = A_b + INIT_b

    stat_w = C_w + E_w + HOLE_w
    stat_b = C_b + E_b + HOLE_b

    DS_w = dynamic_static_score(dyn_w, stat_w)
    DS_b = dynamic_static_score(dyn_b, stat_b)

    return (DS_w - DS_b), DS_w, DS_b

# Tactics
def H_TAC(fen: str) -> Tuple[float, float, float]:
    board, _ = parse_fen_board(fen)
    pieces = iter_pieces(board)

    w = tactics_score_side(board, pieces, "w")
    b = tactics_score_side(board, pieces, "b")

    return (w - b), w, b


HEFS: List[Callable[[str], Tuple[float, float, float]]] = [
    H_A, H_B, H_C, H_D, H_E, H_F, H_G, H_H, H_I
]
# Weight function that assigns uniform weights given the number of positions analyzed 
def weight(num_positions: int) -> float:
    if num_positions == 0:
        raise ValueError("No positions uploaded")
    return 1.0 / num_positions

def sign(x: float) -> int:
    if x > 0:
        return 1
    elif x < 0:
        return -1
    else:
        return 0

def build_Xy(fens: List[str], evals: List[float]) -> tuple[np.ndarray, np.ndarray]:
    n = len(fens)
    m = len(HEFS)
    X = np.empty((n, m), dtype=float)
    y = np.asarray(evals, dtype=float)

    for i, fen in enumerate(fens):
        for j, H in enumerate(HEFS):
            X[i, j] = float(H(fen)[0])
    return X, y

def fit_coeffs_lstsq(fens: List[str], evals: List[float], add_intercept: bool = True) -> np.ndarray:
    X, y = build_Xy(fens, evals)

    if add_intercept:
        X = np.column_stack([np.ones(len(y)), X])

    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return c

def rmse_from_Xy(X: np.ndarray, y: np.ndarray, c: np.ndarray) -> float:
    yhat = X @ c
    return float(np.sqrt(np.mean((y - yhat) ** 2)))

def linfty_from_Xy(X: np.ndarray, y: np.ndarray, c: np.ndarray) -> float:
    yhat = X @ c
    return float(np.max(np.abs(yhat - y)))

def errors_from_Xy(X: np.ndarray, y: np.ndarray, c: np.ndarray) -> Tuple[float, float]:
    yhat = X @ c
    resid = yhat - y
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    linf = float(np.max(np.abs(resid)))
    return rmse, linf

"""
HEFs that Minimize Error
"""
def precompute_full_X(fens: List[str], hefs: List[Callable[[str], Tuple[float,float,float]]]) -> np.ndarray:
    n = len(fens)
    m = len(hefs)
    X = np.empty((n, m), dtype=float)
    for i, fen in enumerate(fens):
        for j, H in enumerate(hefs):
            X[i, j] = float(H(fen)[0])
    return X

def fit_and_eval_subset(
    X_train_full: np.ndarray, y_train: np.ndarray,
    X_test_full: np.ndarray,  y_test: np.ndarray,
    cols: List[int],
    add_intercept: bool = True,
    clip_pred: bool = False
) -> float:
    Xtr = X_train_full[:, cols]
    Xte = X_test_full[:, cols]

    if add_intercept:
        Xtr = np.column_stack([np.ones(len(y_train)), Xtr])
        Xte = np.column_stack([np.ones(len(y_test)),  Xte])

    c, *_ = np.linalg.lstsq(Xtr, y_train, rcond=None)
    yhat = Xte @ c

    if clip_pred:
        yhat = np.clip(yhat, -1.0, 1.0)

    rmse = float(np.sqrt(np.mean((yhat - y_test) ** 2)))
    return rmse

def search_best_subset(
    fens_train: List[str], evals_train: List[float],
    fens_test: List[str],  evals_test: List[float],
    hefs: List[Callable[[str], Tuple[float,float,float]]],
    add_intercept: bool = True,
    clip_pred: bool = False,
    max_subset_size: int | None = None
):
    y_train = np.asarray(evals_train, dtype=float)
    y_test  = np.asarray(evals_test, dtype=float)

    X_train_full = precompute_full_X(fens_train, hefs)
    X_test_full  = precompute_full_X(fens_test, hefs)

    m = len(hefs)
    best = {
        "rmse": float("inf"),
        "cols": None,
        "names": None
    }

    for k in range(1, m + 1):
        if max_subset_size is not None and k > max_subset_size:
            break

        for cols in itertools.combinations(range(m), k):
            rmse = fit_and_eval_subset(
                X_train_full, y_train,
                X_test_full,  y_test,
                list(cols),
                add_intercept=add_intercept,
                clip_pred=clip_pred
            )

            if rmse < best["rmse"]:
                best["rmse"] = rmse
                best["cols"] = cols
                best["names"] = [hefs[j].__name__ for j in cols]

    return best

def sign_disagreement_rate(
    X: np.ndarray,
    y: np.ndarray,
    c: np.ndarray,
    t_min_abs: float = 0.5,
    q_min_abs: float = 0.0,
) -> Tuple[float, int, int]:
    y = np.asarray(y, dtype=float)
    Q = (X @ c).astype(float)

    # filter by oracle magnitude, and (optional) predictor magnitude
    mask = (np.abs(y) > t_min_abs) & (np.abs(Q) > q_min_abs)

    n_used = int(np.sum(mask))
    if n_used == 0:
        return 0.0, 0, 0

    # sign disagreement (strict: Q and T have opposite signs)
    disagree = ((y[mask] > 0) & (Q[mask] < 0)) | ((y[mask] < 0) & (Q[mask] > 0))
    n_disagree = int(np.sum(disagree))
    pct = 100.0 * n_disagree / n_used
    return pct, n_disagree, n_used


def main() -> None:
    df = pd.read_csv("labeled_lowelo.csv", usecols=["fen", "T_norm"])
    fens = df["fen"].to_list()
    evals = df["T_norm"].to_list()

    # -------------------------
    # Train / test split
    # -------------------------
    fens_train = fens[:4000]
    evals_train = evals[:4000]

    fens_test = fens[4000:5000]
    evals_test = evals[4000:5000]

    # -------------------------
    # Build design matrices
    # -------------------------
    X_train, y_train = build_Xy(fens_train, evals_train)
    X_test,  y_test  = build_Xy(fens_test,  evals_test)

    # add intercept
    X_train = np.column_stack([np.ones(len(y_train)), X_train])
    X_test  = np.column_stack([np.ones(len(y_test)),  X_test])

    # -------------------------
    # Fit coefficients
    # -------------------------
    c = np.linalg.lstsq(X_train, y_train, rcond=None)[0]

    # -------------------------
    # Evaluate on TEST set
    # -------------------------
    test_err = rmse_from_Xy(X_test, y_test, c)

    # -------------------------
    # Pretty print coefficients
    # -------------------------
    labels = ["Intercept"] + [H.__name__ for H in HEFS]

    print("Learned coefficients:")
    for name, val in zip(labels, c):
        print(f"  {name:>10s} : {val:+.4f}")

    print(f"\nTest RMSE: {test_err:.4f}")

    baseline_zero = np.sqrt(np.mean(np.array(evals_test) ** 2))
    baseline_mean = np.sqrt(np.mean((np.array(evals_test) - np.mean(evals_train)) ** 2))

    print(f"Baseline (0) RMSE   : {baseline_zero:.4f}")
    print(f"Baseline (mean) RMSE: {baseline_mean:.4f}")

    # -------------------------
    # Linfty error
    # -------------------------
    test_rmse, test_linf = errors_from_Xy(X_test, y_test, c)
    print(f"Test Linfty: {test_linf:.4f}")

    # -------------------------
    # Optimized HEFs
    # -------------------------
    best = search_best_subset(
        fens_train, evals_train,
        fens_test,  evals_test,
        HEFS,
        add_intercept=True,
        clip_pred=False,
        max_subset_size=None
    )

    print(f"Best subset RMSE: {best['rmse']:.4f}")
    print("Best subset:", best["names"])

    print("Maximal Evaluation: ", float(np.max(np.abs(X_test @ c))))

    pct, n_bad, n_used = sign_disagreement_rate(X_test, y_test, c, t_min_abs=0.5)
    print(f"Sign disagreements for |T|>0.5: {pct:.2f}% ({n_bad}/{n_used})")


    

if __name__ == "__main__":
    main()
