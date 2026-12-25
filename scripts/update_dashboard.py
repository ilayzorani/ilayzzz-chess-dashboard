import datetime as dt
import io
import json
import math
import os
import re
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

import chess
import chess.pgn
import numpy as np

USERNAME = "ilayZzz"
USER_LOWER = USERNAME.lower()
FORMATS = {"rapid", "blitz", "bullet"}
DEPTH = 12
EVAL_CAP = 1000
MAX_NEW_GAMES_PER_RUN = 150

REPO_ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = REPO_ROOT / "docs" / "dashboard_data.json"
STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")

HEADERS = {"User-Agent": f"GitHubActionsAnalytics/1.0 ({USERNAME})"}

def fetch_json(url: str) -> dict:
    req = Request(url, headers=HEADERS)
    with urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))

def classify_outcome(res_code: str) -> str:
    if res_code == "win":
        return "win"
    if res_code in {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}:
        return "draw"
    return "loss"

def get_opening_family(pgn_text: str) -> str:
    m = re.search(r'\[ECOUrl "https://www\.chess\.com/openings/([^"]+)"\]', pgn_text or "")
    if m:
        raw = m.group(1).split("?")[0].replace("-", " ")
        raw = re.split(r"\s+\d+\.", raw)[0].strip()
        for kw in (
            "Caro Kann Defense", "French Defense", "Sicilian Defense",
            "Giuoco Piano Game", "Italian Game", "Ruy Lopez Opening",
            "Queens Gambit", "Kings Indian", "Scandinavian Defense",
            "Alekhines Defense", "Pirc Defense", "Birds Opening",
            "London System", "Reti Opening", "English Opening",
            "Slav Defense", "Benoni Defense", "Nimzo Indian",
            "Philidor Defense", "Petrov", "Modern Defense",
        ):
            if kw.lower() in raw.lower():
                return kw
        return " ".join(raw.split()[:3])
    eco = re.search(r'\[ECO "([^"]+)"\]', pgn_text or "")
    return f"ECO {eco.group(1)}" if eco else "Unknown"

def acpl_to_accuracy(cp_loss: float) -> float:
    return float(np.clip(103.1668 * math.exp(-0.004 * cp_loss) - 3.1669, 0.0, 100.0))

class UciEngine:
    def __init__(self, path: str):
        self.proc = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        self._send("uci")
        self._wait("uciok")
        self._send("isready")
        self._wait("readyok")

    def _send(self, cmd: str):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _wait(self, token: str):
        for line in self.proc.stdout:
            if line.strip() == token:
                break

    def eval_fen(self, fen: str, my_color: chess.Color, depth: int = DEPTH) -> int:
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        last_cp = 0
        for line in self.proc.stdout:
            s = line.strip()
            if " score cp " in s:
                val = int(s.split(" score cp ")[1].split()[0])
                turn = chess.WHITE if " w " in fen else chess.BLACK
                cp_white = val if turn == chess.WHITE else -val
                last_cp = cp_white if my_color == chess.WHITE else -cp_white
            elif " score mate " in s:
                mate_in = int(s.split(" score mate ")[1].split()[0])
                turn = chess.WHITE if " w " in fen else chess.BLACK
                cp_white = EVAL_CAP if (mate_in > 0 and turn == chess.WHITE) or (mate_in < 0 and turn == chess.BLACK) else -EVAL_CAP
                last_cp = cp_white if my_color == chess.WHITE else -cp_white
            elif s.startswith("bestmove"):
                break
        return int(np.clip(last_cp, -EVAL_CAP, EVAL_CAP))

    def close(self):
        try:
            self._send("quit")
            self.proc.terminate()
        except Exception:
            pass

def analyze_pgn(engine: UciEngine, pgn_text: str, my_color: chess.Color) -> dict | None:
    if not pgn_text:
        return None
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return None
    board = game.board()
    prev_cp = engine.eval_fen(board.fen(), my_color)
    cp_losses, op_losses, late_losses = [], [], []
    move_num = 1
    for mv in game.mainline_moves():
        turn = board.turn
        board.push(mv)
        curr_cp = engine.eval_fen(board.fen(), my_color)
        if turn == my_color:
            loss = max(0, prev_cp - curr_cp)
            cp_losses.append(loss)
            (op_losses if move_num <= 12 else late_losses).append(loss)
        if turn == chess.BLACK:
            move_num += 1
        prev_cp = curr_cp
    if not cp_losses:
        return None
    arr = np.array(cp_losses, dtype=float)
    return {
        "acpl": round(float(arr.mean()), 1),
        "accuracy_pct": round(float(np.mean([acpl_to_accuracy(x) for x in arr])), 1),
        "blunder_pct": round(float(np.mean(arr >= 200) * 100.0), 1),
        "opening_acpl": round(float(np.mean(op_losses)), 1) if op_losses else "",
        "later_acpl": round(float(np.mean(late_losses)), 1) if late_losses else "",
    }

def main():
    existing = json.loads(JSON_PATH.read_text(encoding="utf-8")) if JSON_PATH.exists() else []
    seen_urls = {r.get("url") for r in existing if r.get("url")}

    archives = fetch_json(f"https://api.chess.com/pub/player/{USER_LOWER}/games/archives").get("archives", [])
    candidates = []
    for arch_url in reversed(archives[-3:]):
        games = fetch_json(arch_url).get("games", [])
        for g in games:
            fmt = g.get("time_class")
            url = g.get("url")
            if fmt in FORMATS and url and url not in seen_urls:
                candidates.append(g)

    candidates.sort(key=lambda x: x.get("end_time", 0))
    candidates = candidates[:MAX_NEW_GAMES_PER_RUN]
    print(f"Found {len(candidates)} new games to analyze.")
    if not candidates:
        return

    engine = UciEngine(STOCKFISH_PATH) if Path(STOCKFISH_PATH).exists() else None
    added = 0
    try:
        for g in candidates:
            white = g.get("white", {})
            black = g.get("black", {})
            is_white = white.get("username", "").lower() == USER_LOWER
            me = white if is_white else black
            opp = black if is_white else white
            my_color = chess.WHITE if is_white else chess.BLACK
            outcome = classify_outcome(me.get("result", ""))
            score = {"win": 1.0, "draw": 0.5, "loss": 0.0}[outcome]
            pgn = g.get("pgn", "")

            row = {
                "format": g.get("time_class"),
                "month": dt.datetime.fromtimestamp(g.get("end_time", 0), tz=dt.timezone.utc).strftime("%Y-%m"),
                "my_color": "white" if is_white else "black",
                "outcome": outcome,
                "my_result_detail": me.get("result", ""),
                "my_rating": me.get("rating", ""),
                "opp_rating": opp.get("rating", ""),
                "moves_count": len(pgn.split(" ")) // 2 if pgn else "",
                "score": score,
                "opening_family": get_opening_family(pgn),
                "acpl": "", "accuracy_pct": "", "blunder_pct": "",
                "opening_acpl": "", "later_acpl": "",
                "url": g.get("url", ""),
            }
            if engine:
                stats = analyze_pgn(engine, pgn, my_color)
                if stats:
                    row.update(stats)
            existing.append(row)
            added += 1
    finally:
        if engine:
            engine.close()

    JSON_PATH.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
    print(f"Appended {added} games -> {JSON_PATH}")

if __name__ == "__main__":
    main()
