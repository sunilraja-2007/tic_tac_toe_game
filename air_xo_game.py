import cv2
import numpy as np
import mediapipe as mp
import time

# ── MediaPipe ──────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw  = mp.solutions.drawing_utils

# ── Game state ─────────────────────────────────────────────────────────────────
board          = [[''] * 3 for _ in range(3)]
current_player = 'X'
game_over      = False
winner         = None
win_cells      = []

# ── Dwell (hover-to-place) config ──────────────────────────────────────────────
DWELL_TIME  = 1.5          # seconds to hold finger in a cell
dwell_cell  = None
dwell_start = None

# ── Colours ────────────────────────────────────────────────────────────────────
COL_GRID    = (220, 220, 220)
COL_X       = (60,  80,  255)   # red-ish (BGR)
COL_O       = (255, 140,  30)   # orange-ish
COL_HOVER   = (0,   255, 255)
COL_WIN     = (50,  230,  50)
COL_CURSOR  = (0,   255,   0)
COL_TEXT    = (255, 255, 255)
COL_SUBTEXT = (160, 160, 160)

# ──────────────────────────────────────────────────────────────────────────────
def grid_params(w, h):
    """Return (grid_x, grid_y, cell_size) for a centred 3×3 grid."""
    cell_size = min(w, h) // 5
    gw        = 3 * cell_size
    gh        = 3 * cell_size
    gx        = (w - gw) // 2
    gy        = (h - gh) // 2
    return gx, gy, cell_size


def get_cell(fx, fy, gx, gy, cs):
    """Return (row, col) for finger position, or (None, None) if outside grid."""
    if not (gx <= fx <= gx + 3 * cs and gy <= fy <= gy + 3 * cs):
        return None, None
    col = (fx - gx) // cs
    row = (fy - gy) // cs
    if 0 <= row < 3 and 0 <= col < 3:
        return int(row), int(col)
    return None, None


def check_winner(b):
    """Return (winner_str, win_cells_list) or (None, [])."""
    lines = [
        [(r, c) for c in range(3)] for r in range(3)          # rows
    ] + [
        [(r, c) for r in range(3)] for c in range(3)          # cols
    ] + [
        [(0,0),(1,1),(2,2)], [(0,2),(1,1),(2,0)]               # diagonals
    ]
    for line in lines:
        vals = [b[r][c] for r, c in line]
        if vals[0] != '' and vals[0] == vals[1] == vals[2]:
            return vals[0], line
    if all(b[r][c] != '' for r in range(3) for c in range(3)):
        return 'Draw', []
    return None, []


def draw_grid(img, gx, gy, cs):
    for i in range(1, 3):
        cv2.line(img, (gx + i * cs, gy),           (gx + i * cs, gy + 3 * cs), COL_GRID, 2)
        cv2.line(img, (gx,           gy + i * cs), (gx + 3 * cs, gy + i * cs), COL_GRID, 2)
    # outer border
    cv2.rectangle(img, (gx, gy), (gx + 3 * cs, gy + 3 * cs), COL_GRID, 2)


def draw_marks(img, b, gx, gy, cs, highlight_cells=None):
    for r in range(3):
        for c in range(3):
            cx = gx + c * cs + cs // 2
            cy = gy + r * cs + cs // 2
            off = cs // 3

            mark  = b[r][c]
            color = COL_WIN if (highlight_cells and (r, c) in highlight_cells) else (COL_X if mark == 'X' else COL_O)
            thick = 5 if (highlight_cells and (r, c) in highlight_cells) else 3

            if mark == 'X':
                cv2.line(img, (cx - off, cy - off), (cx + off, cy + off), color, thick)
                cv2.line(img, (cx + off, cy - off), (cx - off, cy + off), color, thick)
            elif mark == 'O':
                cv2.circle(img, (cx, cy), off, color, thick)


def draw_hover(img, row, col, gx, gy, cs):
    x1, y1 = gx + col * cs + 4, gy + row * cs + 4
    x2, y2 = x1 + cs - 8,       y1 + cs - 8
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), COL_HOVER, -1)
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), COL_HOVER, 2)


def draw_dwell_arc(img, row, col, gx, gy, cs, elapsed):
    cx    = gx + col * cs + cs // 2
    cy    = gy + row * cs + cs // 2
    r_arc = cs // 3 + 10
    angle = int(360 * min(elapsed / DWELL_TIME, 1.0))
    cv2.ellipse(img, (cx, cy), (r_arc, r_arc), -90, 0, angle, COL_HOVER, 4)


def draw_ui(img, w, h, gx, gy, cs):
    # Turn indicator / result banner
    if game_over:
        txt = "Draw! " if winner == 'Draw' else f"Player {winner} Wins!  "
        txt += "Press R to restart"
        col = COL_WIN
    else:
        sym   = current_player
        color = COL_X if sym == 'X' else COL_O
        txt   = f"Player {sym}'s Turn"
        col   = color

    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    tx = (w - tw) // 2
    ty = gy - 20
    cv2.putText(img, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2, cv2.LINE_AA)

    # Subtitle
    sub = "Hold finger in a cell to place mark   |   ESC = quit   |   R = restart"
    (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(img, sub, ((w - sw) // 2, gy + 3 * cs + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_SUBTEXT, 1, cv2.LINE_AA)


def reset_game():
    global board, current_player, game_over, winner, win_cells, dwell_cell, dwell_start
    board          = [[''] * 3 for _ in range(3)]
    current_player = 'X'
    game_over      = False
    winner         = None
    win_cells      = []
    dwell_cell     = None
    dwell_start    = None


# ── Main loop ──────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)

while True:
    ok, img = cap.read()
    if not ok:
        break
    img = cv2.flip(img, 1)
    h, w = img.shape[:2]

    gx, gy, cs = grid_params(w, h)

    # ── Hand detection ─────────────────────────────────────────────────────────
    rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    finger_x, finger_y = -1, -1

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0]           # use first hand only
        finger_x = int(lm.landmark[8].x * w)
        finger_y = int(lm.landmark[8].y * h)
        cv2.circle(img, (finger_x, finger_y), 10, COL_CURSOR, -1)
        cv2.circle(img, (finger_x, finger_y), 13, COL_CURSOR,  2)
        mp_draw.draw_landmarks(img, lm, mp_hands.HAND_CONNECTIONS)

    # ── Grid & marks ──────────────────────────────────────────────────────────
    draw_grid(img, gx, gy, cs)
    draw_marks(img, board, gx, gy, cs, win_cells if game_over else None)

    # ── Hover + dwell logic ───────────────────────────────────────────────────
    if finger_x != -1 and not game_over:
        row, col = get_cell(finger_x, finger_y, gx, gy, cs)

        if row is not None and board[row][col] == '':
            draw_hover(img, row, col, gx, gy, cs)

            if dwell_cell == (row, col):
                elapsed = time.time() - dwell_start
                draw_dwell_arc(img, row, col, gx, gy, cs, elapsed)

                if elapsed >= DWELL_TIME:
                    board[row][col] = current_player
                    current_player  = 'O' if current_player == 'X' else 'X'
                    dwell_cell      = None
                    dwell_start     = None
                    w_res, w_cells  = check_winner(board)
                    if w_res:
                        winner    = w_res
                        win_cells = w_cells
                        game_over = True
            else:
                dwell_cell  = (row, col)
                dwell_start = time.time()
        else:
            dwell_cell  = None
            dwell_start = None
    elif game_over or finger_x == -1:
        dwell_cell  = None
        dwell_start = None

    # ── UI overlay ────────────────────────────────────────────────────────────
    draw_ui(img, w, h, gx, gy, cs)

    cv2.imshow("Air XO Game", img)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('r'):
        reset_game()
    elif key == 27:          # ESC
        break

cap.release()
cv2.destroyAllWindows()
