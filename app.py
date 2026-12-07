import tkinter as tk
from tkinter import ttk

import torch

from model import LABELS, WEIGHTS, classifier, rasterize

WIN_LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
             (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


class Game:
    def __init__(self, root, model):
        self.model = model
        root.title("Draw Tic-Tac-Toe")
        root.configure(background="#f0f3f9")
        frame = ttk.Frame(root, padding=24)
        frame.pack()
        ttk.Label(frame, text="Draw Tic-Tac-Toe", font=("Segoe UI", 22, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 12)
        )
        self.status = tk.StringVar()
        ttk.Label(frame, textvariable=self.status).grid(row=1, column=0, columnspan=2, sticky="w")
        board = ttk.Frame(frame)
        board.grid(row=2, column=0, sticky="n", padx=(0, 24), pady=12)
        self.cells = []
        for index in range(9):
            cell = tk.Button(board, width=4, height=2, font=("Segoe UI", 18, "bold"),
                             command=lambda index=index: self.select(index))
            cell.grid(row=index // 3, column=index % 3, padx=3, pady=3)
            self.cells.append(cell)

        drawing = ttk.Frame(frame)
        drawing.grid(row=2, column=1, sticky="n", pady=12)
        self.canvas = tk.Canvas(drawing, width=216, height=216, background="white",
                                highlightbackground="#9ba8bd", highlightthickness=1)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.extend_stroke)
        self.result = tk.StringVar()
        ttk.Label(drawing, textvariable=self.result, wraplength=220).pack(anchor="w", pady=8)
        actions = ttk.Frame(drawing)
        actions.pack(fill="x")
        ttk.Button(actions, text="Predict", command=self.predict).pack(side="left")
        ttk.Button(actions, text="Clear", command=self.clear).pack(side="right")
        confirm = ttk.Frame(drawing)
        confirm.pack(fill="x", pady=(8, 0))
        self.confirm_buttons = {}
        for mark in LABELS:
            button = ttk.Button(confirm, text=f"Confirm {mark}", command=lambda mark=mark: self.confirm(mark))
            button.pack(side="left", expand=True, fill="x")
            self.confirm_buttons[mark] = button
        ttk.Button(frame, text="New game", command=self.reset).grid(row=3, column=0, sticky="w")
        self.reset()

    def reset(self):
        self.board = [""] * 9
        self.selected = None
        self.turn = "X"
        self.finished = False
        self.clear()
        self.refresh()

    def refresh(self):
        for index, cell in enumerate(self.cells):
            cell.configure(text=self.board[index] or " ", bg="#dce7ff" if index == self.selected else "white")
        if not self.finished:
            action = "Select an empty square." if self.selected is None else f"Draw {self.turn} in the pad."
            self.status.set(f"{self.turn}'s turn. {action}")

    def select(self, index):
        if self.finished or self.board[index] or self.selected == index:
            return
        self.selected = index
        self.clear()
        self.refresh()

    def clear(self):
        self.strokes = []
        self.canvas.delete("all")
        self.invalidate_prediction()

    def invalidate_prediction(self):
        self.prediction = None
        self.result.set("Choose a square, draw, then predict.")
        for button in self.confirm_buttons.values():
            button.state(["disabled"])

    def start_stroke(self, event):
        if self.selected is None or self.finished:
            return
        self.strokes.append([(event.x, event.y)])
        self.invalidate_prediction()

    def extend_stroke(self, event):
        if not self.strokes:
            return
        point = (event.x, event.y)
        self.canvas.create_line(*self.strokes[-1][-1], *point, width=6, fill="#20375e",
                                capstyle="round")
        self.strokes[-1].append(point)

    def predict(self):
        if self.selected is None or not any(len(stroke) > 1 for stroke in self.strokes):
            self.result.set("Select a square and draw an X or O first.")
            return
        with torch.no_grad():
            scores = self.model(rasterize(self.strokes).unsqueeze(0)).softmax(dim=1)[0]
        self.prediction = LABELS[scores.argmax().item()]
        self.result.set(f"Predicted {self.prediction} ({scores.max():.0%} score). Confirm or correct it.")
        for button in self.confirm_buttons.values():
            button.state(["!disabled"])

    def confirm(self, mark):
        if self.prediction is None or self.selected is None or self.finished:
            return
        if mark != self.turn:
            self.result.set(f"It's {self.turn}'s turn. Confirm {self.turn} or redraw.")
            return
        self.board[self.selected] = mark
        self.selected = None
        self.clear()
        if any(all(self.board[index] == mark for index in line) for line in WIN_LINES):
            self.finished = True
            self.status.set(f"{mark} wins!")
        elif all(self.board):
            self.finished = True
            self.status.set("Draw!")
        else:
            self.turn = "O" if mark == "X" else "X"
        self.refresh()


def main():
    if not WEIGHTS.exists():
        raise SystemExit("Run python model.py to train the classifier first.")
    torch.set_num_threads(1)
    model = classifier()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    root = tk.Tk()
    Game(root, model.eval())
    root.mainloop()


if __name__ == "__main__":
    main()
