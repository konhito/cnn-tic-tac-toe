# Draw-to-Play CNN Tic-Tac-Toe

A local two-player game. Select an empty square, draw an X or O in the pad, and click **Predict**. Choose the correct mark to confirm the move. The board changes only after confirmation, and each turn accepts its assigned mark.

```powershell
python -m pip install torch
python app.py
```

The PyTorch CNN sees a centered 28×28 image. Two convolution layers learn to distinguish crossing strokes from loops. Training and evaluation use independently generated synthetic drawings. The displayed score comes from softmax, and accuracy on real handwriting has yet to be measured.

Run `python model.py` to retrain the included weights.

## Screenshot

![The app predicting X from a hand-drawn mark](handwritten-x.png)

![Windows app predicting O from a mouse drawing](screenshot.png)
