import math
from pathlib import Path
from random import Random

import torch
from torch import nn

LABELS = ("X", "O")
WEIGHTS = Path(__file__).with_name("weights.pt")
GRID = torch.stack(torch.meshgrid(torch.arange(28), torch.arange(28), indexing="xy"), dim=-1)


def rasterize(strokes, width=1.2):
    points = torch.tensor([point for stroke in strokes for point in stroke], dtype=torch.float32)
    low = points.amin(dim=0)
    high = points.amax(dim=0)
    scale = 21 / (high - low).max().clamp_min(1)
    segments = [(a, b) for stroke in strokes for a, b in zip(stroke, stroke[1:])]
    if not segments:
        return torch.zeros(1, 28, 28)

    lines = (torch.tensor(segments) - (high + low) / 2) * scale + 13.5
    start, end = lines[:, 0], lines[:, 1]
    vector = end - start
    relative = GRID.unsqueeze(2) - start
    fraction = (relative * vector).sum(dim=-1) / vector.square().sum(dim=-1).clamp_min(0.01)
    distance = (relative - fraction.clamp(0, 1).unsqueeze(-1) * vector).square().sum(dim=-1)
    return (width + 0.5 - distance.amin(dim=-1).sqrt()).clamp(0, 1).unsqueeze(0)


def example(label, rng):
    angle = rng.uniform(-0.45, 0.45)
    cosine, sine = math.cos(angle), math.sin(angle)
    stretch = rng.uniform(0.65, 1.35)

    def distort(x, y):
        x = x * stretch + rng.uniform(-0.055, 0.055)
        y += rng.uniform(-0.055, 0.055)
        return x * cosine - y * sine, x * sine + y * cosine

    if label == 0:
        strokes = [
            [distort(t / 6, direction * t / 6 + offset) for t in range(-6, 7)]
            for direction, offset in [(1, rng.uniform(-0.25, 0.25)), (-1, rng.uniform(-0.25, 0.25))]
        ]
    else:
        start = rng.uniform(0, 2 * math.pi)
        arc = rng.uniform(5.3, 6.5)
        angles = [start + arc * step / 32 for step in range(33)]
        strokes = [[distort(math.cos(t), math.sin(t)) for t in angles]]
    return rasterize(strokes, rng.uniform(0.8, 1.7))


def dataset(size, seed):
    rng = Random(seed)
    labels = torch.arange(size) % 2
    images = torch.stack([example(index % 2, rng) for index in range(size)])
    return images, labels


def classifier():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 7 * 7, 2),
    )


def train():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    inputs, labels = dataset(720, 42)
    test_inputs, test_labels = dataset(160, 43)
    model = classifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(6):
        for batch in torch.randperm(len(inputs)).split(48):
            loss = nn.functional.cross_entropy(model(inputs[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        correct = (model(test_inputs).argmax(dim=1) == test_labels).sum().item()
    torch.save(model.state_dict(), WEIGHTS)
    print(f"Held-out synthetic drawings: {correct}/{len(test_labels)} correct")


if __name__ == "__main__":
    train()
