import numpy as np
import torch
import matplotlib.pyplot as plt
# import matplotlib.patches as patch

SPHERE_RADIUS = 1
CENTER = np.array([0, 0])
PULL = np.array([SPHERE_RADIUS * 2, 0])

DEBUG = True

def dprint(msg):
  # debug print
  if DEBUG:
    print(msg)

def ang_to_vect(ang):
  # makes an angle into a vector on the unit circle
  vect = torch.stack([torch.cos(ang),torch.sin(ang)])
  return vect

def check_overlap():
  pass

def placement_loss(dots, w_gap=1.0, w_overlap=1.0, w_barrier=1.0, eps=0.01):
    """
    dots: tensor of <p_i, y> for every placed point; dots[-1] is the last point.
    dot = 0.5 -> touching (ideal), dot > 0.5 -> overlapping, dot < 0.5 -> gap.
    """
    err = 0.5 - dots[-1]
    touch = torch.where(err > 0, w_gap * err**2, w_overlap * err**2)
    barrier = (torch.relu(dots - 0.5) ** 2 / (1 + eps - dots)).sum()

    return touch + w_barrier * barrier

def largest_gap_spawn(placed, jitter=0.1):
    """Return a starting angle in the middle of the largest empty arc."""
    angles = np.sort([np.arctan2(p[1].item(), p[0].item()) % (2 * np.pi) for p in placed])
    gaps = np.diff(np.append(angles, angles[0] + 2 * np.pi))
    i = np.argmax(gaps)
    mid = angles[i] + gaps[i] / 2
    mid += jitter * gaps[i] * (np.random.rand() - 0.5)   # small random offset
    return mid % (2 * np.pi)

if __name__ == "__main__":
    fig, ax = plt.subplots()
    ax.add_artist(plt.Circle((0, 0), 1, fill=False))
    ax.set_aspect(1)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)

    fixed_pts = ax.scatter([], [], s=80, c="tab:blue")
    moving_pt = ax.scatter([], [], s=80, c="tab:red")
    title = ax.set_title("")
    plt.ion()

    placed = [ang_to_vect(torch.tensor(0.0))]

    for n in range(5):
        #theta = torch.tensor([2 * np.pi * np.random.rand()], requires_grad=True)
        theta = torch.tensor([largest_gap_spawn(placed)], dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=0.05)

        for step in range(300):
            opt.zero_grad()
            y = ang_to_vect(theta[0])
            dots = torch.stack([p @ y for p in placed])

            dots = torch.stack([p @ y for p in placed])
            loss = placement_loss(dots)
            loss.backward()
            opt.step()

            fixed_pts.set_offsets(np.array([p.numpy() for p in placed]))
            moving_pt.set_offsets(y.detach().numpy()[None, :])
            title.set_text(f"sphere {n + 2}, step {step}, loss = {loss.item():.2e}")
            plt.pause(0.02)

            if loss.item() < 1e-10:
                break

        placed.append(ang_to_vect(theta[0]).detach())

    plt.ioff()
    plt.show()
