import numpy as np
import torch
import matplotlib.pyplot as plt
# import matplotlib.patches as patch

DIM = 3
N_POINTS = 12
MAX_TRIES = 20
LOSS_TOL = 1e-8 # tolerance of loss
BATCH = 4

DEBUG = True

def dprint(msg):
  # debug print
  if DEBUG:
    print(msg)

def to_unit(v):
    return v / v.norm()


def placement_loss(dots, w_gap=1.0, w_overlap=1.0, w_barrier=1.0, eps=0.01):
    # dots[-1] is the point we want to touch; dots[:-1] are points we must not overlap
    err = 0.5 - dots[-1]
    touch = torch.where(err > 0, w_gap * err**2, w_overlap * err**2)
    barrier = (torch.relu(dots[:-1] - 0.5) ** 2 / (1 + eps - dots[:-1])).sum()
    return touch + w_barrier * barrier

def farthest_spawn(placed, n_samples=2000):
    """Random unit vector whose nearest placed point is as far away as possible."""
    cand = torch.randn(n_samples, placed[0].shape[0])
    cand = cand / cand.norm(dim=1, keepdim=True)
    P = torch.stack(placed)                        # (k, DIM)
    max_dot = (cand @ P.T).max(dim=1).values       # closeness to nearest placed point
    return cand[max_dot.argmin()]

def nearest_last(placed, y0):
    """Reorder so the placed point nearest to y0 is last (it becomes the touch target)."""
    P = torch.stack(placed)
    j = (P @ y0).argmax().item()
    return torch.stack([p for i, p in enumerate(placed) if i != j] + [placed[j]])

def is_valid(y, P, loss_val, dup_tol=1e-3, overlap_tol=1e-4):
    """P: (k, DIM) ordered with the touch target last."""
    if loss_val > LOSS_TOL:
        return False, "did not converge"
    dots = P @ y
    if (dots > 1 - dup_tol).any():
        return False, "duplicate of existing point"
    if (dots[:-1] > 0.5 + overlap_tol).any():
        return False, "overlaps an earlier point"
    return True, "ok"

def make_axes(dim):
    if dim == 2:
        fig, ax = plt.subplots()
        ax.set_aspect(1)
    else:
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
    return fig, ax

def draw_wire_sphere(ax, n=24):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n // 2)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xs, ys, zs, color="gray", alpha=0.25, linewidth=0.5)

def draw(ax, placed, moving, title, dim):
    ax.cla()
    pts = torch.stack(placed).numpy()
    mv = moving.detach().numpy()[None, :]
    if dim == 2:
        ax.add_artist(plt.Circle((0, 0), 1, fill=False))
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
        ax.scatter(pts[:, 0], pts[:, 1], s=80, c="tab:blue")
        ax.scatter(mv[:, 0], mv[:, 1], s=80, c="tab:red")
    else:
        draw_wire_sphere
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_zlim(-1.2, 1.2)
        ax.set_box_aspect((1, 1, 1))
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=60, c="tab:blue")
        ax.scatter(mv[:, 0], mv[:, 1], mv[:, 2], s=60, c="tab:red")
    ax.set_title(title)

if __name__ == "__main__":
    plot = DIM in (2, 3)
    if plot:
        fig, ax = make_axes(DIM)
        plt.ion()

    first = torch.zeros(DIM)
    first[0] = 1.0
    placed = [first]

    for n in range(N_POINTS - 1):
        for attempt in range(MAX_TRIES):
            v = farthest_spawn(placed).clone().requires_grad_(True)
            P = nearest_last(placed, to_unit(v.detach()))   # touch target = nearest neighbor
            opt = torch.optim.Adam([v], lr=0.05)

            for step in range(500):
                opt.zero_grad()
                y = to_unit(v)
                dots = P @ y
                loss = placement_loss(dots)
                loss.backward()
                opt.step()

                if plot and step % 5 == 0:
                    draw(ax, placed, y,
                         f"point {n + 2}, try {attempt + 1}, step {step}, loss = {loss.item():.2e}", DIM)
                    plt.pause(0.01)

                if loss.item() < LOSS_TOL:
                    break

            y_final = to_unit(v).detach()
            ok, reason = is_valid(y_final, P, loss.item())
            if ok:
                placed.append(y_final)
                print(f"point {n + 2} placed (try {attempt + 1})")
                break
            print(f"point {n + 2}, try {attempt + 1} rejected: {reason}")
        else:
            print(f"point {n + 2}: no valid placement after {MAX_TRIES} tries, stopping")
            break

    print(f"placed {len(placed)} points in {DIM}D")
    if plot:
        plt.ioff()
        plt.show()
