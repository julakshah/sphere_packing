import numpy as np
import torch
import matplotlib.pyplot as plt
# import matplotlib.patches as patch

DIM = 3
N_POINTS = 12
MAX_TRIES = 20
LOSS_TOL = 1e-8 # tolerance of loss
BATCH = 5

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
    mv = moving.detach().numpy()          # (K, DIM), no [None, :]
    if dim == 2:
        ax.add_artist(plt.Circle((0, 0), 1, fill=False))
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
        ax.scatter(pts[:, 0], pts[:, 1], s=80, c="tab:blue")
        ax.scatter(mv[:, 0], mv[:, 1], s=80, c="tab:red")
    else:
        draw_wire_sphere(ax)
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_zlim(-1.2, 1.2)
        ax.set_box_aspect((1, 1, 1))
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=60, c="tab:blue")
        ax.scatter(mv[:, 0], mv[:, 1], mv[:, 2], s=60, c="tab:red")
    ax.set_title(title)

def batch_loss(Y, P, target, w_gap=1.0, w_overlap=1.0, w_barrier=1.0, eps=0.01):
    """
    Y: (K, DIM) candidates (unit vectors)
    P: (k, DIM) placed points
    target: (K,) index into P of the point each candidate should touch
    """
    K = Y.shape[0]
    idx = torch.arange(K)
    D = Y @ P.T                                    # (K, k) candidate-vs-placed dots

    # touch term: each candidate touches its own target
    err = 0.5 - D[idx, target]
    touch = torch.where(err > 0, w_gap * err**2, w_overlap * err**2).sum()

    # barrier vs every placed point except the candidate's own target
    mask = torch.ones_like(D, dtype=torch.bool)
    mask[idx, target] = False
    barrier = ((torch.relu(D - 0.5) ** 2 / (1 + eps - D)) * mask).sum()

    # candidates must not overlap each other
    C = Y @ Y.T
    i, j = torch.triu_indices(K, K, offset=1)
    cc = C[i, j]                                   # empty when K == 1
    pair = (torch.relu(cc - 0.5) ** 2 / (1 + eps - cc)).sum()

    return touch + w_barrier * (barrier + pair)

def farthest_spawn_batch(placed, K, n_samples=2000):
    dim = placed[0].shape[0]
    cand = torch.randn(n_samples, dim)
    cand = cand / cand.norm(dim=1, keepdim=True)
    anchors = list(placed)
    chosen = []
    for _ in range(K):
        A = torch.stack(anchors)
        max_dot = (cand @ A.T).max(dim=1).values
        pick = cand[max_dot.argmin()]
        chosen.append(pick)
        anchors.append(pick)
    return torch.stack(chosen)                     # (K, DIM)

def accept_candidates(Y, P, target, touch_tol=1e-4, dup_tol=1e-3, overlap_tol=1e-4):
    K = Y.shape[0]
    D = Y @ P.T
    accepted = []
    for n in range(K):
        d = D[n]
        if abs(0.5 - d[target[n]]) > touch_tol:
            print(f"  candidate {n}: not touching its target"); continue
        others = torch.cat([d[:target[n]], d[target[n] + 1:]])
        if (others > 1 - dup_tol).any():
            print(f"  candidate {n}: duplicate of existing point"); continue
        if (others > 0.5 + overlap_tol).any():
            print(f"  candidate {n}: overlaps an existing point"); continue
        if any((Y[n] @ Y[m]) > 0.5 + overlap_tol for m in accepted):
            print(f"  candidate {n}: overlaps another candidate"); continue
        accepted.append(n)
    return accepted

if __name__ == "__main__":
    plot = DIM in (2, 3)
    if plot:
        fig, ax = make_axes(DIM)
        plt.ion()

    first = torch.zeros(DIM); first[0] = 1.0
    placed = [first]
    failures = 0

    while len(placed) < N_POINTS and failures < MAX_TRIES:
        K = min(BATCH, N_POINTS - len(placed))
        P = torch.stack(placed)
        V = farthest_spawn_batch(placed, K).clone().requires_grad_(True)
        target = (V.detach() / V.detach().norm(dim=1, keepdim=True) @ P.T).argmax(dim=1)
        opt = torch.optim.Adam([V], lr=0.05)

        for step in range(500):
            opt.zero_grad()
            Y = V / V.norm(dim=1, keepdim=True)
            loss = batch_loss(Y, P, target)
            loss.backward()
            opt.step()

            if plot and step % 5 == 0:
                draw(ax, placed, Y,
                     f"{len(placed)} placed, batch of {K}, step {step}, loss = {loss.item():.2e}", DIM)
                plt.pause(0.01)

            if loss.item() < LOSS_TOL:
                break

        Y = (V / V.norm(dim=1, keepdim=True)).detach()
        accepted = accept_candidates(Y, P, target)
        for n in accepted:
            placed.append(Y[n])
        print(f"batch of {K}: accepted {len(accepted)}, total {len(placed)}")
        failures = failures + 1 if not accepted else 0   # only count batches that placed nothing

    print(f"placed {len(placed)} points in {DIM}D")
    if plot:
        plt.ioff()
        plt.show()
