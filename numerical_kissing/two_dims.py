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

def sphere_spawn(pull=PULL, center=CENTER):
  # for now just hit the opposite side of the pull sphere
  return -1 * pull

def dxdy_circle(x, y, r=SPHERE_RADIUS):
  # derivative of x^2 + y^2 = r^2
  if x == 0:
    x = -.000001
  elif y == 0:
    y = -.000001

  return -(x-y)

def vang(x, y):
  # x = first vector as np.array
  # y = second vector as np.array
  ang = np.arccos(np.dot(x, y)/(np.linalg.norm(x)*np.linalg.norm(y)))
  dprint(ang)
  return ang

def ang_to_vect(ang):
  # makes an angle into a vector on the unit circle
  vect = torch.stack([torch.cos(ang),torch.sin(ang)])
  return vect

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
        theta = torch.tensor([2 * np.pi * np.random.rand()], requires_grad=True)
        opt = torch.optim.Adam([theta], lr=0.05)

        for step in range(300):
            opt.zero_grad()
            y = ang_to_vect(theta[0])
            dots = torch.stack([p @ y for p in placed])

            touch = (0.5 - dots[-1]) ** 2
            overlap = (torch.relu(dots[:-1] - 0.5) ** 2).sum()
            loss = touch + overlap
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
