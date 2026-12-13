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
  ax.add_artist(plt.Circle((0, 0), 1, fill=False))  # unit circle outline
  ax.set_aspect(1)
  ax.set_xlim(-1.2, 1.2)
  ax.set_ylim(-1.2, 1.2)

  # create the points once, then just move them
  points = ax.scatter([1, -1], [0, 0], s=80, c=["tab:blue", "tab:red"])
  title = ax.set_title("")

  theta = torch.tensor([0.0, 2.5], requires_grad=True)
  opt = torch.optim.Adam([theta], lr=0.05)

  plt.ion()  # interactive mode: don't block on draw
  for i in range(100):
      opt.zero_grad()
      x = ang_to_vect(theta[0])
      y = ang_to_vect(theta[1])
      dot = x @ y
      loss = (0.5 - dot) ** 2
      loss.backward()
      opt.step()

      # update plot (detach so matplotlib gets plain numbers, not graph tensors)
      pos = [x.detach().numpy(), y.detach().numpy()]
      points.set_offsets(pos)
      title.set_text(f"step {i}   <x,y> = {dot.item():.4f}")
      plt.pause(0.05)  # redraws the figure and sleeps 50 ms

  plt.ioff()
  plt.show()  # keeps the final frame open
