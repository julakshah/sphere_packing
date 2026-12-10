import numpy as np
import matplotlib.pyplot as plt
# import matplotlib.patches as patch

SPHERE_RADIUS = .5
CENTER = np.array([0, 0])
PULL = np.array([SPHERE_RADIUS * 2, 0])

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



if __name__ == "__main__":
  for i in range(30):



  fig, axes = plt.subplots()
  Circle = plt.Circle((0, 0), .2)
  axes.set_aspect( 1 )
  axes.add_artist( Circle )
  plt.title( 'Colored Circle' )
  plt.show()





