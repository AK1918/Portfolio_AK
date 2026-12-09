# import matplotlib.pyplot as plt
# import numpy as np
# def f(x):
#     return x**2-8*x+20
# def df(x):
#     return 2*x-8
# def d2f(x):
#     return 2

# x=10
# pts=[x]
# for i in range(1,10):
#     if d2f(x)==0:
#         break
#     x_new=x-(df(x)/d2f(x))
#     pts.append(x_new)
#     x=x_new

# for i in range(len(pts)):
#     print(i ," ", pts[i])

# vals = np.linspace(-2, 12, 100)
# plt.plot(vals, f(vals), label="f(x)")

# plt.scatter(pts, [f(p) for p in pts], color="red", label="Newton Steps")
# plt.grid(True)
# plt.show()

import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return x**2 - 8*x +20
def df(x):
    return 2*x - 8
def d2f(x):
    return 2

x=10
pts=[x]
for i in range(1,10):
    if d2f(x)==0:
        print("Second Derivative cannot be 0.")
        break
    x_new=x-(df(x)/d2f(x))
    pts.append(x_new)
    x=x_new

for i in range(len(pts)):
    print(i," ",pts[i])

plt.scatter(pts, [f(p) for p in pts], color="red", label="Newton Steps")
plt.grid(True)
plt.show()