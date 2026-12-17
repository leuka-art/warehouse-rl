import numpy as np
import matplotlib.pyplot as plt


class WarehouseEnv:

    A = {0: (0, 1), 1: (0, -1), 2: (1, 0), 3: (-1, 0)}

    def __init__(self, size=5):
        self.size = size
        self.walls = np.zeros((size, size), dtype=bool)
        self.goal = (size - 1, size - 1)

    def reset(self):
        self.robot = (0, 0)
        return self.robot

    def step(self, action):
        dx, dy = self.A[action]
        x, y = self.robot[0] + dx, self.robot[1] + dy
        if 0 <= x < self.size and 0 <= y < self.size and not self.walls[x, y]:
            self.robot = (x, y)
        done = self.robot == self.goal
        reward = 10 if done else -1
        return self.robot, reward, done


size = 5
alpha, gamma = 0.1, 0.95
epsilon, min_eps, decay = 1.0, 0.05, 0.995
env = WarehouseEnv(size)
env.walls = np.array([[0, 0, 0, 1, 0],
                      [1, 0, 1, 0, 0],
                      [1, 0, 1, 0, 1],
                      [0, 0, 0, 0, 0],
                      [0, 1, 0, 1, 0]], dtype=bool)
env.goal = (0, 4)
Q = np.zeros((size, size, 4))
iterations = 5000
for i in range(iterations):
    state, done = env.reset(), False
    while not done:
        if np.random.rand() < epsilon:
            action = np.random.randint(0, 4)
        else:
            action = np.argmax(Q[state])
        next_state, reward, done = env.step(action)
        target = reward if done else reward + gamma * np.max(Q[next_state])
        Q[state][action] += alpha * (target - Q[state][action])
        state = next_state
    epsilon = max(epsilon * decay, min_eps)

state, done = env.reset(), False
states = [state]
while not done:
    action = np.argmax(Q[state])
    state, reward, done = env.step(action)
    states.append(state)
rows, cols = [i[0] for i in states], [i[1] for i in states]
print(states)
plt.plot(cols, rows)
plt.gca().invert_yaxis()

plt.imshow(np.max(Q, axis=2), cmap='viridis')
plt.show()
