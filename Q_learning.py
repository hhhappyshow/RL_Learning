import numpy as np
import matplotlib.pyplot as plt

class env:
    def __init__(self):
        # define the map
        self.width=48
        self.height=27
        self.map=np.zeros((self.height,self.width))
        # define the area of A
        self.map[0:10,34:48] = 1
        # define the area of B
        self.map[15:28,0:14] = 2
        # define the area of C
        self.map[22:28,15:33] = 3
        # define the area of D
        self.map[15:21,15:33] = 4
        # define the area of E
        self.map[10:28,34:48] = 5
        # define the area of F
        self.map[0:14,0:33] = 6
        # define the area of barrier
        self.map[0:10,33] = 7
        self.map[14,5:33] = 7
        self.map[18:24,14] = 7   
        self.map[21,20:33] = 7
        self.map[19:28,33] = 7
        # define the area of goal
        self.map[1:5,25:30] = 8
        
        self.action_space = ['left', 'right', 'up', 'down', 'stay']
        
        self.s_start = [14,3]       # start position
        self.s = self.s_start.copy()  # 初始化 self.s
        
        #define the reward
        self.reward = np.zeros((self.height, self.width))
        self.reward[1:5,25:30] = 100
        self.reward[0:10,33] = -1
        self.reward[14,5:33] = -1
        self.reward[18:24,14] = -1   
        self.reward[21,20:33] = -1
        self.reward[19:28,33] = -1


        # print(self.map)

    def step(self, s, a):
        if a == 'left' and s[1] > 0:
            self.s = [s[0], s[1] - 1]    
            if self.map[self.s[0], self.s[1]] == 7:
                return [self.s[0], self.s[1] + 1], self.reward[self.s[0], self.s[1]]
        elif a == 'left' and s[1] == 0:
            self.s = s
            return self.s, -1
        elif a == 'right' and s[1] < self.width - 1:
            self.s = [s[0], s[1] + 1]
            if self.map[self.s[0], self.s[1]] == 7:
                return [self.s[0], self.s[1] - 1], self.reward[self.s[0], self.s[1]]
        elif a == 'right' and s[1] == self.width - 1:
            self.s = s
            return self.s, -1
        elif a == 'up' and s[0] > 0:
            self.s = [s[0] - 1, s[1]]
            if self.map[self.s[0], self.s[1]] == 7:
                return [self.s[0] + 1, self.s[1]], self.reward[self.s[0], self.s[1]]
        elif a == 'up' and s[0] == 0:
            self.s = s
            return self.s, -1
        elif a == 'down' and s[0] < self.height - 1:
            self.s = [s[0] + 1, s[1]]
            if self.map[self.s[0], self.s[1]] == 7:
                return [self.s[0] - 1, self.s[1]], self.reward[self.s[0], self.s[1]]
        elif a == 'down' and s[0] == self.height - 1:
            self.s = s
            return self.s, -1
        elif a == 'stay':
            self.s = s
        return self.s, self.reward[s[0], s[1]]

    def reset(self):
        return self.s_start

    def render(self, s):
        if hasattr(self, 's'):
            self.s = s
        
        display_map = self.map.copy()
        display_map[self.s[0], self.s[1]] = 10
        plt.clf()
        plt.imshow(display_map)
        plt.draw()
        plt.pause(1)  # 可调整暂停时间

class Q_learning:
    def __init__(self, env):
        self.env = env
        self.Q = np.zeros((env.height, env.width, len(env.action_space)))
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.1
        self.episodes = 5000
        self.max_steps = 1000
        self.s_start = env.s_start
        self.s = self.s_start.copy()

    def train(self):
        metrics = {
        'max_q(6,24)': [],
        'avg_q': [],
        'episode_steps': []
        }
        episode_max_q = 0
        for episode in range(self.episodes):
            s = self.s_start
            for n in range(self.max_steps):
                if (np.random.random()<self.epsilon): # epsilon-greedy
                    a_index = np.random.randint(0, len(self.env.action_space))
                else:
                    q_values = self.Q[s[0], s[1]]
                    max_value = np.max(q_values)
                    candidate_indices = np.where(q_values == max_value)[0]
                    # 从候选索引中随机选择一个
                    a_index = np.random.choice(candidate_indices)
                # print("a_index: ", a_index)
                a = self.env.action_space[a_index] # action
                
                s_next, r = self.env.step(s, a)
                self.Q[s[0], s[1], a_index] = self.Q[s[0], s[1], a_index] + self.alpha * (r + self.gamma * np.max(self.Q[s_next[0], s_next[1]]) - self.Q[s[0], s[1], a_index])
                s = s_next   

                # record the metrics

                # print("q_values: ", self.Q[s[0], s[1]])
                
                if self.env.map[s[0], s[1]] == 8:
                    print("arrive the goal in the step: ", n)
                    break  
            
            metrics['max_q(6,24)'].append(np.max(self.Q[6,24]))
            metrics['avg_q'].append(np.mean(self.Q))
            metrics['episode_steps'].append(n)
            # if episode % 1000 == 0:
                # self.render()
        return metrics

    def render(self):
        display_q_map = np.max(self.Q, axis=2)
        plt.clf()
        plt.imshow(display_q_map)
        plt.draw()
        plt.pause(1)

    def plot_convergence(self, metrics):
        plt.figure(figsize=(10, 6))
        plt.plot(metrics['avg_q'])
        plt.xlabel('Episode')
        plt.ylabel("Average Q-value")
        plt.title(f'Q-learning Convergence: {"Average Q-value"} over Episodes')
        plt.grid(True)

        plt.figure(figsize=(10, 6))
        plt.plot(metrics['episode_steps'])
        plt.xlabel('Episode')
        plt.ylabel("Episode Steps")
        plt.title(f'Q-learning Convergence: {"Episode Steps"} over Episodes')
        plt.grid(True)

        plt.figure(figsize=(10, 6))
        plt.plot(metrics['max_q(6,24)'])
        plt.xlabel('Episode')
        plt.ylabel("Max Q-value(6,24)")
        plt.title(f'Q-learning Convergence: {"Max Q-value(6,24)"} over Episodes')
        plt.grid(True)
        plt.show()
    

if __name__ == "__main__":
    cleaning_robot = Q_learning(env())
    metrics = cleaning_robot.train()
    cleaning_robot.plot_convergence(metrics)
    