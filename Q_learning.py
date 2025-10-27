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
        
        self.s_start = [23,30]       # start position
        self.s = self.s_start.copy()  # 初始化 self.s
        
        #define the reward
        self.reward = np.zeros((self.height, self.width))
        self.reward[1:5,25:30] = 10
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
        return self.s, self.reward[self.s[0], self.s[1]]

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
        self.epsilon = 0.5
        self.episodes = 5000
        self.max_steps = 1000
        self.s_start = env.s_start
        self.s = self.s_start.copy()
        # 存储Q值历史
        self.Q_history = []
        self.history_sampling_rate = 10  # 每10个episode记录一次

    def train(self):
        metrics = {
        'avg_q': [],
        'episode_steps': []
        }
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
            
            metrics['avg_q'].append(np.mean(self.Q))
            metrics['episode_steps'].append(n)
            
            # 记录Q值历史
            if episode % self.history_sampling_rate == 0:
                self.Q_history.append({
                    'episode': episode,
                    'Q': self.Q.copy()
                })
            
            # if episode % 1000 == 0:
                # self.render()
        return metrics

    def render(self):
        display_q_map = np.max(self.Q, axis=2)
        plt.clf()
        plt.imshow(display_q_map)
        plt.draw()
        plt.pause(1)
    
    def plot_q_value_for_position(self, row, col, action_index=None):
        """
        绘制特定位置(row, col)的Q值随episode的变化
        action_index: 如果指定，只绘制该动作的Q值；如果为None，绘制所有动作
        """
        if len(self.Q_history) == 0:
            print("Q值历史未记录，请先运行train()")
            return
        
        episodes = [h['episode'] for h in self.Q_history]
        
        if action_index is not None:
            # 绘制特定动作的Q值
            q_values = [h['Q'][row, col, action_index] for h in self.Q_history]
            action_name = self.env.action_space[action_index]
            plt.figure(figsize=(10, 6))
            plt.plot(episodes, q_values, marker='o', markersize=3)
            plt.xlabel('Episode')
            plt.ylabel(f'Q-value for action: {action_name}')
            plt.title(f'Q-value Evolution at position ({row}, {col}), action: {action_name}')
            plt.grid(True)
            plt.show()
        else:
            # 绘制所有动作的Q值
            plt.figure(figsize=(12, 8))
            for action_idx, action_name in enumerate(self.env.action_space):
                q_values = [h['Q'][row, col, action_idx] for h in self.Q_history]
                plt.plot(episodes, q_values, marker='o', markersize=3, label=action_name)
            plt.xlabel('Episode')
            plt.ylabel('Q-value')
            plt.title(f'Q-value Evolution at position ({row}, {col})')
            plt.legend()
            plt.grid(True)
            plt.show()
    
    def plot_q_table_at_episode(self, episode=None):
        """
        显示指定episode的Q表热图（显示每个位置的最大Q值）
        episode: 如果指定，显示该episode附近记录的快照；如果为None，显示最后一个
        """
        if len(self.Q_history) == 0:
            print("Q值历史未记录，请先运行train()")
            return
        
        if episode is None:
            q_snapshot = self.Q_history[-1]['Q']
            episode = self.Q_history[-1]['episode']
        else:
            # 找到最接近指定episode的历史记录
            best_idx = 0
            min_diff = abs(self.Q_history[0]['episode'] - episode)
            for i, h in enumerate(self.Q_history):
                diff = abs(h['episode'] - episode)
                if diff < min_diff:
                    min_diff = diff
                    best_idx = i
            q_snapshot = self.Q_history[best_idx]['Q']
            episode = self.Q_history[best_idx]['episode']
        
        # 显示每个位置的最大Q值
        max_q_map = np.max(q_snapshot, axis=2)
        
        plt.figure(figsize=(14, 8))
        plt.imshow(max_q_map, cmap='hot', aspect='auto')
        plt.colorbar(label='Max Q-value')
        plt.title(f'Q-table (Max Q-values) at episode {episode}')
        plt.xlabel('Width (col)')
        plt.ylabel('Height (row)')
        plt.show()
    
    def search_and_plot_q_value(self, row, col):
        """
        搜索并绘制任意位置的Q值变化（交互式）
        """
        print(f"\n正在绘制位置 ({row}, {col}) 的Q值变化...")
        self.plot_q_value_for_position(row, col)
        
        # 显示该位置所有动作的最终Q值
        print(f"\n位置 ({row}, {col}) 的最终Q值:")
        for action_idx, action_name in enumerate(self.env.action_space):
            print(f"  {action_name}: {self.Q[row, col, action_idx]:.4f}")
        print(f"  最大Q值: {np.max(self.Q[row, col]):.4f}")
        print(f"  最佳动作: {self.env.action_space[np.argmax(self.Q[row, col])]}")
    

if __name__ == "__main__":
    cleaning_robot = Q_learning(env())
    print("开始训练...")
    metrics = cleaning_robot.train()
    print("训练完成！")
    
    print("\n===== Q值历史可视化功能 =====\n")
    
    # 1. 查看起始位置的所有动作Q值变化
    print("示例1: 查看起始位置 (14, 3) 所有动作的Q值变化")
    cleaning_robot.plot_q_value_for_position(14, 3)
    
    # 2. 查看起始位置"right"动作的Q值变化
    print("\n示例2: 查看起始位置 (14, 3) 'right'动作的Q值变化")
    right_action_index = cleaning_robot.env.action_space.index('right')
    cleaning_robot.plot_q_value_for_position(14, 3, action_index=right_action_index)
    
    # 3. 查看某个位置的Q值变化（可以换成任意位置）
    print("\n示例3: 查看位置 (6, 24) 的Q值变化")
    cleaning_robot.search_and_plot_q_value(6, 24)
    
    # 4. 查看训练过程中不同episode的Q表热图
    print("\n示例4: 查看初始episode (0) 的Q表热图")
    cleaning_robot.plot_q_table_at_episode(episode=0)
    
    print("\n示例5: 查看中期episode (2500) 的Q表热图")
    cleaning_robot.plot_q_table_at_episode(episode=2500)
    
    print("\n示例6: 查看最终episode的Q表热图")
    cleaning_robot.plot_q_table_at_episode()

    