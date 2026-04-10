import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os

class Linear_QNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x

    def save(self, file_name='model.pth'):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)


class Dueling_QNet(nn.Module):
    """Dueling DQN 网络：将 Q(s,a) 拆分为 V(s) + A(s,a)

    V(s): 状态价值 —— "这个局面本身值多少分？"
    A(s,a): 优势函数 —— "在这个局面下，做动作 a 比平均好多少？"
    Q(s,a) = V(s) + A(s,a) - mean(A)
    """
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # 共享特征层
        self.fc1 = nn.Linear(input_size, hidden_size)

        # 状态价值分支 V(s) → 输出 1 个标量
        self.value_fc = nn.Linear(hidden_size, hidden_size)
        self.value_out = nn.Linear(hidden_size, 1)

        # 优势分支 A(s,a) → 输出 n_actions 个值
        self.advantage_fc = nn.Linear(hidden_size, hidden_size)
        self.advantage_out = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # 确保有 batch 维度（兼容单条和多条输入）
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # 共享特征
        x = F.relu(self.fc1(x))

        # V(s): 评估局面好坏
        v = F.relu(self.value_fc(x))
        v = self.value_out(v)           # shape: (batch, 1)

        # A(s,a): 评估每个动作的相对优劣
        a = F.relu(self.advantage_fc(x))
        a = self.advantage_out(a)       # shape: (batch, n_actions)

        # 合并：Q(s,a) = V(s) + A(s,a) - mean(A)
        # 减去均值保证可辨识性（不改变动作排序）
        q = v + a - a.mean(dim=1, keepdim=True)
        return q

    def save(self, file_name='model.pth'):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)


class QTrainer:
    def __init__(self, model, lr, gamma):
        self.lr = lr
        self.gamma = gamma
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        state = torch.tensor(state, dtype=torch.float)
        next_state = torch.tensor(next_state, dtype=torch.float)
        action = torch.tensor(action, dtype=torch.long)
        reward = torch.tensor(reward, dtype=torch.float)
        # (n, x)

        if len(state.shape) == 1:
            # (1, x)
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )

        # 1: predicted Q values with current state
        pred = self.model(state)

        target = pred.clone()
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                Q_new = reward[idx] + self.gamma * torch.max(self.model(next_state[idx]))

            target[idx][torch.argmax(action[idx]).item()] = Q_new
    
        # 2: Q_new = r + y * max(next_predicted Q value) -> only do this if not done
        # pred.clone()
        # preds[argmax(action)] = Q_new
        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()

        self.optimizer.step()



