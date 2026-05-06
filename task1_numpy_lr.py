import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification

# 设置中文字体，防止画图时中文乱码 (Windows系统通常是SimHei，Mac可能是Arial Unicode MS)
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 数据准备
# ==========================================
def load_data():
    """
    使用 sklearn 生成一个二维的二分类数据集
    """
    X, y = make_classification(
        n_samples=100,      # 样本数量
        n_features=2,       # 特征数量（2个，方便可视化）
        n_redundant=0,      # 冗余特征数
        n_informative=2,    # 有信息的特征数
        n_clusters_per_class=1, # 每个类的簇数量
        random_state=42     # 随机种子
    )
    # 数据标准化（虽然任务一没强制要求，但有助于梯度下降收敛）
    # X = (X - X.mean(axis=0)) / X.std(axis=0)

    # 增加一列全为1的特征，用于对应截距项 theta_0 (偏置项)
    # 原X形状: (100, 2) -> 新X形状: (100, 3)
    X = np.hstack((np.ones((X.shape[0], 1)), X))

    # 将y转换为列向量 (100, 1)
    y = y.reshape(-1, 1)

    return X, y

# ==========================================
# 2. 核心模型定义
# ==========================================
def sigmoid(z):
    """
    Sigmoid 激活函数
    公式: 1 / (1 + e^(-z))
    """
    # 为了防止溢出，可以限制 z 的范围，但在本实验简单数据下通常不需要
    return 1 / (1 + np.exp(-z))

def compute_loss(X, y, theta):
    """
    计算二分类交叉熵损失函数
    公式: J(theta) = -1/m * sum( y*log(h) + (1-y)*log(1-h) )
    """
    m = len(y)
    h = sigmoid(np.dot(X, theta))

    # 为了防止 log(0) 导致报错，给 h 加上极小值
    epsilon = 1e-5
    h = np.clip(h, epsilon, 1 - epsilon)

    cost = -1/m * np.sum(y * np.log(h) + (1 - y) * np.log(1 - h))
    return cost

def gradient_descent(X, y, theta, alpha, iterations):
    """
    执行梯度下降算法
    公式: theta = theta - alpha * (1/m * X.T * (h - y))
    """
    m = len(y)
    loss_history = []  # 用于记录每次迭代的损失，方便画图

    for i in range(iterations):
        h = sigmoid(np.dot(X, theta))

        # 计算梯度
        gradient = 1/m * np.dot(X.T, (h - y))

        # 更新参数
        theta = theta - alpha * gradient

        # 记录损失
        current_loss = compute_loss(X, y, theta)
        loss_history.append(current_loss)

        # 每100次打印一次损失
        if i % 100 == 0:
            print(f"迭代次数 {i}: 损失 = {current_loss:.4f}")

    return theta, loss_history

# ==========================================
# 3. 可视化函数
# ==========================================
def plot_decision_boundary(X, y, theta):
    """
    绘制决策边界
    """
    # 1. 绘制散点图
    plt.figure(figsize=(10, 6))

    # 提取原始特征（去掉第一列的1）用于画图
    X_plot = X[:, 1:]

    # 类别 0 的点
    plt.scatter(X_plot[y[:, 0] == 0][:, 0], X_plot[y[:, 0] == 0][:, 1], c='red', marker='o', label='类别 0')
    # 类别 1 的点
    plt.scatter(X_plot[y[:, 0] == 1][:, 0], X_plot[y[:, 0] == 1][:, 1], c='blue', marker='x', label='类别 1')

    # 2. 绘制决策边界线
    # 决策边界方程: theta_0 + theta_1*x1 + theta_2*x2 = 0
    # 推导得: x2 = -(theta_0 + theta_1*x1) / theta_2
    x1_min, x1_max = X_plot[:, 0].min() - 1, X_plot[:, 0].max() + 1
    x1_range = np.array([x1_min, x1_max])

    # 确保 theta[2] 不为0
    if theta[2] != 0:
        x2_boundary = -(theta[0] + theta[1] * x1_range) / theta[2]
        plt.plot(x1_range, x2_boundary, color='green', linewidth=2, label='决策边界')

    plt.xlabel('特征 1')
    plt.ylabel('特征 2')
    plt.title('逻辑回归决策边界 (NumPy实现)')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_loss_curve(loss_history):
    """
    绘制损失函数下降曲线
    """
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, color='blue')
    plt.xlabel('迭代次数')
    plt.ylabel('损失 (Loss)')
    plt.title('损失函数收敛曲线')
    plt.grid(True)
    plt.show()

# ==========================================
# 4. 主程序运行
# ==========================================
if __name__ == "__main__":
    # 1. 加载数据
    X, y = load_data()
    print(f"数据形状: X={X.shape}, y={y.shape}")

    # 2. 初始化参数
    # theta 初始化为全0或随机小数值
    theta = np.zeros((X.shape[1], 1))

    # 3. 设置超参数
    learning_rate = 0.1
    num_iterations = 1000

    print("\n开始训练...")
    # 4. 训练模型
    final_theta, losses = gradient_descent(X, y, theta, learning_rate, num_iterations)

    print(f"\n最终参数 (Theta): \n{final_theta}")

    # 5. 可视化结果
    plot_loss_curve(losses)
    plot_decision_boundary(X, y, final_theta)