import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 设置绘图风格
plt.style.use('seaborn-v0_8')

# ==========================================
# 1. 数据加载与划分
# ==========================================
print("正在加载乳腺癌数据集...")
data = load_breast_cancer()
X = data.data
y = data.target

# 划分训练集和测试集 (8:2)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"训练集样本数: {X_train.shape[0]}, 测试集样本数: {X_test.shape[0]}")
print(f"特征维度: {X_train.shape[1]}")

# ==========================================
# 2. 实验对比：标准化 vs 未标准化
# ==========================================
print("\n" + "="*30)
print("正在进行实验对比...")
print("="*30)

# --- 场景 A: 未标准化 ---
# 直接使用原始数据训练
model_raw = LogisticRegression(solver='liblinear') # 使用liblinear求解器以支持l1/l2
model_raw.fit(X_train, y_train)
acc_raw = model_raw.score(X_test, y_test)

# --- 场景 B: 标准化 ---
# 1. 初始化标准化器
scaler = StandardScaler()
# 2. 在训练集上拟合，并转换训练集
X_train_scaled = scaler.fit_transform(X_train)
# 3. 在测试集上直接转换（注意：不要对测试集fit，只用训练集的参数）
X_test_scaled = scaler.transform(X_test)

# 使用标准化后的数据训练
model_scaled = LogisticRegression(solver='liblinear')
model_scaled.fit(X_train_scaled, y_train)
acc_scaled = model_scaled.score(X_test_scaled, y_test)

print(f"1. 未标准化数据测试集准确率: {acc_raw:.4f}")
print(f"2. 标准化数据测试集准确率:   {acc_scaled:.4f}")

# ==========================================
# 3. 正则化参数 C 的影响
# ==========================================
# 使用标准化后的数据进行调参
print("\n正在测试不同正则化参数 C 的影响...")
# C 是正则化强度的倒数，C越小，正则化越强
C_values = [0.01, 0.1, 1, 10, 100]
train_accuracies = []
test_accuracies = []

for c in C_values:
    # 这里使用 l2 正则化（默认）
    model = LogisticRegression(C=c, solver='liblinear', penalty='l2')
    model.fit(X_train_scaled, y_train)

    train_acc = model.score(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)

    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)

    print(f"C={c:<5} | 训练集准确率: {train_acc:.4f} | 测试集准确率: {test_acc:.4f}")

# ==========================================
# 4. 可视化结果
# ==========================================
plt.figure(figsize=(10, 5))

# 图1：标准化对比
plt.subplot(1, 2, 1)
models = ['Raw Data', 'Scaled Data']
accs = [acc_raw, acc_scaled]
colors = ['salmon', 'skyblue']
plt.bar(models, accs, color=colors)
plt.title('Standardization Effect')
plt.ylabel('Accuracy')
plt.ylim(0.8, 1.0)
# 在柱状图上显示数值
for i, v in enumerate(accs):
    plt.text(i, v + 0.005, f"{v:.3f}", ha='center', fontsize=12)

# 图2：C参数影响
plt.subplot(1, 2, 2)
plt.semilogx(C_values, train_accuracies, marker='o', label='Train Accuracy')
plt.semilogx(C_values, test_accuracies, marker='s', label='Test Accuracy')
plt.title('Effect of Regularization Parameter C')
plt.xlabel('C (Inverse of Regularization Strength)')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, which="both", ls="-")

plt.tight_layout()
plt.show()

print("\n任务二运行结束。")