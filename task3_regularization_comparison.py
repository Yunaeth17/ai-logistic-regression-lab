import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
import seaborn as sns

# 设置绘图风格
plt.style.use('seaborn-v0_8')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_palette("husl")

print("正在加载乳腺癌数据集...")

# ==========================================
# 1. 数据准备
# ==========================================
data = load_breast_cancer()
X = data.data
y = data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"数据集特征数量: {X.shape[1]}")

# ==========================================
# 2. 第一部分：L1 vs L2 对比实验 (原任务三代码)
# ==========================================
C_values = np.logspace(-2, 2, 20)
train_acc_l1 = []
test_acc_l1 = []
train_acc_l2 = []
test_acc_l2 = []
zero_coefs_l1 = []
zero_coefs_l2 = []

print("正在进行 L1 与 L2 正则化对比实验...")

for C in C_values:
    # --- L1 正则化 ---
    lr_l1 = LogisticRegression(penalty='l1', C=C, solver='saga', max_iter=5000, random_state=42)
    lr_l1.fit(X_train_scaled, y_train)
    train_acc_l1.append(accuracy_score(y_train, lr_l1.predict(X_train_scaled)))
    test_acc_l1.append(accuracy_score(y_test, lr_l1.predict(X_test_scaled)))
    zero_coefs_l1.append(np.sum(lr_l1.coef_ == 0))

    # --- L2 正则化 ---
    lr_l2 = LogisticRegression(penalty='l2', C=C, solver='lbfgs', max_iter=5000, random_state=42)
    lr_l2.fit(X_train_scaled, y_train)
    train_acc_l2.append(accuracy_score(y_train, lr_l2.predict(X_train_scaled)))
    test_acc_l2.append(accuracy_score(y_test, lr_l2.predict(X_test_scaled)))
    zero_coefs_l2.append(np.sum(lr_l2.coef_ == 0))

# 绘制 L1 vs L2 对比图 (图1 和 图2)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 图1：准确率对比
ax1.plot(C_values, test_acc_l1, label='L1 Test Accuracy', marker='o', linestyle='--', color='red')
ax1.plot(C_values, test_acc_l2, label='L2 Test Accuracy', marker='x', linestyle='-', color='blue')
ax1.set_xscale('log')
ax1.set_xlabel('正则化参数 C')
ax1.set_ylabel('准确率')
ax1.set_title('L1 vs L2 正则化：测试集准确率对比')
ax1.legend()
ax1.grid(True, which="both", ls="-")

# 图2：特征稀疏性对比
ax2.plot(C_values, zero_coefs_l1, label='L1 零权重特征数', marker='o', color='red')
ax2.plot(C_values, zero_coefs_l2, label='L2 零权重特征数', marker='x', color='blue')
ax2.set_xscale('log')
ax2.set_xlabel('正则化参数 C')
ax2.set_ylabel('权重为 0 的特征数量')
ax2.set_title('L1 vs L2 正则化：特征稀疏性（特征选择能力）')
ax2.legend()
ax2.grid(True, which="both", ls="-")

plt.tight_layout()
plt.show()

# 找出最佳 C 值 (这部分结果会用在下面的模型中)
best_c_l2 = C_values[np.argmax(test_acc_l2)]
print(f"L2 正则化最佳 C 值: {best_c_l2:.4f}")

# ==========================================
# 3. 第二部分：最终模型评估 (新增代码)
# ==========================================
print("\n正在进行最终模型评估...")

# 使用 L2 最佳参数训练最终模型
final_model = LogisticRegression(penalty='l2', C=best_c_l2, solver='lbfgs', max_iter=5000)
final_model.fit(X_train_scaled, y_train)

# 预测
y_pred = final_model.predict(X_test_scaled)
y_prob = final_model.predict_proba(X_test_scaled)[:, 1]  # 正类概率

# --- 图3：绘制混淆矩阵 ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['良性 (0)', '恶性 (1)'],
            yticklabels=['良性 (0)', '恶性 (1)'])
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title(f'混淆矩阵 (C={best_c_l2:.4f})')
plt.savefig('confusion_matrix.png')  # 保存图片
plt.show()

# --- 图4：绘制 ROC 曲线 ---
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC 曲线 (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机猜测')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('假正率 (False Positive Rate)')
plt.ylabel('真正率 (True Positive Rate)')
plt.title(f'受试者工作特征曲线 (ROC) (AUC={roc_auc:.2f})')
plt.legend(loc="lower right")
plt.savefig('roc_curve.png')  # 保存图片
plt.show()

print("\n================ 实验完成 ================")
print(f"最佳 L2 模型的 AUC 值为: {roc_auc:.2f}")