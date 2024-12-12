import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score

# 加载数据
train_data_path = 'train.csv'  # 替换为训练数据路径
train_data = pd.read_csv(train_data_path)
test_data_path = 'test.csv'
test_data = pd.read_csv(test_data_path)

# 数据预处理
# 填充缺失值
for col in train_data.select_dtypes(include=['float64', 'int64']).columns:
    train_data[col] = train_data[col].fillna(train_data[col].median())

for col in test_data.select_dtypes(include=['float64', 'int64']).columns:
    test_data[col] = test_data[col].fillna(test_data[col].median())

# 编码类别型特征
if 'Sector' in train_data.columns:
    le = LabelEncoder()
    train_data['Sector'] = le.fit_transform(train_data['Sector'].astype(str))
    test_data['Sector'] = le.transform(test_data['Sector'].astype(str))

# 分离特征和目标变量
X = train_data.drop(columns=['id', 'Class'])
y = train_data['Class']
X_test = test_data.drop(columns=['id', 'Class'])

# 标准化数据
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_test = scaler.transform(X_test)

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练模型
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# 验证模型
val_predictions = clf.predict(X_val)
val_accuracy = accuracy_score(y_val, val_predictions)
print(f"Validation Accuracy: {val_accuracy:.2f}")

# 在测试集上预测
test_predictions = clf.predict(X_test)

# 保存结果
submission = pd.DataFrame({'id': test_data['id'], 'Class': test_predictions})
# submission = pd.DataFrame({'Class': test_predictions})
submission.to_csv('submission.csv', index=False)
print("Results saved to submission.csv")