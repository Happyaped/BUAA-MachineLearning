import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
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

# 交叉验证与模型训练
clf = RandomForestClassifier(n_estimators=100, random_state=42)

# 使用StratifiedKFold交叉验证（保持类别分布均衡）
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cross_val_score_result = cross_val_score(clf, X_train, y_train, cv=cv, scoring='accuracy')

# 打印交叉验证结果
print(f"Cross-validation scores: {cross_val_score_result}")
print(f"Mean cross-validation score: {np.mean(cross_val_score_result):.4f}")

# 超参数优化 (GridSearchCV)
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

# 使用GridSearchCV进行超参数调优
grid_search = GridSearchCV(clf, param_grid, cv=5, n_jobs=-1, scoring='accuracy')
grid_search.fit(X_train, y_train)

# 输出最佳超参数
print("Best parameters found by GridSearchCV:", grid_search.best_params_)

# 训练最优模型
best_clf = grid_search.best_estimator_

# 验证模型
val_predictions = best_clf.predict(X_val)
val_accuracy = accuracy_score(y_val, val_predictions)
print(f"Validation Accuracy: {val_accuracy:.4f}")

# 在测试集上预测
test_predictions = best_clf.predict(X_test)

# 保存结果
submission = pd.DataFrame({'id': test_data['id'], 'Class': test_predictions})
submission.to_csv('submission.csv', index=False)
print("Results saved to submission.csv")