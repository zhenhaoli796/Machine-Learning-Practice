"""
正规方程法解决波士顿房价
"""
#导包
#from sklearn.datasets import load_boston                #数据
from sklearn.preprocessing import StandardScaler        #特征处理
from sklearn.model_selection import train_test_split    #数据集划分
from sklearn.linear_model import LinearRegression       #正规方程的回归模型
from sklearn.linear_model import SGDRegressor           #梯度下降的回归模型
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_error  # 均方误差评估
from sklearn.linear_model import Ridge,RidgeCV

import pandas as pd
import numpy as np
# 1.加载数据
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]
# print(f"特征{data.shape}")
# print(f"标签{target.shape}")
# print(f"特征数据{data[:5]}")

#2.特征预处理。 切分训练集和测试集
#参1：特征数据  参2 标签数据  参3 测试集与训练集占比  参4 随机种子
x_train, x_test, y_train, y_test = train_test_split(data, target, test_size=0.2, random_state=0)

#3.特征工程
#3.1 创建标准化对象
transfer=StandardScaler()
#3.2 对训练对象进行标准化
x_train=transfer.fit_transform(x_train)
x_test=transfer.transform(x_test)
#4.模型训练
#4.1 创建 线性回归 正规方程 模型对象
estimator=LinearRegression(fit_intercept=True)  # fit_intercept:是否需要截距，默认是true
#4. 2训练模型
estimator.fit(x_train, y_train)
#4.3打印模型计算出的w 和b
print(f"权重{estimator.coef_}")
print(f"偏置{estimator.intercept_}")

#5.模型预测
y_pred = estimator.predict(x_test)
print(f"预测结果为{y_pred}")

#6.模型评估
print(f"均方误差{mean_squared_error(y_test, y_pred)}")              # MSE均方误差
print(f"均方根误差{root_mean_squared_error(y_test, y_pred)}")        # RMSE均方根误差
print(f"平均觉得误差{mean_absolute_error(y_test, y_pred)}")           # MAE平均绝对误差






























