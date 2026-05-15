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

#2.数据预处理
x_train, x_test, y_train, y_test = train_test_split(data, target, test_size=0.2, random_state=0)
# 3 特征工程
#3.1创建标准化对象
transfer=StandardScaler()
#3.2 对测试集和训练集进行标准化处理
x_train=transfer.fit_transform(x_train)
x_test=transfer.transform(x_test)

#4模型训练
#4.1创建梯度下降，线性回归 模型对象
#参1：fit_intercept=True:是否计算截距  参2 学习率模式  参3 学习率
estimator= SGDRegressor(fit_intercept=True,learning_rate='constant',eta0=0.01)
#4.2模型训练
estimator.fit(x_train,y_train)
#4.3打印权重和偏置
print(f"权重{estimator.coef_}")
print(estimator.intercept_)

#5.模型预测
y_pred = estimator.predict(x_test)

#6.模型估计
print(f"均方误差{mean_squared_error(y_test, y_pred)}")              # MSE均方误差
print(f"均方根误差{root_mean_squared_error(y_test, y_pred)}")        # RMSE均方根误差
print(f"平均觉得误差{mean_absolute_error(y_test, y_pred)}")           # MAE平均绝对误差







