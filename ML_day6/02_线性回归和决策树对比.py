import matplotlib
matplotlib.use('TkAgg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

 #1.数据准备
x_train=np.array(list(range(1,11))).reshape(-1,1)
y_train=np.array([5.56,5.7,5.9,6.1,6.3,6.5,6.7,6.9,7.1,7.3])

 #2.数据预处理

 #3.特征工程

 #4.模型训练
#4.1 分别创建线性回归和决策树回归
estimator1=LinearRegression()
estimator2=DecisionTreeRegressor(max_depth=1)
estimator3=DecisionTreeRegressor(max_depth=3)
#4.2 模型训练
estimator1.fit(x_train,y_train)
estimator2.fit(x_train,y_train)
estimator3.fit(x_train,y_train)

 #5.模型预测
#5.1 准备测试集特征数据
x_test=np.arange(0.0,10.0,0.1).reshape(-1,1)
# print(x_test)
#5.2预测
y_pred1=estimator1.predict(x_test)
y_pred2=estimator2.predict(x_test)
y_pred3=estimator3.predict(x_test)
# print(y_pred1)
# print(y_pred2)
# print(y_pred3)
 #6.模型评估

 #7.画图
 #7.1以训练集绘制
plt.scatter(x_train,y_train,color='red')

#7.2以预测值绘制折线图
plt.plot(x_test,y_pred1,color='red')
plt.plot(x_test,y_pred2,color='gray')
plt.plot(x_test,y_pred3,color='blue')
plt.show()





