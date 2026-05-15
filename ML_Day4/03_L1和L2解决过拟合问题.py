"""
欠拟合，过拟合，L1正则化（可以实现权重为0），L2正则化（只能权重无限趋近于0）
正则化：基于惩罚系数来修改特征列的权重，惩罚系数越大，修改力度越大，对应权重值越小

"""


#导包
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # 强制换一个画图后端
#from sklearn.datasets import load_boston                #数据
from sklearn.preprocessing import StandardScaler        #特征处理
from sklearn.model_selection import train_test_split    #数据集划分
from sklearn.linear_model import LinearRegression       #正规方程的回归模型
from sklearn.linear_model import SGDRegressor           #梯度下降的回归模型
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_error  # 均方误差评估
from sklearn.linear_model import Lasso,Ridge            #L1正则化，L2正则化

#1.定义函数模拟：欠拟合

def dm01_under_fitting():
    #1.数据准备
    #1.1指定随机种子，保证每次生成的噪声是固定的
    np.random.seed(0)
    #1.2随机生成100个数，模拟特征
    x= np.random.uniform(-3, 3,100)             #参1 最小值 参2 最大值  参3 个数
    #1.3基于x轴值基于线性公式生成y值
    y = 0.5*x**2+x+2+ np.random.normal(0,1,100)  #参1 平均值  参2 方差
    #1.4查看数据
    # print(f"x特征{x}")
    # print(f"y值{y}")

    #2.数据预处理，把x轴转换成1列多行的形式
    X=x.reshape(-1,1)

    #3.特征工程，这里不需要

    #4.模型训练
    #4.1 创建模型对象
    estimator=LinearRegression()
    #4.2 模型训练
    estimator.fit(X,y)

    #5.模型预测
    y_pred = estimator.predict(X)

    #6.模型评估
    print(f"均方误差{mean_squared_error(y,y_pred)}")

    #7.绘图
    plt.scatter(x, y)  #以散点图绘制真实值
    plt.plot(x, y_pred)  #以直线绘制预测值
    plt.show()



#2. 定义函数模拟正好拟合
def dm02_just_fitting():
    #1.数据准备
    #1.1指定随机种子，保证每次生成的噪声是固定的
    np.random.seed(0)
    #1.2随机生成100个数，模拟特征
    x= np.random.uniform(-3, 3,100)             #参1 最小值 参2 最大值  参3 个数
    #1.3基于x轴值基于线性公式生成y值
    y = 0.5*x**2+x+2+ np.random.normal(0,1,100)  #参1 平均值  参2 方差
    #1.4查看数据
    # print(f"x特征{x}")
    # print(f"y值{y}")

    #2.数据预处理，把x轴转换成1列多行的形式
    #2.1 把上述数据转换成多行一列的形式
    X=x.reshape(-1,1)
    #2.2因为目前特征只有一列，过于简单，会出现欠拟合，选择增加一列
    X2=np.hstack([X,X**2])   #该函数作用水平拼接，行数不变，列数变成拼接列数之和

    #3.特征工程，这里不需要

    #4.模型训练
    #4.1 创建模型对象
    estimator=LinearRegression()
    #4.2 模型训练
    estimator.fit(X2,y)

    #5.模型预测
    y_pred = estimator.predict(X2)

    #6.模型评估
    print(f"均方误差{mean_squared_error(y,y_pred)}")

    #7.绘图
    plt.scatter(x, y)  #以散点图绘制真实值
    # np.sort(x)  对x进行排序。默认升序
    #np.argsort(x)  对x进行排序，返回排序后的索引
    plt.plot(np.sort(x), y_pred[np.argsort(x)],color="red")  #以直线绘制预测值
    plt.show()

#3. 定义函数模拟过拟合
def dm03_over_fitting():
    #1.数据准备
    #1.1指定随机种子，保证每次生成的噪声是固定的
    np.random.seed(0)
    #1.2随机生成100个数，模拟特征
    x= np.random.uniform(-3, 3,100)             #参1 最小值 参2 最大值  参3 个数
    #1.3基于x轴值基于线性公式生成y值
    y = 0.5*x**2+x+2+ np.random.normal(0,1,100)  #参1 平均值  参2 方差
    #1.4查看数据
    # print(f"x特征{x}")
    # print(f"y值{y}")

    #2.数据预处理，把x轴转换成1列多行的形式
    #2.1 把上述数据转换成多行一列的形式
    X=x.reshape(-1,1)
    #2.2因为目前特征只有一列，过于简单，会出现欠拟合，选择增加九列
    X3=np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])   #该函数作用水平拼接，行数不变，列数变成拼接列数之和



    #3.特征工程，这里不需要

    #4.模型训练
    #4.1 创建模型对象
    estimator=LinearRegression()
    #4.2 模型训练
    estimator.fit(X3,y)

    #5.模型预测
    y_pred = estimator.predict(X3)

    #6.模型评估
    print(f"均方误差{mean_squared_error(y,y_pred)}")

    #7.绘图
    plt.scatter(x, y)  #以散点图绘制真实值
    # np.sort(x)  对x进行排序。默认升序
    #np.argsort(x)  对x进行排序，返回排序后的索引
    plt.plot(np.sort(x), y_pred[np.argsort(x)],color="red")  #以直线绘制预测值
    plt.show()



#4.定义函数模拟L1正则化
def dm04_l1_regularization():
    #1.数据准备
    #1.1指定随机种子，保证每次生成的噪声是固定的
    np.random.seed(0)
    #1.2随机生成100个数，模拟特征
    x= np.random.uniform(-3, 3,100)             #参1 最小值 参2 最大值  参3 个数
    #1.3基于x轴值基于线性公式生成y值
    y = 0.5*x**2+x+2+ np.random.normal(0,1,100)  #参1 平均值  参2 方差
    #1.4查看数据
    # print(f"x特征{x}")
    # print(f"y值{y}")

    #2.数据预处理，把x轴转换成1列多行的形式
    #2.1 把上述数据转换成多行一列的形式
    X=x.reshape(-1,1)
    #2.2因为目前特征只有一列，过于简单，会出现欠拟合，选择增加九列
    X3=np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])   #该函数作用水平拼接，行数不变，列数变成拼接列数之和



    #3.特征工程，这里不需要

    #4.模型训练
    #4.1 创建正则化对象
    estimator=Lasso(alpha=0.1)   #alpha 为正则化系数，默认是1

    #4.2 模型训练
    estimator.fit(X3,y)

    #5.模型预测
    y_pred = estimator.predict(X3)

    #6.模型评估
    print(f"均方误差{mean_squared_error(y,y_pred)}")
    print(estimator.coef_)

    #7.绘图
    plt.scatter(x, y)  #以散点图绘制真实值
    # np.sort(x)  对x进行排序。默认升序
    #np.argsort(x)  对x进行排序，返回排序后的索引
    plt.plot(np.sort(x), y_pred[np.argsort(x)],color="red")  #以直线绘制预测值
    plt.show()



#5.定义函数模拟L2正则化
def dm05_l2_regularization():
    #1.数据准备
    #1.1指定随机种子，保证每次生成的噪声是固定的
    np.random.seed(0)
    #1.2随机生成100个数，模拟特征
    x= np.random.uniform(-3, 3,100)             #参1 最小值 参2 最大值  参3 个数
    #1.3基于x轴值基于线性公式生成y值
    y = 0.5*x**2+x+2+ np.random.normal(0,1,100)  #参1 平均值  参2 方差
    #1.4查看数据
    # print(f"x特征{x}")
    # print(f"y值{y}")

    #2.数据预处理，把x轴转换成1列多行的形式
    #2.1 把上述数据转换成多行一列的形式
    X=x.reshape(-1,1)
    #2.2因为目前特征只有一列，过于简单，会出现欠拟合，选择增加九列
    X3=np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])   #该函数作用水平拼接，行数不变，列数变成拼接列数之和



    #3.特征工程，这里不需要

    #4.模型训练
    #4.1 创建正则化对象
    estimator=Ridge(alpha=10)      #alpha 为正则化系数，默认是1

    #4.2 模型训练
    estimator.fit(X3,y)

    #5.模型预测
    y_pred = estimator.predict(X3)

    #6.模型评估
    print(f"均方误差{mean_squared_error(y,y_pred)}")


    #7.绘图
    plt.scatter(x, y)  #以散点图绘制真实值
    # np.sort(x)  对x进行排序。默认升序
    #np.argsort(x)  对x进行排序，返回排序后的索引
    plt.plot(np.sort(x), y_pred[np.argsort(x)],color="red")  #以直线绘制预测值
    plt.show()



#6.测试
if __name__ == '__main__':
    dm01_under_fitting()
    #dm02_just_fitting()
    #dm03_over_fitting()
    # dm04_l1_regularization()
    # dm05_l2_regularization()

















