"""
KNN(K nearist neighbors)算法介绍
  原理：基于欧式距离计算测试集和每个训练集之间的距离，然后根据距离升序排序，找到最近的K个样本
    基于K个样本投票——分类问题
    基于k个样本取均值——回归问题
  实现思路：
    分类问题：有特征，有标签，且标签是不连续的
    回归问题：有特征，有标签，且标签连续
  KNN思路：
    1.计算测试集和每个训练集的样本之间的欧氏距离，
    2，基于距离进行升序排列
    3，找到最近的K个样本
    4，K个样本进行取平均值
  代码实现思路：
    1.导入包
    2.准备数据集（测试集和训练集）
    3.创建模型对象
    4.训练模型
    5.模型预测
  总结：
    K值过小，容易受到异常值影响，导致模型学到大量“脏的特征”，导致出现过拟合
    K值过大，K值过大，模型会变得过于简单，容易发生欠拟合
"""
import sklearn.neighbors

# 1.导入包
from sklearn.neighbors import KNeighborsRegressor

# 2.准备数据集
x_train = [[0,1,3],
           [1,2,5],
           [2,4,7],
           [0,2,3]]
y_train = [0,1,2,3]
x_test = [[1,2,5]]
# 3.创建模型对象
estimator = KNeighborsRegressor(n_neighbors=3)
# 4.训练模型
estimator.fit(x_train, y_train)
# 5. 模型预测
y_pred = estimator.predict(x_test)
# 6.打印结果
print(f"x的预测结果为{y_pred}")


















