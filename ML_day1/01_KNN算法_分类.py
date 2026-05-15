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
    4，K个样本进行投票
  代码实现思路：
    1.导入包
    2.准备数据集（测试集和训练集）
    3.创建模型对象
    4.训练模型
    5.模型预测
"""
# 1.导入包

from sklearn.neighbors import KNeighborsClassifier

# 2.准备数据集（测试集和训练集）
x_train=[[0],[1],[2],[3]]  #训练集的特征数据，因为特征可以有多个，所以是二维

y_train=[0,0,1,1]    #训练集的标签数据
x_test=[[5]]

# 3.创建模型对象
estimator = KNeighborsClassifier(n_neighbors=3)
# 4.训练模型
estimator.fit(x_train,y_train)
# 5.模型预测
y_pred = estimator.predict(x_test)
# 6.打印预测结果
print(f"y的预测结果为{y_pred}")