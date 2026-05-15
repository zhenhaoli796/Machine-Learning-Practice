"""
演示Adaboost算法 葡萄酒案例
AdaBoost算法介绍
    属于Boosting思想，每次使用全部样本，最后加权投票
原理
    1.使用全部样本进行决策树进行训练，获取结果
            预测正确权重上升，预测错误权重下降

    2.用第一步的结果继续训练

"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder          #标签编码
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier         #Adaboost分类器
from sklearn.ensemble import AdaBoostClassifier
#1.加载数据
df_wine = pd.read_csv('data/红酒品质分类_test.csv')
# df_wine.info()
# print(df_wine.quality)  #有4个类别 但决策树只能识别二叉树

#2.数据预处理
#2.1从标签列过滤掉两种类别
# df_wine = df_wine[df_wine['quality']!=1]
# 方法1：最推荐，直接筛选 不等于 0,1,4,5 的行
df_wine = df_wine[ ~df_wine['quality'].isin([0, 1, 4, 5]) ]
# print(df_wine['quality'].unique())
#2.2获取特征列和标签列
x = df_wine[['alcohol','density']]
y = df_wine['quality']
#2.3通过标签编码器变成0和1
le = LabelEncoder()
y = le.fit_transform(y)
#2.4 分割
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0,stratify=y)
#3.特征工程

#4.模型训练
#场景1 单一决策树充当弱分类器
#4.1创建
estimator1=DecisionTreeClassifier(max_depth=3)
estimator1.fit(x_train, y_train)
y_pred = estimator1.predict(x_test)
print(accuracy_score(y_test, y_pred))
#
print(accuracy_score(y_test, y_pred2))



















